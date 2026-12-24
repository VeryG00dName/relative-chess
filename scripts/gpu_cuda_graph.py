"""Optional bounded CUDA-graph cache for the trunk (encoder) of the relative model.

Only the trunk is graphed, keyed by (rows, pieces) buckets. The policy head
uses lossless unpadded uploads and shape-independent pointwise fusion; its
GEMMs and softmaxes keep their original shapes, with no policy graph cache.
Padded rows/pieces are masked exactly as in eager inference. Graphs read the
live parameters (nothing is frozen), so in-place EMA/optimizer updates are
visible to later replays. Optionally the trunk is compiled with torch.compile
(one static-shape compile per bucket, ~10 s each) before capture, which fuses
its many small kernels; inference only, training stays eager.

Experimental and default-off: `policy_graphs` also replays the policy head
(expansion, head and softmax) from CUDA graphs keyed by padded
(rows, actions, pieces) buckets, four sizes per octave. Padding changes GEMM and
reduction shapes, so results match the eager head only within a measured
floating-point tolerance, not bit for bit.
"""
from collections import Counter, OrderedDict
import threading
import numpy as np
import torch
from gpu_model import Evaluator, REL_SCALE, PIECE_DIM, REL_DIM, GLOBAL_DIM

TRUNK_INPUTS = ('pieces', 'relations', 'proximity', 'global', 'piece_mask')


def bucket(n, minimum=1):
    return max(minimum, 1 << (max(1, n) - 1).bit_length())


def policy_bucket(n, steps=4):
    """Round up to one of `steps` sizes per octave (17..32 -> 20, 24, 28, 32)."""
    if n <= steps:
        return max(1, n)
    high = 1 << (n - 1).bit_length()
    step = high // (2 * steps)
    return -(-n // step) * step


# Capacities of the static policy-graph inputs shared by every bucket.
POLICY_ROWS, POLICY_ACTIONS, POLICY_PAIRS = 256, 1 << 18, 1 << 22
# Persistent per-wave trunk outputs read (gathered) inside policy graphs.
WAVE_ROWS, WAVE_PIECES = 1024, 64


class GraphEvaluator(Evaluator):
    use_cuda_graphs = True

    def __init__(self, model, device='cuda', amp=True, inference_mode='bucketed', max_graphs=96,
                 max_cache_bytes=6 * 1024**3, max_trunk_batch=256, max_trunk_pieces=64, admission_calls=2,
                 compile_trunk=False, compact_policy=True, fuse_policy=True, snapshot_trunks=False,
                 pinned_bytes=0, policy_graphs=False, max_policy_graphs=4096, pipelined=False, pinned_slots=4,
                 prestage=False):
        super().__init__(model, device, amp, inference_mode)
        # Pipelined only: each lane copies its wave's arrays into its own pinned arena before
        # taking the lock (a lane reuses it only after its previous wave completed), so the
        # host copies of different lanes overlap and the lock covers just the enqueue.
        if prestage and not (pipelined and pinned_bytes):
            raise ValueError('Pre-staging needs pipelined waves and pinned uploads')
        self.prestage, self.pinned_bytes = prestage, pinned_bytes
        self._lane_local = threading.local()
        self.lazy_prune = True  # two-stage models: graphs decode (move, piece) inputs for the top K only
        self.compact_policy = compact_policy
        self.fuse_policy = fuse_policy
        # Experimental: copy shared graph outputs before releasing the lock,
        # then let policy/host work proceed concurrently. Default stays matched
        # to the existing whole-wave path until parity and idle-GPU timings pass.
        self.snapshot_trunks = snapshot_trunks
        self._graph_ready = None
        self._wave_gate = threading.Condition()
        self._active_waves = self._capture_pending = 0
        self._exclusive_wave = False
        self.trunk_fn = model.trunk
        if compile_trunk:
            import os
            os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
            # Bound as `dynamo`: `import torch._dynamo` would make `torch` local to
            # this whole constructor, breaking later uses when compile_trunk is off.
            import torch._dynamo as dynamo
            # One static-shape specialisation per graph bucket.
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, max_graphs)
            self.trunk_fn = torch.compile(model.trunk, dynamic=False, fullgraph=True)
        if device != 'cuda':
            raise ValueError('CUDA graphs require the CUDA device')
        if min(max_graphs, max_cache_bytes, max_trunk_batch, max_trunk_pieces, admission_calls) < 1:
            raise ValueError('Require positive CUDA graph cache bounds')
        self.max_graphs, self.max_cache_bytes = max_graphs, max_cache_bytes
        self.max_trunk_batch, self.max_trunk_pieces = max_trunk_batch, max_trunk_pieces
        self.admission_calls = admission_calls
        self.cache, self.cache_bytes, self.seen = OrderedDict(), 0, Counter()
        self.fallback_reasons = Counter()
        self.trunk_hits = self.trunk_misses = self.trunk_fallbacks = self.graph_evictions = 0
        # Static buffers: one replay at a time, across lanes sharing this evaluator.
        self.graph_lock = threading.Lock()
        # Experimental: stage every upload of a wave in one page-locked arena.
        # A pageable source lets the driver synchronise with the stream before
        # staging, so the host cannot enqueue the next group while the GPU runs
        # this one; pinned sources make the copies truly asynchronous. Values are
        # copied unchanged. The arena is reused only after the previous wave's
        # completion event, and needs the whole-wave lock (not snapshot_trunks).
        if pinned_bytes and snapshot_trunks:
            raise ValueError('The pinned upload arena needs the whole-wave lock')
        self._arena = torch.empty(pinned_bytes, dtype=torch.uint8, pin_memory=True) if pinned_bytes else None
        self._arena_offset = 0
        self._arena_done = None
        # Experimental: hold the lock only while enqueueing a wave. Its result copy
        # (into pinned memory) and a completion event are queued under the lock,
        # then the lane waits for its own event outside it, so the next lane's
        # work queues behind this wave on the same stream instead of waiting for
        # it. Every device buffer is then overwritten only by later-queued work;
        # host upload slots are reused only after their wave's copies complete.
        if pipelined and not (policy_graphs and pinned_bytes):
            raise ValueError('Pipelined waves need policy graphs and pinned uploads')
        self.pipelined = pipelined
        if pipelined:
            self._arenas = [self._arena] + [torch.empty(pinned_bytes, dtype=torch.uint8, pin_memory=True)
                                           for _ in range(pinned_slots - 1)]
            self._slot_done = [None] * pinned_slots
            self._next_slot = 0
        # Other lanes wait on CUDA events while a lane captures a new graph.
        self._capture_mode = 'thread_local' if pipelined else 'global'
        self.pinned_uploads = self.pageable_uploads = 0
        if policy_graphs and (snapshot_trunks or not (compact_policy and fuse_policy)):
            raise ValueError('Policy graphs need compact transport, fused policy ops and the whole-wave lock')
        self.policy_graphs = policy_graphs
        self.max_policy_graphs = max_policy_graphs
        self.policy_cache, self.policy_seen = OrderedDict(), Counter()
        self.policy_graph_stats = Counter()
        self._policy_pool = None
        if policy_graphs:
            # The trunk's final LayerNorm runs in float32 under autocast, so its
            # tokens are float32 exactly as the eager path gathers them.
            width = model.config.width
            self._wave_tokens = torch.zeros((WAVE_ROWS, WAVE_PIECES, width), device=device)
            self._wave_global = torch.zeros((WAVE_ROWS, width), device=device)
            self._wave_masks = torch.zeros((WAVE_ROWS, WAVE_PIECES), device=device, dtype=torch.bool)
        if policy_graphs and getattr(model.config, 'policy_lines', None) is None:
            self._p_index = torch.zeros(POLICY_ROWS, device=device, dtype=torch.int64)
            self._p_meta = torch.zeros((POLICY_ROWS, 4), device=device, dtype=torch.int64)
            self._p_actions = torch.zeros((POLICY_ACTIONS, 36), device=device)
            self._p_origins = torch.zeros(POLICY_ACTIONS, device=device, dtype=torch.int64)
            self._p_pairs = torch.zeros((POLICY_PAIRS, 5), device=device, dtype=torch.int8)
            self._p_approach = torch.zeros((POLICY_PAIRS, 2), device=device)
        self._line_buffers = None

    def clear_inference_cache(self):
        self.cache.clear()
        self.cache_bytes = 0
        self.seen.clear()

    def release(self):
        """Drop every captured trunk and policy graph (their private pools free with them), for a
        worker whose self-play is over; later waves would capture afresh."""
        if self.policy_graphs:
            self.policy_graph_stats['cached_at_release'] = len(self.policy_cache)
        self.clear_inference_cache()
        self.policy_cache.clear()
        self.policy_seen.clear()
        self._policy_pool = None

    def _evict(self):
        _, entry = self.cache.popitem(last=False)
        self.cache_bytes -= entry[-1]
        self.graph_evictions += 1

    def _key(self, arrays):
        b, n = arrays['pieces'].shape[:2]
        if arrays['relations'].dtype != np.int8 or b > self.max_trunk_batch or n > self.max_trunk_pieces:
            return None
        return bucket(b), bucket(n, 4)

    def _capture(self, key):
        rows, pieces = key
        device = self.device
        buffers = {'pieces': torch.zeros((rows, pieces, PIECE_DIM), device=device),
                   'relations': torch.zeros((rows, pieces, pieces, REL_DIM), dtype=torch.int8, device=device),
                   'proximity': torch.zeros((rows, pieces, pieces), device=device),
                   'global': torch.zeros((rows, GLOBAL_DIM), device=device),
                   'piece_mask': torch.zeros((rows, pieces), dtype=torch.bool, device=device),
                   # Every tensor the graph reads must outlive capture, or later
                   # replays read reused memory (the first replay still looks right).
                   '_scale': torch.tensor(REL_SCALE, device=device)}

        def forward():
            batch = {k: buffers[k] for k in TRUNK_INPUTS}
            batch['relations'] = buffers['relations'].float() / buffers['_scale']
            with torch.autocast(device, dtype=torch.bfloat16, enabled=self.amp):
                global_token, tokens, value, raw, moves = self.trunk_fn(batch)
            return value, global_token, tokens, moves, raw.softmax(-1)[:, 1]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode=self._capture_mode):
            outputs = forward()
        torch.cuda.current_stream().wait_stream(stream)
        return buffers, graph, outputs

    def _fallback(self, reason, arrays):
        self.fallback_reasons[reason] += 1
        self.trunk_fallbacks += 1
        return super().trunk_packed(arrays)

    def trunk_packed(self, arrays):
        if not self.snapshot_trunks:
            return self._trunk_shared(arrays)
        with self.graph_lock:
            stream = torch.cuda.current_stream()
            if self._graph_ready is not None:
                stream.wait_event(self._graph_ready)
            # The returned value, token and mask views all alias static buffers.
            # Copies must be queued before the next lane stages another replay.
            outputs = tuple(x.clone() for x in self._trunk_shared(arrays))
            ready = torch.cuda.Event()
            ready.record(stream)
            self._graph_ready = ready
            return outputs

    def _trunk_shared(self, arrays):
        key = self._key(arrays)
        if key is None:
            return self._fallback('shape_limit', arrays)
        if self.model.training:
            self.model.eval()
        if key not in self.cache:
            self.seen[key] += 1
            if self.seen[key] < self.admission_calls:
                return self._fallback('admission', arrays)
            while self.cache and torch.cuda.mem_get_info()[0] < 2 * 1024**3:
                self._evict()
                torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
                return self._fallback('device_free_memory', arrays)
            buffers, graph, outputs = self._capture(key)
            pools = torch.cuda.memory_snapshot(graph.pool(), include_traces=False)
            if not pools:
                raise RuntimeError('Cannot account for CUDA graph private pool')
            charge = (sum(segment['total_size'] for segment in pools)
                      + sum(t.numel() * t.element_size() for t in buffers.values()))
            if charge > self.max_cache_bytes:
                del buffers, graph, outputs
                return self._fallback('private_pool_budget', arrays)
            while self.cache and (len(self.cache) >= self.max_graphs
                                  or self.cache_bytes + charge > self.max_cache_bytes):
                self._evict()
            self.cache[key] = (buffers, graph, outputs, charge)
            self.cache_bytes += charge
            self.trunk_misses += 1
        else:
            self.trunk_hits += 1
        self.cache.move_to_end(key)
        buffers, graph, (value, global_token, tokens, moves, draw), _ = self.cache[key]
        b, n = arrays['pieces'].shape[:2]
        # Padded rows/pieces keep stale finite values but a zero mask, so they
        # are never attended to and never read back.
        buffers['piece_mask'].zero_()
        for name in TRUNK_INPUTS:
            source = self._host(arrays[name])
            buffers[name][tuple(slice(0, d) for d in source.shape)].copy_(source, non_blocking=True)
        graph.replay()
        return value[:b], global_token[:b], tokens[:b, :n], buffers['piece_mask'][:b, :n], moves[:b], draw[:b]

    @torch.inference_mode()
    def evaluate_bucketed(self, event):
        if self.snapshot_trunks:
            # CUDA capture and private-pool eviction must not overlap another
            # wave's policy kernels. Cache hits share the gate; a new shape
            # drains current waves and takes exclusive access for that wave.
            with self._wave_gate:
                while True:
                    if self._exclusive_wave or self._capture_pending:
                        self._wave_gate.wait()
                        continue
                    missing=any((key:=self._key(g['arrays'])) is not None and key not in self.cache
                                for g in event['trunk_groups'])
                    if not missing:
                        self._active_waves += 1
                        exclusive=False
                        break
                    self._capture_pending += 1
                    try:
                        while self._active_waves or self._exclusive_wave:self._wave_gate.wait()
                        self._exclusive_wave=True
                        exclusive=True
                    finally:self._capture_pending -= 1
                    break
            try:
                return super().evaluate_bucketed(event)
            finally:
                with self._wave_gate:
                    if exclusive:self._exclusive_wave=False
                    else:self._active_waves -= 1
                    self._wave_gate.notify_all()
        if self.pipelined:
            return self.launch_bucketed(event)()
        # Outputs are copied before the next replay; hold the lock for the wave
        # so another lane cannot overwrite the static buffers in between.
        with self.graph_lock:
            wave = self._evaluate_policy_graphs if self.policy_graphs else super().evaluate_bucketed
            if self._arena is None:
                return wave(event)
            if self._arena_done is not None:
                self._arena_done.synchronize()  # normally complete: the last wave ended with a D2H copy
            self._arena_offset = 0
            try:
                return wave(event)
            finally:
                # Also covers a wave that failed before its final copy.
                self._arena_done = torch.cuda.Event()
                self._arena_done.record()

    @torch.inference_mode()
    def launch_bucketed(self, event):
        """Pipelined evaluators: queue one wave on the GPU and return the function that waits for it."""
        if self.prestage:
            self._prestage(event)
        with self.graph_lock:
            slot = self._next_slot
            self._next_slot = (slot + 1) % len(self._arenas)
            if self._slot_done[slot] is not None:
                self._slot_done[slot].synchronize()
            self._arena, self._arena_offset = self._arenas[slot], 0
            try:
                return self._evaluate_policy_graphs(event, defer=True)
            finally:
                self._slot_done[slot] = torch.cuda.Event()
                self._slot_done[slot].record()

    def _evaluate_policy_graphs(self, event, defer=False):
        """Evaluator.evaluate_bucketed with persistent wave token buffers and graphed
        policy groups; the trunk part and the packed result copy are unchanged.
        With `defer`, return a function that waits for this wave's own completion
        event and unpacks the result (called after releasing the lock)."""
        from time import perf_counter
        counts = event['counts']
        rows = len(counts)
        trunk_groups, policy_groups = event['trunk_groups'], event['policy_groups']
        width = max((g['arrays']['pieces'].shape[1] for g in trunk_groups), default=0)
        if not rows or rows > WAVE_ROWS or width > WAVE_PIECES:
            self.policy_graph_stats['wave_fallbacks'] += bool(rows)
            result = super().evaluate_bucketed(event)
            return (lambda: result) if defer else result
        self.model.eval()
        priors = np.zeros((rows, max(counts, default=0)), np.float32)
        start = perf_counter()
        values = torch.zeros(rows, dtype=torch.float32, device=self.device)
        moves_left = torch.zeros(rows, dtype=torch.float32, device=self.device)
        draws = torch.zeros(rows, dtype=torch.float32, device=self.device)
        tokens, global_tokens, masks = self._wave_tokens, self._wave_global, self._wave_masks
        masks[:rows].zero_()
        wanted = {i for g in policy_groups for i in g['indices']}
        host_index = lambda g: g['index'] if 'index' in g else np.asarray(g['indices'], np.int64)
        for group in trunk_groups:
            index = self.upload(host_index(group))
            value, global_token, pieces, mask, moves, draw = self.trunk_packed(group['arrays'])
            values[index] = value.float()
            moves_left[index] = moves.float()
            draws[index] = draw.float()
            if wanted.intersection(group['indices']):
                n = pieces.shape[1]
                tokens[index, :n] = pieces
                global_tokens[index] = global_token
                masks[index, :n] = mask
        outputs = [(group.get('index', group['indices']), self._line_group(group, counts, width) if 'links' in group['arrays']
                    else self._policy_group(host_index(group), group)) for group in policy_groups]
        from gpu_model import MOVES_LEFT_SCALE
        packed = torch.cat([values, moves_left * MOVES_LEFT_SCALE, draws] + [p.reshape(-1) for _, p in outputs])
        shapes = [(indices, p.shape) for indices, p in outputs]
        if not defer:
            return self._unpack_wave(packed.cpu().numpy(), rows, shapes, priors, start, len(trunk_groups), counts)
        host = torch.empty(packed.shape, dtype=packed.dtype, pin_memory=True)
        host.copy_(packed, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()

        def finish():
            ready.synchronize()
            return self._unpack_wave(host.numpy(), rows, shapes, priors, start, len(trunk_groups), counts)
        return finish

    def _unpack_wave(self, packed, rows, shapes, priors, start, trunk_calls, counts):
        from time import perf_counter
        result, plies, draw_result = packed[:rows], packed[rows:2 * rows], packed[2 * rows:3 * rows]
        offset = 3 * rows
        for indices, shape in shapes:
            if len(shape) == 1:
                from gpu_line_policy import unpack_flat
                unpack_flat(priors, np.asarray(indices), counts, packed[offset:offset + shape[0]])
                offset += shape[0]
                continue
            count = shape[0] * shape[1]
            priors[np.asarray(indices), :shape[1]] = packed[offset:offset + count].reshape(shape)
            offset += count
        with self.lock:
            self.forward_seconds += perf_counter() - start
            self.calls += trunk_calls
            self.policy_calls += len(shapes)
            self.positions += rows
        return priors, result, plies, draw_result

    def _line_group(self, group, counts, width):
        """Flat move probabilities of a wave's line policy group, by graph replay. The native
        packing already rounds every length up to a bucket, so the shapes are the key."""
        from gpu_line_policy import LINE_INPUTS, refine_shape
        arrays = group['arrays']
        if self._line_buffers is None:
            self._line_rows = torch.zeros(WAVE_ROWS, device=self.device, dtype=torch.int64)
            sizes = dict(line_pieces=1 << 15, lift=1 << 15, records=1 << 18, links=1 << 16, features=1 << 16)
            self._line_buffers = {k: torch.zeros((sizes[k], *arrays[k].shape[1:]), device=self.device,
                                                 dtype=torch.from_numpy(arrays[k]).dtype) for k in LINE_INPUTS}
        buffers, key = self._line_buffers, tuple(len(arrays[k]) for k in ('line_pieces', 'records', 'links'))
        stats = self.policy_graph_stats
        if any(len(arrays[k]) > len(buffers[k]) for k in LINE_INPUTS):
            stats['shape_fallbacks'] += 1
            return self.line_policy(self._wave_tokens, self._wave_global, group, self._wave_masks, counts)
        for k in LINE_INPUTS:
            buffers[k][:len(arrays[k])].copy_(self._host(arrays[k]), non_blocking=True)
        inputs, extra = [buffers[k][:len(arrays[k])] for k in LINE_INPUTS], {}
        if self.model.policy.refine is not None:
            shape = refine_shape(group['index'], counts, width)
            rows = np.zeros(shape[0], np.int64)
            rows[:len(group['index'])] = group['index']
            self._line_rows[:shape[0]].copy_(self._host(rows), non_blocking=True)
            key += shape
            extra = dict(rows=self._line_rows[:shape[0]], masks=self._wave_masks, shape=shape)

        def forward():
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
                return self.model.policy.flat(self._wave_tokens, self._wave_global, *inputs, **extra)
        entry = self.policy_cache.get(key)
        if entry is None:
            # No admission count: the buckets are coarse, so every shape comes back.
            if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
                stats['admission_fallbacks'] += 1
                return forward()
            entry = self.policy_cache[key] = self._capture_policy(key, forward)
            stats['captures'] += 1
            while len(self.policy_cache) > self.max_policy_graphs:
                self.policy_cache.popitem(last=False)
                stats['evictions'] += 1
        else:
            stats['replays'] += 1
        self.policy_cache.move_to_end(key)
        graph, probabilities = entry
        graph.replay()
        return probabilities.clone()

    def _policy_group(self, index, group):
        """One policy group's probabilities [rows, actions]: a graph replay when its
        bucket is cached (or admitted now), else the eager head on the same inputs."""
        from policy_transport import policy_shape
        arrays = group['arrays']
        b, a, n = policy_shape(arrays)
        actions, pairs = arrays['actions'].shape[0], arrays['destinations'].shape[0]
        key = (policy_bucket(b), policy_bucket(a), policy_bucket(n))
        stats = self.policy_graph_stats
        stats['actual_cells'] += b * a * n
        if ('row_meta' not in arrays or key[0] > POLICY_ROWS or key[0] * key[1] > POLICY_ACTIONS
                or pairs > POLICY_PAIRS or key[2] > WAVE_PIECES):
            stats['shape_fallbacks'] += 1
            return self._eager_policy(self.upload(index), n, arrays)
        self._p_index[:b].copy_(self._host(index), non_blocking=True)
        meta = np.zeros((key[0], 4), np.int64)
        meta[:b] = arrays['row_meta']
        self._p_meta[:key[0]].copy_(self._host(meta), non_blocking=True)
        self._p_actions[:actions].copy_(self._host(arrays['actions']), non_blocking=True)
        self._p_origins[:actions].copy_(self._host(arrays['from_indices']), non_blocking=True)
        self._p_pairs[:pairs].copy_(self._host(arrays['destinations']), non_blocking=True)
        self._p_approach[:pairs].copy_(self._host(arrays['destination_approach']), non_blocking=True)
        entry = self.policy_cache.get(key)
        if entry is None:
            self.policy_seen[key] += 1
            if self.policy_seen[key] < self.admission_calls or torch.cuda.mem_get_info()[0] < 2 * 1024**3:
                stats['admission_fallbacks'] += 1
                return self._eager_policy(self._p_index[:b], n, arrays)
            from time import perf_counter
            start = perf_counter()
            entry = self._capture_policy(key)
            stats['captures'] += 1
            stats['capture_seconds'] += perf_counter() - start
            while len(self.policy_cache) >= self.max_policy_graphs:
                self.policy_cache.popitem(last=False)
                stats['evictions'] += 1
            self.policy_cache[key] = entry
        else:
            stats['replays'] += 1
        self.policy_cache.move_to_end(key)
        stats['padded_cells'] += key[0] * key[1] * key[2]
        graph, probabilities = entry
        graph.replay()
        # Every policy graph shares one memory pool: copy before the next replay.
        return probabilities[:b, :a].clone()

    def _eager_policy(self, index, n, arrays):
        return self.policy_packed(self._wave_tokens[index, :n], self._wave_global[index],
                                  self._wave_masks[index, :n], arrays)

    def _policy_forward(self, key):
        """The padded-bucket policy computation a graph records; it reads only the
        static inputs and persistent wave buffers."""
        from gpu_model import pick_actions
        from gpu_policy_input import expand_actions_device, expand_device, expand_selected_device
        rows, actions, pieces = key
        dtype = torch.bfloat16 if self.amp else torch.float32
        # Two-stage head: decode (move, piece) inputs only for the ranker's top K. They are exactly
        # the values the dense expansion gives there, and the other actions' are never read.
        lazy = self.lazy_prune and getattr(getattr(self.model, 'config', None), 'policy_prune_k', 0)

        def forward():
            index = self._p_index[:rows]
            tokens, glob, masks = self._wave_tokens[index, :pieces], self._wave_global[index], self._wave_masks[index, :pieces]
            if lazy:
                acts, origins, action_mask = expand_actions_device(self._p_actions, self._p_origins, self._p_meta[:rows],
                                                                   rows, actions)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
                    cheap, top = self.model.cheap_policy(tokens, glob, acts, origins, action_mask)
                destinations, approach = expand_selected_device(self._p_pairs, self._p_meta[:rows], self._p_approach,
                                                                top, rows, pieces, dtype)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
                    full = self.model.policy(tokens, glob, masks, pick_actions(acts, top), destinations,
                                             pick_actions(origins, top), pick_actions(action_mask, top), approach,
                                             fused=self.fuse_policy)
                    logits = cheap.scatter(1, top, full)
            else:
                dense = expand_device(self._p_actions, self._p_pairs, self._p_origins, self._p_meta[:rows],
                                      self._p_approach, rows, actions, pieces, dtype)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
                    logits = self.model.policy_head(tokens, glob, masks, *dense, fused=self.fuse_policy)
            return logits.softmax(-1)
        return forward

    def _capture_policy(self, key, forward=None):
        forward = forward or self._policy_forward(key)
        if self._policy_pool is None:
            # One pool and one capture stream for every policy graph: the caching
            # allocator reuses a freed block only on the stream that freed it, so a
            # new stream per capture would give each graph its own memory.
            self._policy_pool = torch.cuda.graph_pool_handle()
            self._policy_stream = torch.cuda.Stream()
        stream = self._policy_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                forward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._policy_pool, stream=stream, capture_error_mode=self._capture_mode):
            probabilities = forward()
        torch.cuda.current_stream().wait_stream(stream)
        return graph, probabilities

    def _prestage(self, event):
        """Replace the wave's uploaded arrays by copies in this lane's pinned arena (unchanged
        values; arrays that do not fit stay as they are and _host stages them as before)."""
        local = self._lane_local
        if getattr(local, 'view', None) is None:
            arena = torch.empty(self.pinned_bytes, dtype=torch.uint8, pin_memory=True)
            local.arena, local.view = arena, arena.numpy()
            local.range = (arena.data_ptr(), arena.data_ptr() + arena.numel())
        view, offset = local.view, 0

        def stage(array):
            nonlocal offset
            start = -(-offset // 256) * 256
            if not array.nbytes or start + array.nbytes > len(view):
                return array
            staged = view[start:start + array.nbytes].view(array.dtype).reshape(array.shape)
            np.copyto(staged, array)
            offset = start + array.nbytes
            return staged

        for group in event['trunk_groups']:
            arrays = group['arrays']
            for name in TRUNK_INPUTS:
                arrays[name] = stage(arrays[name])
            if 'index' in group:
                group['index'] = stage(group['index'])
        for group in event['policy_groups']:
            arrays = group['arrays']
            for name in ('actions', 'from_indices', 'destinations', 'destination_approach',
                         'line_pieces', 'lift', 'records', 'links', 'features'):
                if name in arrays:
                    arrays[name] = stage(arrays[name])
            if 'index' in group:
                group['index'] = stage(group['index'])

    def _host(self, array):
        """A host tensor holding `array`: a slice of the pinned arena when one is
        configured and has room, else the array itself (pageable). Arrays this lane
        pre-staged are already page-locked and upload as they are."""
        if self.prestage:
            low, high = getattr(self._lane_local, 'range', (0, 0))
            if low <= array.__array_interface__['data'][0] < high:
                self.pinned_uploads += 1
                return torch.from_numpy(array)
        source = torch.from_numpy(array)
        if self._arena is None:
            return source
        nbytes = source.numel() * source.element_size()
        start = -(-self._arena_offset // 256) * 256
        if not nbytes or start + nbytes > self._arena.numel():
            self.pageable_uploads += 1
            return source
        staged = self._arena[start:start + nbytes].view(source.dtype).view(source.shape)
        staged.copy_(source)
        self._arena_offset = start + nbytes
        self.pinned_uploads += 1
        return staged

    def upload(self, array):
        return self._host(array).to(self.device, non_blocking=True)
