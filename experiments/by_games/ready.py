"""Whole training steps prepared in other processes: rows read, encoded and grouped, all in one block of reused shared memory that goes
to the GPU in one copy (about 0.4 GB; padded batches would be 1.5 GB). Padding happens there. The training process only runs the models. Same groups, targets and losses as corpus_training.grouped_loss and
LoopTeacher (tests/python/test_ready_batches.py)."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import mmap
import os
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing
import torch.nn.functional as F

_open = {}


def result_target(row, share):
    """(loss, draw, win): the game's result, with `share` of the best move's searched value when there is one."""
    value = row['value']
    outcome = torch.tensor([float(value < 0), float(value == 0), float(value > 0)])
    if row['searched'] is None:
        return outcome
    searched = torch.from_numpy(row['searched'])
    return (1 - share) * outcome + share * searched / searched.sum()


def rows_of(store, k, o):
    """The policy and value rows of update k, encoded. `o` holds the sampling options."""
    import corpus_training
    from game_store import GameStore
    key = str(store[0]), tuple(store[1])
    if key not in _open:
        _open.clear()
        _open[key] = GameStore(*store)
    play = _open[key]
    flips = lambda n, stream: np.random.default_rng([o['seed'], stream, k]).random(n) < o['mirror']
    policy = play.policy_batch(k, o['batch'], o['seed'])
    values = play.value_batch(o['results'], np.random.default_rng([o['seed'], 1, k]), o['game_power'])
    encode = lambda rows, full: corpus_training.encode(rows, full, o['threads'], lines=True)
    batch = encode([play.row(i, f) for i, f in zip(policy, flips(len(policy), 2))], True)
    values = encode([play.row(i, f) for i, f in zip(values, flips(len(values), 3))], any(g['reads_moves'] for g in o['models'].values()))
    for r in values:
        r['wdl_target'] = result_target(r, o['searched_share'])
    return batch, values


# How each input of a row grows: p pieces, a moves, r line records.
SHAPES = dict(pieces='p', relations='pp', proximity='pp', actions='a', destinations='ap', destination_approach='ap', from_indices='a',
              lines='a', contacts='a', capture='a', geometry='a', records='r', lift='p')
LINES = ('lines', 'contacts', 'capture', 'geometry', 'records', 'lift')


def joined(rows, keys):
    """The rows' inputs end to end, unpadded, with their sizes and where each row starts."""
    sizes = dict(p=[len(r['input']['pieces']) for r in rows], a=[len(r['input']['actions']) for r in rows],
                 r=[len(r['input']['records']) if 'records' in keys else 0 for r in rows])
    out = {k: torch.tensor(v) for k, v in sizes.items()}
    flat, at = {'global': torch.stack([r['input']['global'] for r in rows])}, {}
    for key in keys:
        axes = SHAPES[key]
        parts = [r['input'][key] for r in rows]
        first = next((x for x in parts if x.numel()), parts[0])
        tail, count = first.shape[len(axes):], torch.ones(len(rows), dtype=torch.long)
        for axis in axes:
            count = count * out[axis]
        for x, n in zip(parts, count.tolist()):
            if x.numel() and (x.dtype != first.dtype or x.shape[len(axes):] != tail) or x.numel() != n * int(np.prod(tail)):
                raise ValueError(f'Unexpected shape of {key}')
        flat[key] = torch.cat([x.reshape(-1, *tail) for x in parts if x.numel()] or [first.reshape(0, *tail)])
        at[key] = torch.cumsum(count, 0) - count
    return dict(sizes=out, flat=flat, at=at)


def padded(inputs, rows, moves, token_multiple=0):
    """gpu_model.collate of some rows, made on the inputs' device. `moves`: False leaves every move out (collate of value_inputs)."""
    sizes, flat, at = inputs['sizes'], inputs['flat'], inputs['at']
    n = {k: v[rows] for k, v in sizes.items()}
    if not moves:
        n = dict(n, a=torch.zeros_like(n['a']))
    pieces, actions, records = torch.stack([x.max() for x in (n['p'], n['a'], n['r'])]).tolist()
    actions = max(1, actions)
    if token_multiple:
        actions += -(1 + pieces + actions) % token_multiple
    width = dict(p=pieces, a=actions, r=records)
    count = {k: torch.arange(w, device=rows.device) for k, w in width.items()}
    real = {k: count[k][None] < n[k][:, None] for k in width}
    out = {'global': flat['global'][rows], 'piece_mask': real['p'], 'action_mask': real['a']}
    for key, start in at.items():
        axes = SHAPES[key]
        if key in LINES and not moves:
            continue
        index = start[rows]
        if len(axes) == 1:
            index, mask = index[:, None] + count[axes], real[axes]
        else:
            index = index[:, None, None] + count[axes[0]][None, :, None] * n[axes[1]][:, None, None] + count[axes[1]]
            mask = real[axes[0]][:, :, None] & real[axes[1]][:, None, :]
        source = flat[key]
        if not len(source) or 'a' in axes and not moves:
            out[key] = source.new_zeros(*mask.shape, *source.shape[1:])
            continue
        values = source[index.masked_fill(~mask, 0)]
        out[key] = values.masked_fill_(~mask.view(*mask.shape, *[1] * (values.dim() - mask.dim())), 0)
    return out


def split(tokens, m):
    """Where to cut rows in order of size (`tokens`, ascending) into micro-batches: every `micro` rows; or, with m['work'], the cuts
    with the least estimated time. A micro-batch of k rows padded to t tokens costs fixed + k * (t^2 + linear * t), in token pairs;
    it holds at most `work` token pairs (memory) and `most` rows, though always up to three, and never a single row (compiled code would
    be made again)."""
    n = len(tokens)
    if not m.get('work'):
        return list(range(0, n, m['micro'])) + [n]
    if n < 2:
        return [0, n]
    multiple = m['token_multiple'] or 1
    t = -(-np.asarray(tokens, dtype=float) // multiple) * multiple
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, dtype=int)
    best[0] = 0.
    for end in range(2, n + 1):
        width = t[end - 1]
        k = np.arange(2, min(end, max(3, min(m['most'], int(m['work'] // width ** 2)))) + 1)
        cost = best[end - k] + k * (width ** 2 + m['linear'] * width)
        chosen = int(np.argmin(cost))
        best[end], back[end] = cost[chosen] + m['fixed'], k[chosen]
    cuts = [n]
    while cuts[-1]:
        cuts.append(cuts[-1] - int(back[cuts[-1]]))
    return cuts[::-1]


def group(batch, values, models):
    """Everything an update needs, as a tree of CPU tensors. `models`: name -> micro (or work, most, fixed, linear: `split`), tokens,
    token_multiple, reads_moves, and share: the part of the policy rows this model uses (the batch is in random order)."""
    from gpu_model import MOVES_LEFT_SCALE
    from gpu_targets import has_moves_left_target
    width = max(len(r['policy']) for r in batch)
    policy = torch.zeros(len(batch), width)
    for i, r in enumerate(batch):
        policy[i, :len(r['policy'])] = r['policy']
    known = [has_moves_left_target(r) for r in values]
    reads = any(m['reads_moves'] for m in models.values())
    keys = [k for k in SHAPES if k in batch[0]['input']]
    tree = dict(policy=policy, value=torch.stack([r['wdl_target'] for r in values]), known=torch.tensor(known),
                moves=torch.tensor([float(r['moves_left']) / MOVES_LEFT_SCALE if k else 0. for r, k in zip(values, known)]),
                policy_inputs=joined(batch, keys),
                value_inputs=joined(values, [k for k in keys if k not in LINES and (reads or 'a' not in SHAPES[k])]))
    if not reads:
        tree['value_inputs']['sizes']['a'] = torch.zeros(len(values), dtype=torch.long)
    for name, m in models.items():
        def size(r):
            p, a = len(r['input']['pieces']), len(r['input']['actions'])
            return (p + a, p) if m['tokens'] else (p, a)
        for kind, rows in (('policy', batch), ('value', values)):
            used = max(2, round(len(rows) * m.get('share', 1.))) if kind == 'policy' else len(rows)
            order = sorted(range(min(used, len(rows))), key=lambda i: size(rows[i]))
            cuts = split([1 + size(rows[i])[0] for i in order], m)
            tree[f'{name}_{kind}'] = {i: torch.tensor(order[a:b]) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))}
    return tree


def groups(tree, name, kind, m):
    """(rows, padded input) of every micro-batch."""
    for rows in tree[f'{name}_{kind}'].values():
        yield rows, padded(tree[f'{kind}_inputs'], rows, kind == 'policy' or m['reads_moves'], m['token_multiple'])


def _leaves(tree, path=()):
    if isinstance(tree, torch.Tensor):
        yield path, tree
    else:
        for k, v in (tree.items() if isinstance(tree, dict) else enumerate(tree)):
            yield from _leaves(v, path + (k,))


def flatten(tree, block=None):
    """(byte array, table); written into `block` when given."""
    table, at = [], 0
    for path, t in _leaves(tree):
        table.append((path, at, t.dtype, tuple(t.shape)))
        at += -(-t.numel() * t.element_size() // 64) * 64
    if block is None:
        block = np.empty(at, np.uint8)
    if at > len(block):
        raise MemoryError(f'A step of {at >> 20} MB does not fit its {len(block) >> 20} MB of shared memory')
    for (_, start, _, _), (_, t) in zip(table, _leaves(tree)):
        flat = t.contiguous().numpy().reshape(-1).view(np.uint8)
        block[start:start + flat.size] = flat
    return block[:at], table


def unflatten(block, table):
    root = {}
    for path, start, dtype, shape in table:
        count, size = int(np.prod(shape)), torch.empty(0, dtype=dtype).element_size()
        node = root
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = block[start:start + count * size].view(dtype).view(shape)
    return root


def _shared(path, size=None):
    """A file in /dev/shm as bytes; its pages stay mapped, so a step costs no page faults after the first."""
    if size:
        with open(path, 'wb') as f:
            os.posix_fallocate(f.fileno(), 0, size)
    with open(path, 'r+b') as f:
        return np.frombuffer(mmap.mmap(f.fileno(), 0), np.uint8)


_blocks = {}


def _job(store, k, o, path):
    torch.set_num_threads(1)
    if path not in _blocks:
        _blocks[path] = _shared(path)
    block, table = flatten(group(*rows_of(store, k, o), o['models']), _blocks[path])
    return len(block), table


class Ready:
    """Updates first, first + 1, ... in order, prepared ahead by `workers` processes in `workers` + 1 blocks of `gib`."""

    def __init__(self, workers, gib=1.25):
        self.workers = workers
        self.pool = ProcessPoolExecutor(workers, mp_context=torch.multiprocessing.get_context('spawn'))
        self.paths = [f'/dev/shm/ready-{os.getpid()}-{i}' for i in range(workers + 1)]
        self.blocks = {p: _shared(p, int(gib * 2 ** 30)) for p in self.paths}

    def updates(self, store, first, last, options, device):
        store = Path(store[0]).resolve(), list(store[1])
        waiting, upcoming, free = deque(), iter(range(first, last)), deque(self.paths)

        def more():
            k = next(upcoming, None) if free else None
            if k is not None:
                path = free.popleft()
                waiting.append((path, self.pool.submit(_job, store, k, options, path)))
            return k is not None
        try:
            while more():
                pass
            while waiting:
                path, job = waiting.popleft()
                size, table = job.result()
                block = torch.from_numpy(self.blocks[path][:size]).to(device, copy=True)
                free.append(path)
                more()
                yield unflatten(block, table)
        finally:
            for _, job in waiting:
                job.cancel()
            for _, job in waiting:  # none may still write into a block that is used again
                if not job.cancelled():
                    job.exception()

    def close(self):
        self.pool.shutdown(cancel_futures=True)
        for path in self.paths:
            os.unlink(path)


def losses(model, tree, name, m, amp, moves_left_weight=.5):
    """Backward through every group; (policy, value, moves left) as detached GPU numbers."""
    device = tree['policy'].device.type
    totals = [torch.zeros((), device=device) for _ in range(3)]
    count = sum(map(len, tree[f'{name}_policy'].values()))
    for rows, inputs in groups(tree, name, 'policy', m):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits, *_ = model(inputs, return_wdl_logits=True, return_moves_left=True, policy_only=True)
        target = tree['policy'][rows, :logits.shape[1]]
        if target.shape[1] < logits.shape[1]:  # padding to a token multiple
            target = F.pad(target, (0, logits.shape[1] - target.shape[1]))
        term = -(target * logits.log_softmax(-1)).sum() / count
        cheap = getattr(model, '_cheap_policy_logits', None)
        whole = term
        if cheap is not None:
            whole = term + model.config.policy_cheap_weight * -(target * cheap.log_softmax(-1)).sum() / count
        whole.backward()
        totals[0] += term.detach()
    count, known = len(tree['value']), tree['known'].sum().clamp_min(1)
    for rows, inputs in groups(tree, name, 'value', m):
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            _, _, raw, moves = model(inputs, value_only=True, return_wdl_logits=True, return_moves_left=True)
        value = -(tree['value'][rows] * raw.log_softmax(-1)).sum() / count
        left = (F.smooth_l1_loss(moves.float(), tree['moves'][rows], reduction='none') * tree['known'][rows]).sum() / known
        (value + moves_left_weight * left).backward()
        totals[1] += value.detach()
        totals[2] += left.detach()
    return totals


def update(model, ema, optimizer, lr, tree, name, m, amp):
    """One step. Raises before the weights change when something is not finite."""
    for g in optimizer.param_groups:
        g['lr'] = lr
    optimizer.zero_grad(set_to_none=True)
    model.train()
    totals = losses(model, tree, name, m, amp)
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    policy, value, moves, gradient = torch.stack([*totals, gradient]).tolist()
    if not np.isfinite([policy, value, moves, gradient]).all():
        raise RuntimeError(f'Non-finite {name} loss or gradient')
    optimizer.step()
    ema.update(model)
    return dict(policy=policy, value=value, moves_left=moves, lr=lr, gradient_norm=gradient)


@torch.no_grad()
def label(teacher, tree, name, m, amp, moves_share, results_share):
    """The next model's targets in place: (1 - share) of the recorded ones and `share` of this teacher's answers."""
    teacher.eval()
    device = tree['policy'].device.type
    for rows, inputs in groups(tree, name, 'policy', m) if moves_share else ():
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits, *_ = teacher(inputs)
        width = min(logits.shape[1], tree['policy'].shape[1])
        answer = torch.zeros_like(tree['policy'][rows])
        answer[:, :width] = logits.float().softmax(-1)[:, :width]
        tree['policy'][rows] = (1 - moves_share) * tree['policy'][rows] + moves_share * answer
    for rows, inputs in groups(tree, name, 'value', m) if results_share else ():
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            _, _, raw, moves = teacher(inputs, value_only=True, return_wdl_logits=True, return_moves_left=True)
        tree['value'][rows] = (1 - results_share) * tree['value'][rows] + results_share * raw.float().softmax(-1)
        tree['moves'][rows] = (1 - results_share) * tree['moves'][rows] + results_share * moves.float() * tree['known'][rows]
