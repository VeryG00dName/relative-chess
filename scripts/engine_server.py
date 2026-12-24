#!/usr/bin/env python3
"""Local engine service for the web UI: trained checkpoints and pinned Apeiron.

Serves 127.0.0.1 only, for the page at http://localhost:8787 (CORS). Nothing
here writes replay, labels or training data; the browser may save Apeiron
answers in its local analysis/game records.

    GET  /status       never waits for a search: running job, progress, GPU state
    GET  /checkpoints  rebuild checkpoints under runs/, newest first
    GET  /apeiron      pinned Apeiron versions (eval/apeiron*.json); the series pin is the default
    POST /search       {job, engine, position, base, moves, seed, top, lines, pv_plies}
                       -> analysis; zero inspection limits mean all available
    POST /cancel       {job}: a checkpoint search stops at its next search wave
                       (the wave in progress finishes); an Apeiron request is
                       cancelled by stopping that Apeiron process
One search runs at a time; later ones queue. Owned PUCT requests retain exact
trees and add fresh visits. Gumbel and legacy unowned requests start fresh.

GPU policy (--gpu-policy): `idle` (default) uses CUDA only while no project
training/evaluation process is live and CPU otherwise (one GPU job at a time);
`share` uses CUDA even then, an explicit choice to share the GPU with
production; `never` stays on CPU.

    python scripts/run_web_engine.py [--port 8788] [--gpu-policy idle|share|never]
"""
import argparse
import hashlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import select
import threading
import time
import traceback
import zipfile

import relative_chess_native as native
import torch
from eval_apeiron import Apeiron, move_token, parse_move, position_to_icn
from eval_native import NativePool
from gpu_model import ARCHITECTURE, Evaluator, RelativeTransformer
from study import ROOT, Engine, apeiron_binary, binary_path
from web_search_sessions import Sessions, canonical, owner_of

ORIGINS = {'http://localhost:8787', 'http://127.0.0.1:8787'}
MAX_VISITS = 1 << 14
TIMED_VISITS = 1 << 20  # a time limit ends these searches (or the tree's memory limit)
MOVES_LEFT = dict(slope=.002, max=.05, threshold=.75)  # as in the rebuild evaluation config
GUMBEL = dict(considered=16, c_visit=50., c_scale=1.)  # as in rebuild-v3 self-play
GPU_JOB_PREFIXES = ('gpu_', 'eval_', 'selfplay_', 'cuda_graph_', 'bench_', 'tune_search',
                    'target_scale_offline', 'model_bench', 'engine_server', 'paper_muon',
                    'learner_sweep', 'guarded_gpu', 'overnight_python', 'finish_review_only')
CACHED_MODELS = 4


def inspection_options(request):
    options = {k:int(request.get(k, default)) for k,default in [('top',0),('lines',3),('pv_plies',24)]}
    if any(v < 0 for v in options.values()) or options['pv_plies'] > 256:
        raise ValueError('Analysis limits must be nonnegative; PV plies 0 (all) or 1..256')
    if 'line_mode' in request:
        if request['line_mode'] not in ('branches', 'root_moves'):
            raise ValueError('Unknown line mode')
        options['line_mode'] = request['line_mode']
    if 'line_offset' in request:
        options['line_offset'] = int(request['line_offset'])
        if options['line_offset'] < 0:
            raise ValueError('Line offset must be nonnegative')
    return options


def site_move(token):
    return parse_move(token.replace('>', ' ').replace('=', ' '))


class ApeironWeb(Apeiron):
    """Display-only adapter linked to the pinned source; match client unchanged."""
    def request(self, icn, milliseconds, seed, strength=8, max_depth=None, multipv=1, pv_plies=24):
        body = dict(icn=icn, fixed_time=milliseconds, seed=seed, strength=strength,
                    max_depth=max_depth, multipv=multipv, pv_plies=pv_plies)
        self.process.stdin.write(json.dumps(body)+'\n');self.process.stdin.flush()
        if not select.select([self.process.stdout],[],[],max(self.timeout,milliseconds/1000*4+1))[0]:
            raise TimeoutError('Apeiron analysis deadline exceeded')
        line = self.process.stdout.readline()
        if not line:raise RuntimeError('Apeiron analysis process stopped')
        answer=json.loads(line)
        if answer.get('panic'):raise RuntimeError(answer['panic'])
        return answer


class Cancelled(Exception):
    pass


def apeiron_versions(root=ROOT):
    """Pinned Apeiron builds the page may use, by upstream version: the evaluation
    series pin (eval/apeiron.json, the default) and other pinned manifests, each with
    its match binary and, when built, its analysis adapter (scripts/build_apeiron_web.py)."""
    found = {}
    for path in sorted(Path(root, 'eval').glob('apeiron*.json')):
        manifest = json.loads(path.read_text())
        if 'commit' not in manifest or 'upstream_version' not in manifest:
            continue
        series = path.name == 'apeiron.json'
        target = manifest.get('target_directory')
        name = manifest.get('label', manifest['upstream_version'])  # the same version may be pinned again with more threads
        found[name] = dict(
            version=name, commit=manifest['commit'], series=series, threads=manifest.get('threads', 1),
            binary=Path(target) / 'release/sprt' if target else Path(apeiron_binary()),
            web=Path(os.environ.get('RELATIVE_CHESS_APEIRON_WEB',
                                    '/tmp/relative-chess-apeiron-web-target/release/relative-chess-apeiron-web'))
            if series else Path(target + '-web') / 'release/relative-chess-apeiron-web')
    return found


def is_checkpoint(path):
    """Cheap format check from the pickled header, without loading tensors."""
    try:
        with zipfile.ZipFile(path) as archive:
            header = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
            return ARCHITECTURE.encode() in archive.read(header)
    except (OSError, StopIteration, zipfile.BadZipFile):
        return False


def project_script(path, root):
    """Include sibling worktrees, whose scripts may own the same physical GPU."""
    path, root = Path(path).resolve(), Path(root).resolve()
    project_name = root.name.split('-web-')[0]
    return root in path.parents or (path.parent.name == 'scripts' and
        path.parent.parent.parent == root.parent and path.parent.parent.name.startswith(project_name))


def project_gpu_jobs(root=ROOT):
    """Live project training/evaluation processes (the production GPU users)."""
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = proc.joinpath('cmdline').read_bytes().decode().split('\0')
            cwd = proc.joinpath('cwd').resolve()
        except (OSError, UnicodeError):
            continue
        for arg in args:
            name = Path(arg).name
            if name.endswith('.py') and name.startswith(GPU_JOB_PREFIXES):
                if project_script(cwd / arg, root):
                    found.append(f'{name} (pid {proc.name})')
                    break
    return found


class Service:
    def __init__(self, root=ROOT, gpu_policy='idle', search_threads=1, log_dir=None, gpu_jobs=project_gpu_jobs,
                 tree_cache_mib=512, tree_cache_entries=8, tree_idle_seconds=600, tree_search_mib=4096):
        self.root, self.gpu_policy, self.search_threads = Path(root), gpu_policy, search_threads
        self.log_dir = Path(log_dir or self.root / 'runs/engine-server')
        self.gpu_jobs = gpu_jobs
        self.search_lock = threading.Lock()   # one search at a time
        self.state_lock = threading.Lock()    # status, cancellation, caches; never held during a search
        self.current, self.waiting, self.cancelled = None, 0, set()
        self.waiting_jobs = set()
        self.apeiron_lock = threading.RLock()
        self.formats, self.models = {}, {}
        self.sessions = Sessions(tree_cache_mib << 20, tree_cache_entries, tree_idle_seconds)
        self.tree_search_bytes = tree_search_mib << 20
        self.gpu_state = dict(policy=gpu_policy, checked=0., busy=[], device=None, reason='not checked yet')
        self.rules = Engine(binary_path())
        self.apeiron = self.apeiron_identity = self.apeiron_version = None
        self.apeiron_builds = apeiron_versions()  # project manifests, whatever the checkpoint root
        self.default_apeiron = next(v for v, b in self.apeiron_builds.items() if b['series'])
        self.icn_cache = None

    # -- status and listing (never wait for a search) --------------------------------
    def status(self):
        with self.state_lock:
            current = dict(self.current) if self.current else None
            if current:
                current['elapsed'] = time.time() - current['started']
            return dict(ok=True, current=current, queued=self.waiting, gpu=dict(self.gpu_state),
                        loaded=[dict(checkpoint=k[0], device=k[2]) for k in self.models],
                        retained_trees=len(self.sessions.trees),
                        tree_memory=dict(search_limit_bytes=self.tree_search_bytes,
                                         inactive_cache_limit_bytes=self.sessions.max_bytes))

    def checkpoints(self):
        found = []
        for path in sorted(self.root.glob('runs/**/model-*.pt')):
            # Round checkpoints only (model-<round>.pt): other files named model-* (warm starts,
            # exports) have no round and must not break the listing.
            if not path.stem.split('-', 1)[1].isdigit():
                continue
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            with self.state_lock:
                known = self.formats.get(key)
            if known is None:
                known = is_checkpoint(path)
                with self.state_lock:
                    self.formats[key] = known
            if known:
                found.append(dict(path=str(path.relative_to(self.root)), run=str(path.parent.relative_to(self.root / 'runs')),
                                  round=int(path.stem.split('-')[-1]), modified=stat.st_mtime))
        found.sort(key=lambda c: c['modified'], reverse=True)
        return dict(checkpoints=found)

    def apeiron_info(self):
        return dict(default=self.default_apeiron,
                    versions=[dict(version=v, commit=b['commit'][:7], series=b['series'],
                                   available=b['binary'].is_file(), lines=b['web'].is_file())
                              for v, b in self.apeiron_builds.items()])

    # -- job lifecycle -----------------------------------------------------------------
    def cancel(self, job):
        with self.state_lock:
            if len(self.cancelled) > 1024:
                protected = self.waiting_jobs | ({self.current['job']} if self.current else set())
                self.cancelled.intersection_update(protected)
            self.cancelled.add(job)
        with self.apeiron_lock:
            with self.state_lock:
                current, apeiron = self.current, self.apeiron
            if current and current['job'] == job and current['kind'] == 'apeiron' and apeiron:
                try:
                    apeiron.process.kill()  # blocked request then reports cancellation
                except ProcessLookupError:
                    pass
        return dict(cancelled=True, running=bool(current and current['job'] == job))

    def is_cancelled(self, job):
        with self.state_lock:
            return job in self.cancelled

    def search(self, request):
        job, engine = int(request['job']), request['engine']
        with self.state_lock:
            self.waiting += 1
            self.waiting_jobs.add(job)
        with self.search_lock:
            with self.state_lock:
                self.waiting -= 1
                self.waiting_jobs.discard(job)
                if job in self.cancelled:  # cancelled while queued
                    self.cancelled.discard(job)
                    return dict(job=job, cancelled=True)
                self.current = dict(job=job, kind=engine['kind'], started=time.time(), waves=0,
                                    visits=engine.get('visits'))
            try:
                if engine['kind'] == 'checkpoint':
                    analysis = self.checkpoint_search(job, request)
                elif engine['kind'] == 'apeiron':
                    analysis = self.apeiron_search(job, request)
                else:
                    raise ValueError(f'Unknown engine kind {engine["kind"]!r}')
                if self.is_cancelled(job):raise Cancelled
                return dict(job=job, cancelled=False, analysis=analysis)
            except Cancelled:
                return dict(job=job, cancelled=True)
            finally:
                with self.state_lock:
                    self.current = None
                    self.cancelled.discard(job)

    def tick(self, job):
        """Stop callback, called once per search wave (one leaf per wave for one game)."""
        with self.state_lock:
            if self.current:
                self.current['waves'] += 1
            return job in self.cancelled

    # -- trained checkpoints -----------------------------------------------------------
    def device(self):
        """Device for the next checkpoint search under the GPU policy."""
        now = time.time()
        with self.state_lock:
            fresh = now - self.gpu_state['checked'] < 2.
        if not fresh:
            busy = self.gpu_jobs() if self.gpu_policy == 'idle' else []
            if self.gpu_policy == 'never':
                device, reason = 'cpu', 'GPU policy: never'
            elif busy:
                device, reason = 'cpu', 'training/evaluation is using the GPU'
            elif not torch.cuda.is_available():
                device, reason = 'cpu', 'CUDA unavailable'
            else:
                device, reason = 'cuda', ('GPU idle' if self.gpu_policy == 'idle'
                                          else 'GPU shared with production by explicit policy')
            with self.state_lock:
                self.gpu_state = dict(policy=self.gpu_policy, checked=now, busy=busy, device=device, reason=reason)
                if device == 'cpu':  # release GPU copies once the GPU is no longer ours to use
                    self.sessions.clear(device='cuda')
                    for key in [k for k in self.models if k[2] == 'cuda']:
                        del self.models[key]
            if device == 'cpu' and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        with self.state_lock:
            return self.gpu_state['device'], self.gpu_state['reason']

    def evaluator(self, relative, device):
        path = (self.root / relative).resolve()
        if (self.root / 'runs') not in path.parents or not is_checkpoint(path):
            raise ValueError('Choose a rebuild checkpoint under runs/')
        key = (str(path.relative_to(self.root)), path.stat().st_mtime_ns, device)
        with self.state_lock:
            cached = self.models.pop(key, None)
            if cached:
                self.models[key] = cached  # most recently used last
                return cached
        model, saved = RelativeTransformer.load(path, device, weights='ema')
        info = dict(updates=saved.get('updates_done'), iteration=saved.get('iteration'), ema='ema' in saved,
                    moves_left_head=model.moves_left_trained,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        run=saved.get('run_configuration',{})
        info['gumbel']=dict(considered=run.get('gumbel_considered',16),c_visit=run.get('gumbel_c_visit',50.),
                            c_scale=run.get('gumbel_c_scale',1.))
        if not run and model.config.policy_lines is not None:  # students of self-play on the TPU: its search settings
            info['gumbel'] = dict(considered=32, base_considered=16, piece_extra=1, c_visit=50., c_scale=1.)
        if run.get('gumbel_piece_extra'):
            info['gumbel'].update(base_considered=run.get('gumbel_base_considered',16),piece_extra=run['gumbel_piece_extra'])
        del saved
        if device == 'cuda':
            # One game means one leaf per GPU call; trunk CUDA graphs cut the per-call
            # cost (512 visits: 8.0 s eager vs 3.2 s, sharing the GPU with training). Policy
            # graphs (as self-play and reviews use) replay the head instead of launching its
            # ~90 kernels from Python each wave; pinned uploads stage inputs asynchronously.
            from gpu_cuda_graph import GraphEvaluator
            evaluator = GraphEvaluator(model.eval(), max_cache_bytes=1 << 30, pinned_bytes=64 << 20, policy_graphs=True,
                                       pipelined=True, pinned_slots=3)  # timed searches keep two waves in flight
            # Every leaf's moves are encoded and scored with its value: the same search, about five times
            # the visits per second for one game (runs/website-20261224/speed_check.py).
            evaluator.reads_moves = True
        else:
            evaluator = Evaluator(model.eval(), 'cpu', False)
        with self.state_lock:
            self.models[key] = (evaluator, info)
            while len(self.models) > CACHED_MODELS:
                old = next(iter(self.models))
                for tree in list(self.sessions.trees.values()):
                    if tree.pool.evaluator is self.models[old][0]:
                        self.sessions.drop(tree)
                del self.models[old]
        return evaluator, info

    def checkpoint_search(self, job, request):
        engine, position = request['engine'], request['position']
        limits = inspection_options(request)
        visits, leaves = int(engine.get('visits', 512)), int(engine.get('leaves', 1))
        milliseconds = int(engine.get('milliseconds') or 0)  # 0: by visits
        if milliseconds and not 10 <= milliseconds <= 60000:
            raise ValueError('A time limit must be 10..60000 ms')
        if not 1 <= visits <= MAX_VISITS or not 1 <= leaves <= 32:
            raise ValueError(f'Visits must be 1..{MAX_VISITS} and leaves per wave 1..32')
        search = engine.get('search', 'puct')
        if search not in ('puct', 'gumbel'):
            raise ValueError(f'Unknown search {search!r}')
        if milliseconds and search == 'gumbel':
            raise ValueError('A time limit needs PUCT: Gumbel search divides a fixed number of visits')
        owner = owner_of(request)
        device, reason = self.device()
        evaluator, info = self.evaluator(engine['checkpoint'], device)
        bonus = MOVES_LEFT if engine.get('moves_left', True) and info['moves_left_head'] else None
        seed = int(request.get('seed', 0))
        settings = dict(checkpoint=info['checkpoint_sha256'], device=device,
                        runtime=type(evaluator).__name__, seed=seed, search=search, leaves=leaves,
                        bonus=bonus, draw_score=float(engine.get('draw_score', -.1)),
                        twofold_draw=bool(engine.get('twofold_draw', True)),
                        rules=native.RULES_VERSION, resolver=native.RESOLVER_VERSION, schema=native.TENSOR_SCHEMA)
        if search == 'gumbel' and owner:
            self.sessions.clear(owner=owner)  # inspection may persist, new Gumbel searches never reuse
        factory = lambda: NativePool([position], seed, evaluator, max_batch=64,
            search_threads=self.search_threads, private_pool=True, moves_left=bonus,
            draw_score=settings['draw_score'], twofold_draw=settings['twofold_draw'],
            gumbel=info.get('gumbel', GUMBEL) if search == 'gumbel' else None)
        start, memory_stop, tree_bytes = time.perf_counter(), False, 0  # the clock runs from here, model loading excluded
        ahead = bool(milliseconds and getattr(evaluator, 'pipelined', False))
        tree = self.sessions.acquire(request, canonical(settings), device, factory, self.rules)
        tree.generation += 1
        tree.analysis = None
        def progress(counts, stats):
            nonlocal memory_stop, tree_bytes
            nodes, slots = native.live_tree()
            # A cheap conservative process-local tree estimate between waves;
            # full idle-tree accounting is refreshed by the inspector below.
            tree_bytes = nodes * 2048 + slots * 128
            if tree_bytes > self.tree_search_bytes:
                self.sessions.evict_inactive(tree)
                nodes, slots = native.live_tree()
                tree_bytes = nodes * 2048 + slots * 128
            memory_stop = counts[0] > 0 and tree_bytes > self.tree_search_bytes
            with self.state_lock:
                if self.current:
                    self.current.update(fresh_visits=stats['new_simulations'], root_visits=counts[0],
                                        retained_visits=counts[0]-stats['new_simulations'])
        try:
            try:
                result = tree.pool.search([True], TIMED_VISITS if milliseconds else visits, stop=lambda: self.tick(job) or memory_stop,
                    leaves=leaves, visit_budget='new', on_progress=progress, preserve_on_stop=True, ahead=ahead,
                    deadline=start + milliseconds / 1000 if milliseconds else None)[0]
            except KeyboardInterrupt:
                if self.is_cancelled(job):
                    raise Cancelled from None
                if not memory_stop:
                    raise
                result = json.loads(tree.pool.session.eval_results())[0]
            base = dict(kind='checkpoint', checkpoint=engine['checkpoint'], iteration=info['iteration'],
                updates=info['updates'], weights='ema' if info['ema'] else 'online', device=device,
                device_reason=reason, seed=seed, visits_requested=None if milliseconds else visits, leaves_per_wave=leaves,
                milliseconds=milliseconds or None, waves_in_flight=1 + ahead,
                search=search, visit_budget='new', moves_left_bonus=bonus, moves_left_head=info['moves_left_head'],
                rules_version=native.RULES_VERSION, resolver_version=native.RESOLVER_VERSION,
                tensor_schema=native.TENSOR_SCHEMA, perspective='side_to_move', side=position['turn'],
                seconds=time.perf_counter()-start,
                tree_memory=dict(limit_bytes=self.tree_search_bytes, estimated_bytes=tree_bytes,
                                 inactive_cache_limit_bytes=self.sessions.max_bytes),
                stop_reason=('memory_limit' if memory_stop else 'time_limit') if milliseconds else
                            'memory_limit' if memory_stop and result['search']['new_simulations'] < visits else 'completed')
            tree.analysis = base
            answer = self.checkpoint_snapshot(tree, result, limits)
            tree.analysis = answer
            self.sessions.prune(protect=tree)
            return answer
        except Cancelled:
            # NativePool finalized the wave. Retain its completed work for the next request.
            self.sessions.prune(protect=tree)
            raise
        except BaseException:
            if tree.id in self.sessions.trees:
                self.sessions.drop(tree)
            else:
                tree.pool.close()
            raise
        finally:
            if owner is None:
                tree.pool.close()

    def checkpoint_snapshot(self, tree, result, limits):
        pool = tree.pool
        record = json.loads(pool.session.root_records([True]))[0]
        inspected = json.loads(pool.session.inspect_search(root=0, **limits))
        candidates = inspected['candidates']
        gumbel = record['gumbel']
        if not gumbel:
            for candidate in candidates:
                candidate.pop('improved', None)
        stats = json.loads(pool.session.stats())
        variations = inspected['variations']
        tree.estimated_bytes = inspected['estimated_tree_bytes']
        tree.touched = time.monotonic()
        base = tree.analysis or {}
        fresh = result['search']['new_simulations']
        return dict(base, considered=gumbel['considered'] if gumbel else None,
            root_visits=result['root_visits'], fresh_visits=fresh, retained_visits=result['retained_visits'],
            budget_complete=(base.get('stop_reason') != 'memory_limit' if base.get('milliseconds')
                             else fresh == base.get('visits_requested')),
            stop_reason='terminal' if record['status']['state'] != 'playing' else base.get('stop_reason','completed'),
            moves_left=record['moves_left'] if base.get('moves_left_head') else None,
            q=record['q'], net=record['estimate'], action_count=record['action_count'], mv=result['mv'],
            terminal=record['status'] if record['status']['state'] != 'playing' else None,
            candidates=candidates, variations=variations,
            principal_variation=inspected['principal_variation'],
            root_expanded=inspected['root_expanded'], nodes=inspected['tree_nodes'], search_stats=stats,
            depth=dict(batch_max_plies=result['search']['maximum_depth'],
                       batch_mean_plies=result['search']['depth_sum']/fresh if fresh else None,
                       tree_max_plies=inspected['tree_max_plies'], depth_limit_plies=inspected['depth_limit_plies'],
                       cutoffs=result['search']['depth_cutoffs']),
            tree=dict(id=tree.id, generation=tree.generation, reused=result['retained_visits'] > 0,
                      reset_reason=tree.reuse_reason, estimated_bytes=tree.estimated_bytes) if tree.owner else None,
            candidates_complete=inspected['candidates_complete'], candidate_total=record['action_count'],
            inspection_limits=limits, pv_available=True, line_mode=inspected['line_mode'],
            next_line_offset=inspected['next_offset'], lines_complete=inspected['lines_complete'],
            pv_note='Principal line first; other searched continuations ranked by visit support. '
                    'Lines may share a first move. An exact mate endpoint does not prove a forced mate from the root.')

    def inspect(self, request):
        with self.search_lock:
            tree = self.sessions.lookup(request['tree_id'], owner_of(request), int(request['generation']))
            if request.get('position') != tree.position or tree.analysis is None:
                raise ValueError('Inspection does not match this completed analysis')
            result = json.loads(tree.pool.session.eval_results())[0]
            return dict(analysis=self.checkpoint_snapshot(tree, result, inspection_options(request)))

    def reset(self, request):
        with self.search_lock:
            owner = owner_of(request)
            if owner is None:
                raise ValueError('Reset requires a search owner')
            return dict(released=self.sessions.clear(owner=owner))

    # -- Apeiron -----------------------------------------------------------------------
    def opponent(self, version):
        with self.apeiron_lock:
            return self._opponent_locked(version)

    def _opponent_locked(self, version):
        # One Apeiron process at a time; another version replaces it.
        if self.apeiron is None or self.apeiron.process.poll() is not None or self.apeiron_version != version:
            self.close_apeiron()
            build = self.apeiron_builds[version]
            identity = json.loads(subprocess.check_output([str(build['binary']), 'commit-info'], text=True))
            if not identity['commit'] or not build['commit'].startswith(identity['commit']) or identity['dirty']:
                raise RuntimeError(f'Apeiron binary does not match the pinned {version} commit')
            self.log_dir.mkdir(parents=True, exist_ok=True)
            stamp, name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'), version.replace(' · ', '-').replace(' ', '-')
            apeiron = (ApeironWeb(build['web'], self.log_dir / f'apeiron-web-{name}-{stamp}.log', threads=build['threads']) if build['web'].is_file()
                       else Apeiron(build['binary'], self.log_dir / f'apeiron-{name}-{stamp}.log', threads=build['threads']))
            with self.state_lock:
                self.apeiron, self.apeiron_identity, self.apeiron_version = apeiron, identity['commit'], version
        return self.apeiron

    def icn(self, position, base, moves):
        """The game's start plus its moves when they reach this position, so Apeiron
        sees repetitions; otherwise the current setup alone (`full_history` False)."""
        if base and not base.get('history') and moves:
            key = json.dumps(base, sort_keys=True)
            cached = self.icn_cache
            if cached and cached[0] == key and moves[:len(cached[1])] == cached[1]:
                replay, done = cached[2], cached[1]
            else:
                replay, done = base, []
            for mv in moves[len(done):]:
                replay = self.rules.request('play', position=replay, mv=mv)['position']
            self.icn_cache = (key, list(moves), replay)
            if all(replay.get(k) == position.get(k) for k in ('pieces', 'turn', 'halfmove', 'fullmove', 'castling', 'ep')):
                return position_to_icn(base) + ' ' + '|'.join(map(move_token, moves)), True
        return position_to_icn(dict(position, history=[])), not position.get('history')

    def apeiron_search(self, job, request):
        engine, position = request['engine'], request['position']
        level, milliseconds = int(engine.get('level', 1)), int(engine.get('milliseconds', 1000))
        depth = int(engine.get('depth') or 0) or None
        if not 1 <= level <= 8 or not 10 <= milliseconds <= 60000 or (depth and not 1 <= depth <= 100):
            raise ValueError('Apeiron level must be 1..8, time 10..60000 ms, depth 1..100')
        seed = int(request.get('seed', 0))
        limits=inspection_options(request)
        multipv=int(engine.get('multipv',1))
        if multipv < 0:raise ValueError('MultiPV must be nonnegative (0 means all available)')
        version = engine.get('version') or self.default_apeiron
        if version not in self.apeiron_builds:
            raise ValueError(f'Unknown Apeiron version {version!r}; pinned: {", ".join(self.apeiron_builds)}')
        if self.apeiron_builds[version]['threads'] > 1 and multipv != 1:
            raise ValueError(f'Apeiron {version} uses its threads for one line only: set "Analysis lines (MultiPV)" to 1')
        icn, full_history = self.icn(position, request.get('base'), request.get('moves') or [])
        start = time.perf_counter()
        try:
            opponent=self.opponent(version)
            if self.is_cancelled(job):raise Cancelled
            answer = (opponent.request(icn,milliseconds,seed,level,depth,multipv,limits['pv_plies']) if isinstance(opponent,ApeironWeb)
                      else opponent.request(icn, milliseconds, seed, level, depth))
        except (RuntimeError, TimeoutError, OSError, ValueError):
            self.close_apeiron()
            if self.is_cancelled(job):
                raise Cancelled from None
            raise
        if self.is_cancelled(job):
            raise Cancelled
        selected=site_move(answer['bestmove_token']) if answer.get('bestmove_token') else parse_move(answer['bestmove']) if answer.get('bestmove') else None
        if selected is None:
            raise ValueError('Apeiron returned no move')
        variations=[]
        for line in answer.get('variations',[]):
            moves=[];current=position;stop=line.get('stop','searched_frontier')
            for token in line['moves']:
                try:
                    mv=site_move(token)
                    played=self.rules.request('play',position=current,mv=mv)
                except (RuntimeError,ValueError) as error:
                    stop='referee_frontier';break
                moves.append(mv);current=played['position']
                if played['status']['state']!='playing':stop='terminal';break
            if moves:variations.append(dict(moves=moves,stop=stop,score=line.get('score'),depth=line.get('depth'),source='apeiron_search'))
        candidates=[dict(id=i,mv=v['moves'][0],score=v['score'],depth=v['depth']) for i,v in enumerate(variations)]
        if selected not in [c['mv'] for c in candidates]:candidates.insert(0,dict(id='chosen',mv=selected,score=answer.get('score')))
        return dict(kind='apeiron', commit=self.apeiron_identity, version=version, level=level, depth=depth,
                    milliseconds=milliseconds, seed=seed,
                    full_history=full_history, seconds=time.perf_counter() - start, side=position['turn'],
                    score=answer.get('score'), score_units='as reported by Apeiron',
                    reported=dict((k, answer[k]) for k in ('elapsed_ms', 'depth', 'nodes','tt_capacity','tt_used') if k in answer),
                    mv=selected, nodes=answer.get('nodes'), multipv=answer.get('multipv',1), candidates=candidates,
                    variations=variations, principal_variation=variations[0]['moves'] if variations else [],
                    pv_available=isinstance(opponent,ApeironWeb), inspection_limits=limits,
                    candidates_complete=True, candidate_total=None,
                    pv_note='Apeiron reports the requested MultiPV lines. Skill-limited choices may have only a one-move line; root coverage is not reported.',
                    raw_engine=answer)

    def close_apeiron(self):
        with self.apeiron_lock:
            with self.state_lock:
                apeiron, self.apeiron = self.apeiron, None
            if apeiron:
                apeiron.close()

    def close(self):
        self.sessions.clear()
        self.close_apeiron()
        self.rules.close()


def handler(service):
    class Handler(BaseHTTPRequestHandler):
        def cors(self):
            origin = self.headers.get('Origin')
            if origin in ORIGINS:
                self.send_header('Access-Control-Allow-Origin', origin)
                self.send_header('Vary', 'Origin')

        def reply(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.cors()
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.cors()
            self.send_header('Access-Control-Allow-Methods', 'GET, POST')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.end_headers()

        def do_GET(self):
            try:
                if self.path == '/status':
                    return self.reply(200, service.status())
                if self.path == '/checkpoints':
                    return self.reply(200, service.checkpoints())
                if self.path == '/apeiron':
                    return self.reply(200, service.apeiron_info())
                self.reply(404, dict(error='Unknown path'))
            except Exception as error:
                traceback.print_exc()
                self.reply(500, dict(error=f'{type(error).__name__}: {error}'))

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                if self.path == '/search':
                    return self.reply(200, service.search(body))
                if self.path == '/inspect':
                    return self.reply(200, service.inspect(body))
                if self.path == '/reset':
                    return self.reply(200, service.reset(body))
                if self.path == '/cancel':
                    return self.reply(200, service.cancel(int(body['job'])))
                self.reply(404, dict(error='Unknown path'))
            except Exception as error:  # report to the page; the service keeps running
                traceback.print_exc()
                self.reply(400, dict(error=f'{type(error).__name__}: {error}'))

        def log_message(self, format, *args):
            if not self.path.startswith('/status'):
                print(f'{self.address_string()} {format % args}', flush=True)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8788)
    parser.add_argument('--root', type=Path, default=ROOT, help='Checkout whose runs/ and eval/ the page shows')
    parser.add_argument('--gpu-policy', choices=('idle', 'share', 'never'), default='idle')
    parser.add_argument('--search-threads', type=int, choices=range(1, 17), default=1)
    parser.add_argument('--cpu-threads', type=int, default=2, help='Torch threads for CPU inference (128 visits: 1.2 s with 2, 1.1 s with 4)')
    parser.add_argument('--tree-cache-mib', type=int, default=512, help='Inactive retained-tree cache RAM estimate')
    parser.add_argument('--tree-search-mib', type=int, default=4096, help='Search-tree RAM estimate before an active search stops')
    parser.add_argument('--tree-cache-entries', type=int, default=8)
    parser.add_argument('--tree-idle-seconds', type=int, default=600)
    parser.add_argument('--policy-cells', type=int, default=1 << 18,
                        help='Native policy-group cell budget (2^18: waves split into groups of similar move counts; '
                             'runs/policy-grouping-20261101: policy GPU time -24%%, root priors within the padding tolerance)')
    args = parser.parse_args()
    if min(args.tree_cache_mib, args.tree_search_mib, args.tree_cache_entries, args.tree_idle_seconds) < 1:
        parser.error('Tree cache limits must be positive')
    if getattr(native, 'INFERENCE_SCHEMA', 0) < 4:
        raise SystemExit('Native extension predates the rebuild; install it with scripts/build_native.sh')
    if args.policy_cells < 1:
        parser.error('--policy-cells must be positive')
    import eval_native
    eval_native.POLICY_CELLS = args.policy_cells
    torch.set_num_threads(args.cpu_threads)
    service = Service(root=args.root.resolve(), gpu_policy=args.gpu_policy, search_threads=args.search_threads,
                      tree_cache_mib=args.tree_cache_mib, tree_cache_entries=args.tree_cache_entries,
                      tree_idle_seconds=args.tree_idle_seconds, tree_search_mib=args.tree_search_mib)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler(service))
    print(f'engine service on http://127.0.0.1:{args.port} (GPU policy {args.gpu_policy}, '
          f'{args.search_threads} search threads, {args.cpu_threads} CPU inference threads, '
          f'policy cells {args.policy_cells})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.close()


if __name__ == '__main__':
    main()
