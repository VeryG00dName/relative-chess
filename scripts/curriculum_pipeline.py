"""Shared, source-preserving curriculum discovery. No learner or opponent data.

Geometry selects diversity/splits; only complete rule states identify proofs.
Every positive, including a cached positive, passes the frozen verifier.
"""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import threading
import time

from endgame_curriculum import FORMAT, Oracle, digest, geometry_key, position_key
from gpu_rules import RULES_VERSION
from gpu_schema import SCHEMA, RESOLVER_VERSION


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':')) + '\n')
    tmp.replace(path)


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def family(position):
    """Structural oracle eligibility, not a statement that the position is won."""
    pcs = position['pieces']
    colors = Counter(p['color'] for p in pcs)
    if (not 2 < len(pcs) <= 6 or set(colors) != {'white', 'black'} or min(colors.values()) != 1
            or any(p['kind'] not in 'KQRBN' for p in pcs)
            or position['rules'].get('bounds') is not None or position.get('castling') or position.get('ep')):
        return None
    attacker = max(colors, key=colors.get)
    order = {'K':0, 'Q':1, 'R':2, 'B':3, 'N':4}
    return ''.join(sorted((p['kind'] for p in pcs if p['color'] == attacker), key=order.__getitem__))


def make_candidate(position, *, source, group, split='train', origin=None, **extra):
    if source not in ('generated', 'selfplay', 'retained') or split not in ('train', 'holdout'):
        raise ValueError('Only own generated/self-play/retained data and explicit splits are accepted')
    name = family(position)
    if name is None:
        return None
    return dict(position=deepcopy(position), key=position_key(position), geometry=geometry_key(position),
                family=name, source=source, group=group, split=split, origin=origin or {}, **extra)


def bound_bucket(bound):
    return '01-03' if bound <= 3 else '04-09' if bound <= 9 else '10-21' if bound <= 21 else '22+'


def balanced_take(candidates, count, *, seed, per_group=None):
    """Material first, then source/depth and game; lineage cap is global."""
    rng = random.Random(seed)
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for c in candidates:
        strata[c['family']][(c['source'], bound_bucket(c['bound']) if c.get('bound') else 'unknown')][c['group']].append(c)
    queues = {}
    for name, source_depth in sorted(strata.items()):
        buckets=[]
        for _, groups in sorted(source_depth.items()):
            turns=[]
            for group,rows in sorted(groups.items()):
                rows=sorted(rows,key=lambda c:c['key']);rng.shuffle(rows)
                turns.append((group,deque(rows)))
            rng.shuffle(turns);buckets.append(deque(turns))
        rng.shuffle(buckets);queues[name]=deque(buckets)
    chosen, keys, uses = [], sorted(queues), Counter()
    rng.shuffle(keys)
    while keys and len(chosen) < count:
        remaining = []
        for key in keys:
            buckets=queues[key];picked=None
            while buckets and picked is None:
                turns=buckets.popleft()
                while turns:
                    group,turn=turns.popleft()
                    if per_group is not None and uses[group]>=per_group:continue
                    picked=turn.popleft();uses[group]+=1
                    if turn:turns.append((group,turn))
                    break
                if turns:buckets.append(turns)
            if picked is not None:chosen.append(picked)
            if buckets:remaining.append(key)
            if len(chosen) == count:
                break
        keys = remaining
    return chosen


def bank_geometry(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    for name in ('starts.json', 'proofs.json'):
        if digest(directory/name) != manifest['sha256'][name]:
            raise ValueError(f'Exclusion bank checksum mismatch: {directory}/{name}')
    geometry = {geometry_key(p) for p in json.loads((directory/'starts.json').read_text())}
    for proof in json.loads((directory/'proofs.json').read_text()):
        if proof:
            geometry.update(geometry_key(n['position']) for n in proof['nodes'])
    return geometry


class SplitRegistry:
    def __init__(self, reserved=()):
        self.reserved = set(reserved)
        self.owners = {}

    def reserve(self, candidate):
        geometry, split = candidate['geometry'], candidate['split']
        if geometry in self.reserved or self.owners.get(geometry, split) != split:
            return False
        self.owners[geometry] = split
        return True

    def accept(self, candidate, certificate):
        geometries = {geometry_key(n['position']) for n in certificate['nodes']}
        split = candidate['split']
        if any(g in self.reserved or self.owners.get(g, split) != split for g in geometries):
            return False
        self.owners.update({g:split for g in geometries})
        return True

    def train_exclusions(self):
        return sorted(self.reserved | {g for g,s in self.owners.items() if s == 'holdout'})


class SolverQueue:
    """Exact persistent cache with lazily owned CPU oracle workers."""
    def __init__(self, output, solver, verifier, *, seed=20261028, workers=8, oracle_factory=Oracle):
        if not 1 <= workers <= 16:
            raise ValueError('Solver workers must be between 1 and 16')
        self.output, self.seed = Path(output).resolve(), seed
        self.output.mkdir(parents=True, exist_ok=True)
        self.output.joinpath('attempts').mkdir(exist_ok=True)
        expected = dict(seed=seed, solver_sha256=digest(solver), verifier_sha256=digest(verifier),
                        rules_version=RULES_VERSION, resolver_version=RESOLVER_VERSION)
        config = self.output/'configuration.json'
        if config.exists():
            if json.loads(config.read_text()) != expected:
                raise ValueError('Solver queue identity changed; use a fresh output')
            for name,key in [('oracle','solver_sha256'),('verifier','verifier_sha256')]:
                if digest(self.output/name) != expected[key]:
                    raise ValueError('Archived oracle/verifier changed')
        else:
            shutil.copy2(solver, self.output/'oracle')
            shutil.copy2(verifier, self.output/'verifier')
            atomic_write(config, expected)
        self.identity, self.factory = expected, oracle_factory
        self.pending_dir = None
        self.local, self.opened, self.lock = threading.local(), [], threading.Lock()
        self.workers, self.pool, self.closed = workers, None, False
        self.lifecycle = threading.RLock()

    def _initialize(self):
        opened = []
        try:
            self.local.solver = self.factory(self.output/'oracle')
            opened.append(self.local.solver)
            self.local.verifier = self.factory(self.output/'verifier')
            opened.append(self.local.verifier)
            self.local.capabilities = self.local.solver.request(op='identity')
        except BaseException:
            for oracle in opened:
                oracle.close()
            raise
        with self.lock:
            self.opened.extend(opened)

    def _attempt(self, job):
        candidate, limits = job
        if limits.get('widening', 0) and 'proof_number_widening' not in self.local.capabilities.get('algorithms', []):
            raise ValueError('Solver does not support the requested progressive widening')
        identity = dict(self.identity, key=candidate['key'], limits=dict(limits, seed=self.seed))
        name=f'{stable_hash(identity)}.json'
        committed=self.output/'attempts'/name
        path=committed if committed.exists() else (self.pending_dir or self.output/'attempts')/name
        cached = path.exists()
        if cached:
            record = json.loads(path.read_text())
            if record['identity'] != identity:
                raise ValueError('Cached attempt identity mismatch')
            result = record['result']
        else:
            try:
                result = self.local.solver.request(position=candidate['position'], limits=identity['limits'])
            except ValueError as error:
                expected = ('Two pieces occupy','Kings cannot be adjacent','side not to move cannot be in check')
                if candidate['source'] != 'generated' or not any(s in str(error) for s in expected):
                    raise
                result = dict(status='invalid_proposal',certificate=None,error=str(error),stats={})
        certificate = result.get('certificate')
        if (result['status'] == 'proven_win') != (certificate is not None):
            raise ValueError('Solver status/certificate mismatch')
        if certificate:
            if position_key(certificate['nodes'][certificate['root']]['position']) != candidate['key']:
                raise ValueError('Solver changed the actual root/history/clock')
            if certificate['seed'] != self.seed:
                raise ValueError('Solver certificate seed mismatch')
            self.local.verifier.request(op='verify', certificate=certificate)
        if not cached:
            atomic_write(path, dict(identity=identity, position=candidate['position'],
                                   provenance={k:v for k,v in candidate.items() if k != 'position'}, result=result,
                                   verified=certificate is not None, at_utc=datetime.now(timezone.utc).isoformat()))
        return dict(candidate=candidate, result=result, cached=cached, attempt=str(path))

    def solve(self, candidates, limits):
        if min(limits['max_plies'], limits['max_nodes'], limits['max_ms']) < 1:
            raise ValueError('Positive depth/node/time budgets required')
        # Complete states only. Several source rows may describe the same state.
        if any(c['key']!=position_key(c['position']) for c in candidates):
            raise ValueError('Candidate key does not identify its actual full rule state')
        unique = {c['key']:c for c in candidates}
        with self.lifecycle:
            if self.closed:
                raise RuntimeError('Solver queue is closed')
            if not unique:
                return []
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=self.workers, initializer=self._initialize)
            return list(self.pool.map(self._attempt, [(c,limits) for c in unique.values()]))

    def release_workers(self):
        """Release CPU search heaps between phases, retaining cache/round ownership.

        Search arenas are request-local; idle RSS is freed allocator storage,
        not reusable proof-search state. The next solve lazily opens fresh CPU
        workers. This never touches GPU/native search pools or transaction files.
        """
        with self.lifecycle:
            before = self.worker_stats()
            started = time.perf_counter()
            if self.pool is not None:
                self.pool.shutdown(wait=True)
                self.pool = None
            with self.lock:
                opened, self.opened = self.opened, []
            try:
                for oracle in opened:
                    oracle.close()
            finally:
                # Also close remaining children if one owner's cleanup fails.
                for oracle in opened:
                    process = getattr(oracle, 'process', None)
                    if process is not None and process.poll() is None:
                        process.kill()
                        process.wait()
            return dict(workers=len(before), rss_bytes=sum(p['rss_bytes'] for p in before),
                        seconds=time.perf_counter()-started)

    def close(self):
        with self.lifecycle:
            self.release_workers()
            self.closed = True

    def begin_round(self, iteration):
        if self.pending_dir is not None:raise ValueError('Previous solver-cache round was not committed')
        self.pending_dir=self.output/f'pending-{iteration:04}'
        self.pending_dir.mkdir(exist_ok=False)

    def commit_round(self, iteration):
        pending=self.output/f'pending-{iteration:04}'
        if not pending.exists():return
        if not (self.output.parent/f'model-{iteration:04}.pt').is_file():
            raise ValueError('Solver cache cannot commit before its learner checkpoint')
        # Keep per-round evidence. Global cache entries are immutable hardlinks
        # to results whose round has reached the authoritative checkpoint commit.
        for path in pending.glob('*.json'):
            target=self.output/'attempts'/path.name
            if not target.exists():os.link(path,target)
        pending.rename(self.output/f'committed-{iteration:04}')
        self.pending_dir=None

    def recover_training_cache(self, iteration, orphan_directory):
        for pending in sorted(self.output.glob('pending-*')):
            number=int(pending.name.rsplit('-',1)[1])
            if number<=iteration and (self.output.parent/f'model-{number:04}.pt').is_file():
                self.commit_round(number)
            else:
                orphan_directory=Path(orphan_directory);orphan_directory.mkdir(parents=True,exist_ok=True)
                pending.rename(orphan_directory/f'solver-cache-{number:04}-{time.time_ns()}')
        self.pending_dir=None

    def worker_stats(self):
        rows=[]
        for oracle in self.opened:
            process=getattr(oracle,'process',None)
            if process is None:continue
            try:
                rss=int(Path('/proc',str(process.pid),'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE') if process.poll() is None else 0
            except (OSError,IndexError):rss=0
            rows.append(dict(pid=process.pid,role=Path(oracle.binary).name,rss_bytes=rss,returncode=process.poll()))
        return rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def discovery_candidates(rows, book, *, include_ordinary, all_plies, max_ply, maximum, iteration):
    candidates = []
    for row in rows:
        curriculum = row.get('data_source') == 'endgame'
        if row.get('terminal') or not len(row['policy']):continue
        if not curriculum and (not include_ordinary or row.get('data_source') not in (None,'normal')):continue
        if curriculum and not all_plies and row['ply'] > max_ply:continue
        if position_key(row['position']) in book.entries:continue
        c = make_candidate(row['position'],source='selfplay',group=row['episode_id'],
            origin=dict(episode=row['episode_id'],ply=row['ply'],round=iteration,
                        original_source='curriculum' if curriculum else 'ordinary'),
            observed_value=row['value'],discovered_round=iteration)
        if c and c['geometry'] not in getattr(book,'heldout_geometries',set()):candidates.append(c)
    return balanced_take(candidates,maximum,seed=book.manifest['seed']+iteration,per_group=16)


def discover(rows, book, queue, *, limits, include_ordinary, all_plies, max_ply, maximum, iteration):
    candidates = discovery_candidates(rows,book,include_ordinary=include_ordinary,all_plies=all_plies,
                                      max_ply=max_ply,maximum=maximum,iteration=iteration)
    results = queue.solve(candidates,limits)
    certificates, metadata, quarantined = [], [], 0
    for r in results:
        c=r['result'].get('certificate')
        if c is None:continue
        if not book.accepts_proof(c):
            quarantined += 1;continue
        certificates.append(c)
        metadata.append({k:v for k,v in r['candidate'].items() if k != 'position'})
    book.add_verified(certificates,metadata)
    return certificates,metadata,dict(attempted=len(results),proved=len(certificates),
        statuses=dict(Counter(r['result']['status'] for r in results)),
        cached=sum(r['cached'] for r in results),quarantined=quarantined,
        sources=dict(Counter(c['origin']['original_source'] for c in candidates)),
        families=dict(Counter(c['family'] for c in candidates)))


def export_bank(output, accepted, *, queue, registry, seed, provenance):
    """Write a new full-proof bank, including split guards and source metadata."""
    from endgame_curriculum import EndgameBook
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('A bank export never overwrites an earlier bank')
    staging = output.with_name(output.name + '-staging')
    staging.mkdir(parents=True, exist_ok=False)
    summary = {}
    for split in ('train','holdout'):
        rows = [r for r in accepted if r['candidate']['split'] == split]
        if not rows:
            raise ValueError(f'No verified {split} starts')
        target = staging/split
        target.mkdir()
        starts = [r['candidate']['position'] for r in rows]
        proofs = [r['result']['certificate'] for r in rows]
        meta = [{k:v for k,v in r['candidate'].items() if k != 'position'} for r in rows]
        for m,c in zip(meta,proofs):
            m.update(bound=c['nodes'][c['root']]['plies_bound'], proof_sha256=stable_hash(c))
        atomic_write(target/'starts.json', starts)
        atomic_write(target/'proofs.json', proofs)
        atomic_write(target/'starts-meta.json', meta)
        # Training may discover later proofs; prevent those from crossing any
        # reserved old holdout or new holdout root/descendant geometry.
        atomic_write(target/'heldout-geometries.json', registry.train_exclusions())
        manifest = dict(format=FORMAT, rules_version=RULES_VERSION, tensor_schema=SCHEMA,
            resolver_version=RESOLVER_VERSION, seed=seed, split=split, count=len(rows),
            proof_coverage='full', proved_start_count=len(rows),
            sha256={name:digest(target/name) for name in
                    ('starts.json','proofs.json','starts-meta.json','heldout-geometries.json')},
            oracle_binary=str(queue.output/'oracle'), oracle_sha256=digest(queue.output/'oracle'),
            frozen_verifier_binary=str(queue.output/'verifier'), frozen_verifier_sha256=digest(queue.output/'verifier'),
            families=dict(Counter(m['family'] for m in meta)), sources=dict(Counter(m['source'] for m in meta)),
            bounds=dict(Counter(str(m['bound']) for m in meta)), provenance=provenance,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            interpretation='Every start has a frozen-verifier-checked forced win. Unknown attempts are retained outside this bank.')
        atomic_write(target/'manifest.json', manifest)
        # The training loader also checks the guard; a holdout book itself is
        # allowed to contain heldout geometries and is never used for training.
        EndgameBook(target,seed)
        summary[split] = {k:manifest[k] for k in ('count','families','sources','bounds')}
    atomic_write(staging/'report.json', dict(passed=True, summary=summary, training_started=False,
        all_root_and_proof_geometry_overlap=0, provenance=provenance))
    staging.rename(output)
    return summary
