"""Verified partial endgame book and source-balanced collection helpers.

No opponent data. Original game outcomes and search targets remain intact;
oracle guidance is stored separately and applied only by the learner.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

from gpu_rules import RULES_VERSION
from gpu_schema import SCHEMA, RESOLVER_VERSION

FORMAT = 'relative-endgame-curriculum-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def position_key(position):
    p = dict(position)
    p.setdefault('history_squares', [])
    p.setdefault('history', [])
    p.setdefault('ep', None)
    p.setdefault('castling', '')
    p.setdefault('halfmove', 0)
    p.setdefault('fullmove', 1)
    p['pieces'] = sorted(position['pieces'], key=lambda q:q['id'])
    return hashlib.sha256(json.dumps(p, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def geometry_key(position):
    """Pawnless translation/D4/color-invariant holdout key; never a proof key."""
    pieces = position['pieces']
    defender = next((c for c in ('white', 'black') if sum(p['color'] == c for p in pieces) == 1), None)
    if defender is None:
        raise ValueError('Holdout geometry needs a bare king')
    king = next(p for p in pieces if p['color'] == defender)
    ox, oy = int(king['at']['x']), int(king['at']['y'])
    variants = []
    for reflect in (False, True):
        for rotation in range(4):
            rows = []
            for p in pieces:
                x, y = int(p['at']['x'])-ox, int(p['at']['y'])-oy
                if reflect:x = -x
                for _ in range(rotation):x,y = -y,x
                rows.append((p['color'] == defender, p['kind'], x, y))
            variants.append((position['turn'] == defender, tuple(sorted(rows))))
    return repr(min(variants))


def solver_limits_from_config(config):
    if not config.get('endgame_solve_plies',0):return None
    return dict(max_plies=config.get('endgame_solve_depth',21),max_nodes=config.get('endgame_solve_nodes',300000),
                max_ms=config.get('endgame_solve_ms',1000),proof_number=True,
                **({'widening':config['endgame_solve_widening']} if config.get('endgame_solve_widening') else {}))


def profile_from_config(book, config):
    """One curriculum identity for the worker and declared staging migrations."""
    if book is None:return None
    limits=solver_limits_from_config(config)
    expanded=any(config.get(k) for k in ('endgame_solve_ordinary','endgame_solve_all_plies','endgame_solve_widening'))
    return dict(book.profile,fraction=config.get('endgame_fraction',.1),
        policy_weight=config.get('endgame_policy_weight',.25),hints=config.get('endgame_hints',True),
        **({'unproved_values':config['endgame_unproved_values']} if config.get('endgame_unproved_values','observed')!='observed' else {}),
        **({'certified_pool':True} if config.get('endgame_certified_pool') else {}),
        **({'value_fraction':config['endgame_value_fraction']} if config.get('endgame_value_fraction') is not None else {}),
        **({'value_family_balanced':True} if config.get('endgame_value_family_balanced') else {}),
        **({'solver':dict(limits,plies=config['endgame_solve_plies'],verifier_sha256=digest(config['endgame_verifier']))} if limits else {}),
        **({'discovery':dict(ordinary=config.get('endgame_solve_ordinary',False),all_plies=config.get('endgame_solve_all_plies',False),
                            maximum=config.get('endgame_solve_max_positions',192))} if expanded else {}),
        **({'start_rotation':dict(size=config['endgame_start_pool_size'],refresh_fraction=config.get('endgame_start_refresh_fraction',.5))}
           if config.get('endgame_start_pool_size') else {}))


class Oracle:
    def __init__(self, binary):
        self.binary = str(Path(binary).resolve())
        self.process = subprocess.Popen([self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def request(self, **request):
        self.process.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:raise RuntimeError(f'Endgame oracle exited: {self.process.poll()}')
        result = json.loads(line)
        if 'error' in result:raise ValueError(result['error'])
        return result

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill();self.process.wait()


class EndgameBook:
    def __init__(self, directory, seed, oracle_binary=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory/'manifest.json').read_text())
        m = self.manifest
        if (m['format'],m['rules_version'],m['tensor_schema'],m['resolver_version'],m['seed']) != (
                FORMAT,RULES_VERSION,SCHEMA,RESOLVER_VERSION,seed):
            raise ValueError('Endgame curriculum identity or resolver seed mismatch')
        for name in ('starts.json','proofs.json', *[n for n in ('starts-meta.json','heldout-geometries.json') if n in m['sha256']]):
            if digest(self.directory/name) != m['sha256'][name]:
                raise ValueError('Endgame curriculum checksum mismatch')
        binary = oracle_binary or m['oracle_binary']
        if digest(binary) != m['oracle_sha256']:
            raise ValueError('Endgame verifier binary identity mismatch')
        self.starts = json.loads((self.directory/'starts.json').read_text())
        self.start_meta = (json.loads((self.directory/'starts-meta.json').read_text())
                           if 'starts-meta.json' in m['sha256'] else [{} for _ in self.starts])
        if len(self.start_meta) != len(self.starts):raise ValueError('Curriculum start metadata count mismatch')
        self.heldout_geometries = (set(json.loads((self.directory/'heldout-geometries.json').read_text()))
                                  if m.get('split') == 'train' and 'heldout-geometries.json' in m['sha256'] else set())
        self.initial_keys = {position_key(p) for p in self.starts}
        certificates = json.loads((self.directory/'proofs.json').read_text())
        if not self.starts or len(self.starts) != len(certificates) or len(self.starts) != m['count']:
            raise ValueError('Endgame starts/proofs mismatch')
        partial = m.get('proof_coverage') == 'partial-v1'
        proved = sum(proof is not None for proof in certificates)
        if proved != len(certificates) and not partial:
            raise ValueError('Missing proof requires explicit partial curriculum coverage')
        if partial and m.get('proved_start_count') != proved:
            raise ValueError('Partial curriculum proof count mismatch')
        self.profile = dict(manifest_sha256=digest(self.directory/'manifest.json'),
                            seed=seed, oracle_sha256=m['oracle_sha256'])
        self.entries, self.indices = {}, {}
        oracle = Oracle(binary)
        try:
            for start, proof, metadata in zip(self.starts, certificates, self.start_meta):
                # Broad random starts are played with actual outcomes. Unknown
                # positions receive no oracle value/policy/moves-left labels.
                if proof is None:
                    checked = oracle.request(position=start, limits=dict(
                        max_plies=0, max_nodes=2, max_ms=100, seed=seed))
                    if checked['status'] != 'unknown':
                        raise ValueError('Unproved curriculum start must be legal and nonterminal')
                    continue
                if proof['seed'] != seed:raise ValueError('Endgame proof uses a different resolver seed')
                oracle.request(op='verify', certificate=proof)
                if position_key(start) != position_key(proof['nodes'][proof['root']]['position']):
                    raise ValueError('Curriculum start is not its proved root')
                if not self.accepts_proof(proof):raise ValueError('Curriculum proof overlaps a held-out geometry')
                self._add_proof(proof, metadata)
        finally:oracle.close()

    def accepts_proof(self, proof):
        excluded = getattr(self, 'heldout_geometries', set())
        return not excluded or not any(geometry_key(n['position']) in excluded for n in proof['nodes'])

    def _add_proof(self, proof, metadata=None):
        """Index every node of a verified certificate; a position certified by
        several proofs keeps the shortest bound."""
        if proof['seed'] != self.manifest['seed']:
            raise ValueError('Endgame proof uses a different resolver seed')
        proof_hash = hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()
        metadata = metadata or {}
        for index, node in enumerate(proof['nodes']):
            key = position_key(node['position'])
            entry = dict(value=1. if node['position']['turn'] == proof['attacker'] else -1.,
                plies_bound=node['plies_bound'], proof_sha256=proof_hash,
                move=node['edges'][0]['mv'] if node['edges'] and node['position']['turn'] == proof['attacker'] else None,
                position=node['position'], node=index,
                start_eligible=bool(node['edges']),
                source=metadata.get('source','retained'), group=metadata.get('group',proof_hash),
                origin=metadata.get('origin',{}), discovered_round=metadata.get('discovered_round',0))
            if key not in self.entries or entry['plies_bound'] < self.entries[key]['plies_bound']:
                self.entries[key] = entry

    def add_verified(self, certificates, metadata=None):
        """Certificates the caller has already checked with the frozen verifier."""
        metadata = metadata if metadata is not None else [{} for _ in certificates]
        if len(metadata) != len(certificates):raise ValueError('Proof provenance count mismatch')
        accepted = 0
        for proof, source in zip(certificates,metadata):
            if self.accepts_proof(proof):
                self._add_proof(proof,source)
                accepted += 1
        return accepted

    def select_starts(self, iteration, size, refresh_fraction=.5):
        """A rotating, family/source/difficulty-balanced pool of exact proved states.

        Original roots provide retention. Newly proved nonterminal nodes provide
        fresh games. Geometry is used only to avoid redundant starts, never to
        transfer a certificate between histories or coordinate representations.
        """
        from curriculum_pipeline import balanced_take, family
        if size < 1 or not 0 <= refresh_fraction <= 1:raise ValueError('Invalid rotating start budget')
        base, fresh = [], []
        def candidate(key,e,metadata):
            # The book owns immutable proved states; Game takes its own deep
            # copy when a slot starts. Do not duplicate all long histories each
            # time a round chooses a small rotating pool.
            name=family(e['position'])
            if name is None:return None
            return dict(position=e['position'],key=key,geometry=geometry_key(e['position']),family=name,
                source=metadata.get('source',e['source']),group=metadata.get('group',e['group']),
                origin=metadata.get('origin',e['origin']),bound=e['plies_bound'],
                discovered_round=e['discovered_round'])
        for i, (position, metadata) in enumerate(zip(self.starts,self.start_meta)):
            key=position_key(position);entry = self.entries.get(key)
            if not entry:continue
            c = candidate(key,entry,metadata)
            if c:base.append(c)
        for key,e in self.entries.items():
            if key in self.initial_keys or not e['start_eligible']:continue
            c = candidate(key,e,{})
            if c:fresh.append(c)
        def unique(rows):
            found={}
            # Different complete histories may share geometry; choose one
            # actual certified state per round, without manufacturing a reset.
            for c in balanced_take(rows,len(rows),seed=self.manifest['seed']+iteration):
                found.setdefault(c['geometry'],c)
            return list(found.values())
        base,fresh=unique(base),unique(fresh)
        want=min(len(fresh),round(size*refresh_fraction))
        recent=[c for c in fresh if c.get('discovered_round',0)>=max(1,iteration-5)]
        selected=balanced_take(recent,min(len(recent),(want+1)//2),seed=iteration+self.manifest['seed'])
        used={c['key'] for c in selected}
        selected+=balanced_take([c for c in fresh if c['key'] not in used],want-len(selected),seed=iteration*7+self.manifest['seed'])
        geometries={c['geometry'] for c in selected}
        rest=[c for c in base if c['geometry'] not in geometries]
        selected+=balanced_take(rest,max(0,size-len(selected)),seed=iteration*11+self.manifest['seed'])
        # Fill unused capacity with additional discoveries if the base is small.
        geometries={c['geometry'] for c in selected}
        selected+=balanced_take([c for c in fresh if c['geometry'] not in geometries],
                                max(0,size-len(selected)),seed=iteration*17+self.manifest['seed'])
        if not selected:raise ValueError('No certified nonterminal starts')
        import random
        random.Random(self.manifest['seed']+iteration*31).shuffle(selected)
        self.collection_starts=[c['position'] for c in selected]
        return dict(starts=len(selected),fresh=sum(c['key'] not in self.initial_keys for c in selected),
                    recent=sum(c.get('discovered_round',0)>=max(1,iteration-5) for c in selected),
                    families=dict(Counter(c['family'] for c in selected)),
                    sources=dict(Counter(c['source'] for c in selected)))

    def certified_rows(self):
        """One value-only row per certified position: the proved result for the
        side to move, grouped as one episode per proof. No search policy and no
        moves-left target (proof bounds are not exact distances)."""
        return [dict(format='relative-certified-v1', position=e['position'], policy=[], value=e['value'],
                     oracle=dict(value=e['value'], plies_bound=e['plies_bound'], proof_sha256=e['proof_sha256']),
                     data_source='endgame', certified_only=True, episode_id=f"certified:{e['proof_sha256']}",
                     ply=e['node'], game=None, terminal=False)
                for e in self.entries.values()]

    def apply(self, rows, policy_weight=.25):
        import relative_chess_native as native
        counts = Counter()
        for row in rows:
            if row.get('data_source') != 'endgame' or row['value'] is None or row.get('terminal'):
                continue
            key = position_key(row['position'])
            entry = self.entries.get(key)
            if entry is None:continue
            hint = {k:v for k,v in entry.items() if k not in ('move','start_eligible','source','group','origin','discovered_round')}
            if len(row['policy']) and entry['move'] is not None:
                cache_key = (key,row['action_digest'])
                if cache_key not in self.indices:
                    metadata, _ = native.encode(json.dumps([dict(position=row['position'])]), self.manifest['seed'])[0]
                    actions = json.loads(metadata)['actions']
                    if len(actions) != len(row['policy']) or native.action_digest([a['id'] for a in actions]) != row['action_digest']:
                        raise ValueError('Oracle action set differs from recorded search')
                    found = [i for i,a in enumerate(actions) if a['mv'] == entry['move']]
                    if len(found) != 1:raise ValueError('Proved move has no exact current representative')
                    self.indices[cache_key] = found[0]
                hint.update(policy_index=self.indices[cache_key], policy_weight=policy_weight)
                counts['policy_hints'] += 1
            row['oracle'] = hint
            counts['value_hints'] += 1
            counts['changed_value_targets'] += hint['value'] != row['value']
        return dict(counts)


def withhold_unproved_values(rows):
    """Curriculum rows without a certified label lose their value label; the
    observed outcome stays in the row as evidence. Most such games end in draws
    the model could not convert, which would otherwise teach that the material
    is drawn. Terminal rows keep their exact rule verdict."""
    withheld = 0
    for row in rows:
        if (row.get('data_source') == 'endgame' and row['value'] is not None
                and not row.get('oracle') and not row.get('terminal')):
            row['observed_value'], row['value'] = row['value'], None
            row['value_withheld'] = 'unproved_curriculum'
            withheld += 1
    return withheld


def solve_curriculum_positions(book, rows, *, max_ply, workers, limits, verifier, oracle_factory=None):
    """Try to prove the early, still uncertified positions of finished curriculum
    games (ply <= max_ply). Every certificate must keep its root and pass the
    frozen verifier before it is added to the book. Returns (certificates, stats)."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    oracle_factory = oracle_factory or Oracle
    candidates = {}
    for row in rows:
        if (row.get('data_source') != 'endgame' or row.get('terminal') or row['value'] is None
                or row['ply'] > max_ply):
            continue
        key = position_key(row['position'])
        if key not in book.entries:
            candidates.setdefault(key, row['position'])
    local, opened, lock = threading.local(), [], threading.Lock()

    def attempt(item):
        key, position = item
        if not hasattr(local, 'solver'):
            local.solver, local.verifier = oracle_factory(book.manifest['oracle_binary']), oracle_factory(verifier)
            with lock:
                opened.extend([local.solver, local.verifier])
        result = local.solver.request(position=position, limits=dict(limits, seed=book.manifest['seed']))
        certificate = result.get('certificate')
        if certificate is not None:
            if position_key(certificate['nodes'][certificate['root']]['position']) != key:
                raise ValueError('Solver certificate changed the root')
            local.verifier.request(op='verify', certificate=certificate)
        return result['status'], certificate

    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(attempt, sorted(candidates.items())))
    finally:
        for oracle in opened:
            oracle.close()
    certificates = [c for _, c in results if c is not None]
    book.add_verified(certificates)
    return certificates, dict(attempted=len(results), proved=len(certificates),
                              statuses=dict(Counter(s for s, _ in results)), seconds=time.perf_counter() - start)


def load_solver_proofs(book, out, iteration, verifier, oracle_factory=None):
    """Re-verify and add the solver proofs of committed rounds 1..iteration (a new
    worker process starts from the bank alone). Returns the number added."""
    oracle_factory = oracle_factory or Oracle
    paths = [Path(out) / f'solver-proofs-{r:04}.json' for r in range(1, iteration + 1)]
    records=[json.loads(p.read_text()) for p in paths if p.exists()]
    certificates = [c for r in records for c in r['certificates']]
    metadata=[m for r in records for m in r.get('metadata',[{} for _ in r['certificates']])]
    if certificates:
        checker = oracle_factory(verifier)
        try:
            for certificate in certificates:
                checker.request(op='verify', certificate=certificate)
        finally:
            checker.close()
        book.add_verified(certificates,metadata)
    return len(certificates)


def collect_mixed(collect, starts, book, *, fraction, endgame_slots, concurrent=False, **kwargs):
    """Ordinary and curriculum games with unique game IDs and separately carried games.

    Serial (the original): the ordinary quota with all slots, then the curriculum
    quota with `endgame_slots`, whose small batches leave the GPU mostly idle.
    Concurrent: the curriculum plays in `endgame_slots` extra slots alongside the
    ordinary ones in the same batches; it starts no new games once its quota is met,
    the ordinary quota ends the round, and unfinished games of both carry over."""
    carried = kwargs.pop('carried')
    target = kwargs.pop('target_positions')
    progress = kwargs.pop('progress',None)
    normal = [g for g in carried if g.data_source != 'endgame']
    endgame = [g for g in carried if g.data_source == 'endgame']
    if any(g.data_source not in (None,'endgame') for g in carried):
        raise ValueError('Unknown carried curriculum source')
    def callback(source):
        return (lambda data:progress(dict(data,curriculum_stage=source))) if progress else None
    if concurrent:
        found, in_flight, index, counters = collect(starts, carried=normal,
            target_positions=max(1,round(target*(1-fraction))), progress=callback('concurrent'),
                       extra=dict(source='endgame', starts=getattr(book,'collection_starts',book.starts), carried=endgame,
                       target=max(1,round(target*fraction)), slots=endgame_slots), **kwargs)
        return found, in_flight, index, dict(counters, collection='concurrent')
    a, ac, index, ca = collect(starts,carried=normal,target_positions=max(1,round(target*(1-fraction))),
        progress=callback('normal'),**kwargs)
    end_args = dict(kwargs,next_index=index,slots=min(endgame_slots,kwargs['slots']),data_source='endgame',archive_starts=None)
    b, bc, index, cb = collect(getattr(book,'collection_starts',book.starts),carried=endgame,target_positions=max(1,round(target*fraction)),
        progress=callback('endgame'),**end_args)
    counters = {}
    for key in ca:
        if key == 'diagnostics':
            counts=Counter(ca[key]);counts.update(cb[key]);counters[key]=dict(counts)
        elif key == 'maximum_depth':counters[key]=max(ca[key],cb[key])
        elif key in ('slots','lanes'):counters[key]=ca[key]
        else:counters[key]=ca[key]+cb[key]
    counters['source_collection'] = dict(normal=ca,endgame=cb)
    return sorted(a+b,key=lambda item:item[0].index),sorted(ac+bc,key=lambda g:g.index),index,counters
