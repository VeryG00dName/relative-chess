"""Continuous self-play with carry-over: slots always full, every game finishes.

A round keeps a fixed number of live game slots (optionally split over lanes
that run in threads, so one lane's native search overlaps another's GPU work).
A finished game's slot immediately takes the next game. The round ends once
`target_positions` policy positions from FINISHED games have been admitted;
games still in progress are returned and resume first in the next round under
the new weights (with fresh search trees). Their rows enter training only when
the game ends, labelled with its real result, so no compute is spent on
unlabelled cap truncations. A distant safety cap (`max_plies`, counted over
the whole game) remains; capped games keep policy rows but no value labels.

Every game owns an RNG stream derived from (seed, global game index) and takes
start `starts[index % len(starts)]`, so a game's moves depend only on its own
stream, the weights in force and its tree resets, not on slot, lane or batch.
"""
from array import array
from copy import deepcopy
from dataclasses import dataclass, field
from collections import Counter
import json
import queue
import random
import threading
import time

import numpy as np

from eval_native import NativePool
import relative_chess_native as native
from archived_starts import sparse_alternative_entry
from gpu_training_options import dirichlet_alpha


def game_rng(seed, index):
    return random.Random(f'selfplay-game:{seed}:{index}')


def temperature(ply, start, end, plies, final=0.):
    """Linear from `start` to `end` over the first `plies` plies, then `final`.

    final=0 plays the most-visited move from then on. A positive floor keeps
    sampling for the whole game: deterministic play let both sides shuffle one
    piece back and forth into threefold repetition (40-65% of games)."""
    if ply >= plies:
        return final
    return start + (end - start) * ply / max(1, plies)


def select_move(counts, rng, temp, visit_offset=0, values=None, value_cutoff=0., priors=None):
    """Sample a child by visits^(1/T) after subtracting `visit_offset` visits
    (moves that only received exploration visits drop out); argmax at T=0. With
    `value_cutoff` (Lc0), children whose search Q (`values`, the root side's view)
    is more than the cutoff below the most-visited child's are not sampled."""
    best = max(range(len(counts)), key=lambda i: (counts[i],
        values[i] if values is not None and values[i] is not None else float('-inf'),
        priors[i] if priors is not None else 0., -i))
    if temp <= 0:
        return best
    if value_cutoff and values is not None and values[best] is not None:
        floor = values[best] - value_cutoff
        counts = [c if i == best or (values[i] is not None and values[i] >= floor) else 0
                  for i, c in enumerate(counts)]
    weights = [max(0., c - visit_offset) ** (1 / temp) for c in counts]
    if not any(weights):
        return best
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


def terminal_value(root):
    status = root['status']
    if status['state'] == 'playing':
        return None
    winner = status['winner']
    return 0. if winner is None else 1. if winner == root['position']['turn'] else -1.


def decided(rows, plies, win, draw):
    """Whether the last `plies` searches of a game, so both sides', all gave one result: the best move's value above
    `win` for the same side, or its draw probability above `draw` (None: draws never count). The game is still played to its end; when a later
    search disagrees, this is False again."""
    if len(rows) < plies:
        return False
    results = set()
    for row in rows[-plies:]:
        children = row.get('children')
        if not children or not children['visits']:
            return False
        best = max(range(len(children['visits'])), key=lambda i: (children['visits'][i], children['value'][i]))
        value, turn = children['value'][best], row['position']['turn']
        if abs(value) > win:
            results.add((value > 0) == (turn == 'white'))
        elif draw is not None and children['draw'][best] > draw:
            results.add('draw')
        else:
            return False
    return len(results) == 1


@dataclass
class Game:
    index: int
    start: dict
    rng: random.Random
    started_round: int
    position: dict = None
    moves: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    fresh_visits: int = 0
    retained_visits: int = 0
    data_source: str = None
    restart: dict = None

    def __post_init__(self):
        if self.position is None:
            self.position = deepcopy(self.start)

    def state(self):
        """JSON-serialisable state; rows are persisted separately."""
        version, internal, gauss = self.rng.getstate()
        return dict(index=self.index, start=self.start, position=self.position, moves=self.moves,
                    started_round=self.started_round, rows=len(self.rows), fresh_visits=self.fresh_visits,
                    retained_visits=self.retained_visits, rng=[version, list(internal), gauss],
                    **({'data_source':self.data_source} if self.data_source else {}),
                    **({'restart':self.restart} if self.restart else {}))

    @classmethod
    def restore(cls, state, rows):
        rng = random.Random()
        version, internal, gauss = state['rng']
        rng.setstate((version, tuple(internal), gauss))
        if len(rows) != state['rows'] or any(r['game'] != state['index'] for r in rows):
            raise ValueError(f'Pending rows do not match game {state["index"]}')
        return cls(state['index'], state['start'], rng, state['started_round'], state['position'],
                   list(state['moves']), list(rows), state['fresh_visits'], state['retained_visits'],
                   state.get('data_source'), state.get('restart'))


class Pool(NativePool):
    """One native session of live slots with the actor (EMA) evaluator."""

    def playing(self):
        return self.call(self.session.active_mask)

    def search(self, active, targets, rngs, explore, noise, alpha_scale, temperature=1., leaves=None):
        """Search each active root to its own visit target, `leaves` descents per
        wave. PUCT: exploring roots (full searches) get the root policy temperature
        and Dirichlet noise. Gumbel: the network priors as they are, and Gumbel
        noise for every active root, from the game's own stream."""
        self.respond(self.call(self.session.prepare_active, active, self.max_batch, **self.layout))
        priors = []
        self.network_priors = self.call(self.session.root_priors)  # before temperature and noise
        if self.gumbel:
            gumbel = [np.random.default_rng(rng.getrandbits(64)).gumbel(size=len(p)).tolist()
                      if enabled and p else None for enabled, p, rng in zip(active, self.network_priors, rngs)]
            self.call(self.session.begin_active_targets, [int(t) for t in targets], self.network_priors, active,
                      leaves, gumbel)
            return self.finish_search()
        for enabled, wide, p, rng in zip(active, explore, self.network_priors, rngs):
            if enabled and wide and p:
                if temperature != 1.:
                    p = np.asarray(p, np.float64) ** (1. / temperature)
                    p = (p / p.sum()).tolist()
                if noise:
                    samples = [rng.gammavariate(dirichlet_alpha(len(p), alpha_scale), 1.) for _ in p]
                    total = sum(samples)
                    p = [(1 - noise) * v + noise * s / total for v, s in zip(p, samples)]
            priors.append(p)
        self.call(self.session.begin_active_targets, [int(t) for t in targets], priors, active, leaves)
        return self.finish_search()

    def finish_search(self):
        retained = self.call(self.session.root_visits)
        while True:
            event = self.call(self.session.advance, self.max_batch, **self.layout)
            self.respond(event)
            if event['done']:
                break
        return dict(json.loads(self.call(self.session.stats)), retained_visits=retained)

    def records(self, active):
        """Per-root position, status, visits, child counts and action digest (no tensors)."""
        return json.loads(self.call(self.session.root_records, active))

    def moves(self, indices):
        return json.loads(self.call(self.session.root_moves, indices))


def scaled_target(improved, prior, scale):
    """Gumbel's improved policy with sigma(q) scaled by `scale` (1: the target as
    searched). pi' is proportional to prior * exp(sigma(q)), so prior^(1 - scale) *
    pi'^scale is proportional to prior * exp(scale * sigma(q)) exactly: same tree,
    softer or sharper target, search unchanged."""
    improved = np.asarray(improved, np.float64)
    if scale == 1.:
        return improved / improved.sum()
    prior = np.asarray(prior, np.float64)
    log = (1. - scale) * np.log(np.maximum(prior, 1e-300)) + scale * np.log(np.maximum(improved, 1e-300))
    weights = np.exp(log - log.max())
    return weights / weights.sum()


class Stopped(Exception):
    pass


class Lane:
    def __init__(self, capacity, settings, shared, sources=None, worker_pool=None):
        self.capacity, self.settings, self.shared = capacity, settings, shared
        self.worker_pool = worker_pool
        # Each slot's game source (Shared pools); one source unless a second is collected alongside.
        self.sources = list(sources) if sources is not None else [shared.data_source] * capacity
        self.slots = []
        self.pool = None
        self.maximum_depth = self.new_simulations = 0
        self.native_seconds = 0.
        self.diagnostics = Counter()
        self.session_stats = {}
        self.sparse_alternatives = []

    def run(self, tick=None):
        sh, st = self.shared, self.settings
        taken = [(source, sh.take(source)) for source in self.sources]
        taken = [(source, g) for source, g in taken if g is not None]
        self.sources, self.slots = [source for source, _ in taken], [g for _, g in taken]
        if not self.slots:
            return
        try:
            self.pool = Pool([g.position for g in self.slots], st['rules'].seed, st['evaluator'],
                             st['rules'].verify_mate, st['inference_batch_size'], st['search_threads'],
                             private_pool=st['private_pools'], moves_left=st['moves_left'],
                             draw_score=st['draw_score'], twofold_draw=st['twofold_draw'], cpuct=st['cpuct'],
                             gumbel=st['gumbel'], worker_pool=self.worker_pool)
            while any(g is not None for g in self.slots):
                if sh.abort.is_set():
                    raise Stopped
                if sh.round_over.is_set():
                    break
                self.step()
                done = self.finished_slots()
                if done:
                    self.finish(done)
                    replacements = [None] * len(self.slots)
                    for i in done:
                        nxt = None if sh.round_over.is_set() else sh.take(self.sources[i])
                        self.slots[i] = nxt
                        if nxt is not None:
                            replacements[i] = nxt.position
                    if any(r is not None for r in replacements):
                        self.pool.call(self.pool.session.replace_roots,
                                       json.dumps(replacements, separators=(',', ':')))
                if tick:
                    tick()
        finally:
            if self.pool is not None:
                self.native_seconds = self.pool.native_seconds
                self.session_stats = json.loads(self.pool.session.stats())
                self.pool.close()

    def step(self):
        st = self.settings
        playing = self.pool.playing()
        active = [g is not None and p for g, p in zip(self.slots, playing)]
        rngs = [g.rng if g is not None else None for g in self.slots]
        # Playout cap randomisation (KataGo): a full search, recorded as a policy
        # target, or a fast one that only plays the move. Drawn from the game's own
        # stream, so a game's moves do not depend on slots or lanes.
        full = [bool(a) and (st['fast_visits'] is None or g.rng.random() < st['full_probability'])
                for a, g in zip(active, self.slots)]
        targets = [1 if not a else st['simulations'] if f else st['fast_visits'] for a, f in zip(active, full)]
        # Decided games (KataGo does much the same): smaller searches with fewer leaves per wave, so that they end together
        # with the others; still policy targets, and played to the end. Not with fast searches.
        small = st.get('decided')
        easy = [bool(a and small and decided(g.rows, small['plies'], small['win'], small['draw']))
                for a, g in zip(active, self.slots)]
        targets = [small['visits'] if e else t for e, t in zip(easy, targets)]
        # A lane's search lasts until its largest target: a full search takes several
        # leaves per wave (unscored virtual visits) so it finishes with the fast ones
        # and the batches stay full instead of trailing with the few full games.
        leaves = None
        if st['gumbel']:
            leaves = [max(1, round(st['gumbel_leaves'] * t / st['simulations'])) if e else st['gumbel_leaves'] if a else 1
                      for a, e, t in zip(active, easy, targets)]
        elif st['fast_visits'] is not None:
            k = max(1, min(64, round(st['simulations'] / st['fast_visits'])))
            leaves = [k if f else 1 for f in full]
        stats = self.pool.search(active, targets, rngs, full, st['noise'], st['noise_alpha_scale'],
                                 st['root_policy_temperature'], leaves)
        self.maximum_depth = max(self.maximum_depth, stats['maximum_depth'])
        self.new_simulations += stats['new_simulations']
        records = self.pool.records(active)
        chosen = [None] * len(self.slots)
        for i, root in enumerate(records):
            if not active[i]:
                continue
            g = self.slots[i]
            counts = root['counts']
            total = sum(counts)
            if total == 0 or root['n'] < targets[i]:
                raise ValueError(f"Missing visit-policy target: root visits {root['n']}, target {targets[i]}, "
                                 f"child visits {total}, retained {stats['retained_visits'][i]}, full {full[i]}")
            retained = stats['retained_visits'][i]
            fresh = root['n'] - retained
            if fresh < 0:
                raise ValueError('Negative fresh visits')
            g.retained_visits += retained
            g.fresh_visits += fresh
            ply = len(g.moves)
            gumbel = root['gumbel']
            if self.pool.gumbel and gumbel is None:
                raise ValueError('Gumbel search left no improved policy')
            # Tensors are not stored: training re-encodes `position`, and the
            # digest proves the re-derived actions match this policy target. The
            # target is the improved policy (Gumbel) or the visit distribution (PUCT).
            prior = np.asarray(self.pool.network_priors[i], np.float64)
            target = (scaled_target(gumbel['policy'], prior, st['gumbel_target_scale']) if gumbel
                      else np.asarray(counts, np.float64) / total)
            seen = target > 0
            # Search diagnostics (Lc0 records these): they separate weak priors, a weak
            # value head and sampling mistakes without re-running searches.
            search = dict(q=root['q'], net=root['estimate'], draw=root.get('draw'), moves_left=root['moves_left'],
                          policy_kl=float((target[seen] * np.log(target[seen] / np.maximum(prior[seen], 1e-12))).sum())
                          if len(prior) == len(target) else None,
                          entropy=float(-(target[seen] * np.log(target[seen])).sum()),
                          kind='gumbel' if gumbel else 'puct', considered=gumbel['considered'] if gumbel else None)
            # Policies wait in memory until their game ends: a float32 array is 4 B per
            # move, a list of Python floats ~32 B (dense targets over ~2,000 moves).
            if not full[i]:
                policy = []  # a fast search leaves a value-only row
            elif gumbel:
                policy = target.astype(np.float32)
                policy = array('f', (policy / policy.sum()).tobytes())
            else:
                policy = array('f', (np.asarray(counts, np.float32) / np.float32(total)).tobytes())
            restart_row = (dict(restart_source='archive_branch',
                                lineage_root_episode=g.restart.get('lineage_root_episode'),
                                restart_depth=g.restart.get('restart_depth', 1),
                                historical_ply=int(g.restart.get('source_ply', 0)) + 1 + ply)
                           if g.restart else {})
            g.rows.append(dict(format='relative-selfplay-v1', position=root['position'], search=search,
                               # float32, exactly as stored in replay files
                               policy=policy,
                               value=None, action_count=root['action_count'],
                               action_digest=root['action_digest'] if full[i] else None, root_visits=root['n'],
                               game=g.index, ply=ply, terminal=False, full_search=full[i], visits=targets[i],
                               retained_visits=retained, fresh_visits=fresh, generated_round=st['round'],
                               actor_updates=st['actor_updates'], **restart_row))
            self.diagnostics['full_searches' if full[i] else 'fast_searches'] += 1
            self.diagnostics['decided_searches'] += easy[i]
            if gumbel:
                # Gumbel (Danihelka et al., 2022 Algorithm 2): Gumbel(0, 1) root noise
                # plus Sequential Halving already samples from the improved policy among
                # surviving moves; never sample eliminated halving moves by raw visit count.
                chosen[i] = gumbel['action']
            else:
                chosen[i] = select_move(counts, g.rng, temperature(ply, st['temperature_start'], st['temperature_end'],
                                                                   st['temperature_plies'], st['temperature_final']),
                                        st['visit_offset'], root.get('utilities', root.get('values')), st['value_cutoff'], prior)
            if st.get('record_root_moves'):
                # What Lc0 keeps for its value target: every visited
                # root move's visits, searched value and draw probability (the root side's view) and the
                # move played. gpu_targets.search_wdl reads the best move's from these.
                draws = root.get('draws')
                if draws is None:
                    raise ValueError('The native extension lacks per-move draw probabilities (root_records "draws")')
                seen = [a for a, c in enumerate(counts) if c > 0]
                g.rows[-1].update(children=dict(index=seen, visits=[int(counts[a]) for a in seen],
                                                value=[float(root['values'][a]) for a in seen],
                                                draw=[float(draws[a]) for a in seen]),
                                  played=int(chosen[i]))
            if st.get('sparse_alternatives') and full[i] and g.data_source in (None, 'normal'):
                alt_entry = sparse_alternative_entry(
                    root, prior, chosen[i],
                    round_number=st['round'], game_index=g.index, ply=ply)
                if alt_entry is not None:
                    self.sparse_alternatives.append(alt_entry)
        moves = self.pool.moves(chosen)
        requests=[dict(position=g.position,mv=move) for g,move in zip(self.slots,moves) if move is not None]
        # Preserve the independent referee, one pipe round trip per lane wave.
        checked=iter(st['rules'].engine.request('play-batch',items=requests)['items'] if requests else [])
        played = []
        for g, move in zip(self.slots, moves):
            if move is None:
                played.append(None)
                continue
            before = g.position
            # Exact CLI play is an independent rules check for every real move.
            after = next(checked)
            g.position = after['position']
            g.moves.append(move)
            kind = next(p['kind'] for p in before['pieces'] if p['at'] == move['from'])
            self.diagnostics['moves'] += 1
            self.diagnostics[f'moves_{kind}'] += 1
            self.diagnostics['checks'] += after['status']['in_check']
            played.append(dict(before=before, mv=move, after=g.position))
        # Gumbel roots start fresh: the halving schedule counts this search's visits.
        self.pool.accept(played, reuse=not self.pool.gumbel)

    def finished_slots(self):
        playing = self.pool.playing()
        cap = self.settings['max_plies']
        done = []
        for i, g in enumerate(self.slots):
            if g is None:
                continue
            game_cap = max(1, cap - int(g.restart.get('source_ply', 0)) - 1) if g.restart else cap
            if len(g.moves) > game_cap:
                raise RuntimeError(f'Scheduler bug: game {g.index} passed the {game_cap}-ply cap')
            if not playing[i] or len(g.moves) >= game_cap:
                done.append(i)
        return done

    def finish(self, done):
        st = self.settings
        mask = [i in done for i in range(len(self.slots))]
        roots = self.pool.records(mask)
        for i in done:
            g, root = self.slots[i], roots[i]
            status = root['status']
            complete = status['state'] != 'playing'
            self.diagnostics['games'] += 1
            if status['state'] == 'draw':
                self.diagnostics[f"draw: {status['reason']}"] += 1
            if complete:
                for row in g.rows:
                    row['value'] = (0. if status['winner'] is None else
                                    1. if status['winner'] == row['position']['turn'] else -1.)
                    row['moves_left'] = len(g.moves) - row['ply']
                # Exact terminal state: a value-only row with the real outcome.
                term_restart = (dict(restart_source='archive_branch',
                                     lineage_root_episode=g.restart.get('lineage_root_episode'),
                                     restart_depth=g.restart.get('restart_depth', 1),
                                     historical_ply=int(g.restart.get('source_ply', 0)) + 1 + len(g.moves))
                                if g.restart else {})
                g.rows.append(dict(format='relative-selfplay-v1', position=root['position'], policy=[],
                                   value=terminal_value(root), action_count=0, action_digest=None, moves_left=0,
                                   root_visits=root['n'], game=g.index, ply=len(g.moves), terminal=True,
                                   visits=st['simulations'], retained_visits=0, fresh_visits=0,
                                   generated_round=st['round'], actor_updates=st['actor_updates'], **term_restart))
            record = dict(game=g.index, start=g.start, moves=g.moves, ending_position=root['position'],
                          status=status, capped=not complete, plies=len(g.moves),
                          started_round=g.started_round, finished_round=st['round'],
                          fresh_visits=g.fresh_visits, retained_visits=g.retained_visits,
                          **({'restart': g.restart} if g.restart else {}))
            self.shared.admit(g, record)


class Shared:
    """Game allocation and round accounting shared by the lanes.

    The primary source's quota ends the round. An `extra` source (a curriculum
    collected alongside in its own slots) starts no new games once its own quota
    is met; its unfinished games carry over like the primary's."""

    def __init__(self, starts, carried, next_index, seed, round_number, target, data_source=None, extra=None,
                 archive_starts=None):
        self.seed, self.round = seed, round_number
        self.archive_starts = archive_starts
        self.pools = {data_source: dict(starts=starts, carried=list(carried), target=target, admitted=0,
                                        started_new=0, resumed=0)}
        if extra:
            self.pools[extra['source']] = dict(starts=extra['starts'], carried=list(extra['carried']),
                                               target=extra['target'], admitted=0, started_new=0, resumed=0)
        self.next_index = next_index
        self.target = target
        self.lock = threading.Lock()
        self.finished = queue.Queue()
        self.round_over = threading.Event()
        self.abort = threading.Event()
        self.admitted_policy = 0
        self.data_source = data_source
        self.started_new = self.resumed = 0

    @property
    def carried(self):
        return [g for pool in self.pools.values() for g in pool['carried']]

    def take(self, source=None):
        with self.lock:
            pool = self.pools[source]
            if pool['carried']:
                self.resumed += 1
                pool['resumed'] += 1
                return pool['carried'].pop(0)
            if source != self.data_source and pool['admitted'] >= pool['target']:
                return None
            index = self.next_index
            self.next_index += 1
            self.started_new += 1
            pool['started_new'] += 1
            if source == self.data_source and self.archive_starts is not None:
                start_pos, restart_meta = self.archive_starts.allocate_ordinary_start(
                    index, pool['started_new'] - 1, pool['starts'])
            else:
                start_pos, restart_meta = deepcopy(pool['starts'][index % len(pool['starts'])]), None
            return Game(index, start_pos, game_rng(self.seed, index),
                        self.round, data_source=source, restart=restart_meta)

    def admit(self, game, record):
        with self.lock:
            count = sum(bool(r['policy']) for r in game.rows)
            self.admitted_policy += count
            self.pools[game.data_source]['admitted'] += count
            if self.pools[self.data_source]['admitted'] >= self.target:
                self.round_over.set()
        self.finished.put((game, record))


def collect(starts, rules, evaluator, *, carried, next_index, target_positions, simulations, round_number,
            seed, slots, lanes=1, max_plies=1000, noise=.25, noise_alpha_scale=0., temperature_start=1.,
            temperature_end=.3, temperature_plies=30, temperature_final=0., visit_offset=1, inference_batch_size=128,
            search_threads=1, private_pools=True, moves_left=None, actor_updates=0, progress=None,
            progress_seconds=30., stop=None, fast_visits=None, full_probability=1., root_policy_temperature=1.,
            draw_score=0., twofold_draw=False, value_cutoff=0., cpuct=1.5, search='puct', gumbel_considered=16,
            gumbel_c_visit=50., gumbel_c_scale=1., gumbel_leaves=8, gumbel_target_scale=1.,
            gumbel_base_considered=16, gumbel_piece_extra=0, data_source=None, extra=None,
            persistent_workers=False, archive_starts=None, sparse_alternatives=False, record_root_moves=False):
    """Play until `target_positions` policy positions from finished games are admitted.

    `extra` (dict source, starts, carried, target, slots) collects a second source in
    its own additional slots alongside, sharing the lanes' inference batches.

    `simulations` is the full-search budget; with `fast_visits` set, each move is
    a full search with probability `full_probability`, else a fast search.
    `search='gumbel'` replaces PUCT with Gumbel search:
    Gumbel noise instead of Dirichlet noise and root temperature, the improved
    policy as the target, a fresh tree for every move and `gumbel_leaves`
    descents per game per wave.

    Returns (finished games [(Game, record)], in-flight games, next game index, counters)."""
    if not starts or slots < 1 or lanes < 1 or target_positions < 1:
        raise ValueError('Require starts, slots, lanes and a positive position target')
    lanes = min(lanes, slots)
    shared = Shared(starts, carried, next_index, seed, round_number, target_positions, data_source, extra,
                    archive_starts=archive_starts)
    settings = dict(rules=rules, evaluator=evaluator, simulations=simulations, max_plies=max_plies, noise=noise,
                    noise_alpha_scale=noise_alpha_scale, temperature_start=temperature_start,
                    temperature_end=temperature_end, temperature_plies=temperature_plies,
                    temperature_final=temperature_final,
                    visit_offset=visit_offset, inference_batch_size=inference_batch_size,
                    search_threads=search_threads, private_pools=private_pools, moves_left=moves_left,
                    round=round_number, actor_updates=actor_updates, fast_visits=fast_visits,
                    full_probability=full_probability, root_policy_temperature=root_policy_temperature,
                    draw_score=draw_score, twofold_draw=twofold_draw, value_cutoff=value_cutoff, cpuct=cpuct,
                    gumbel=(dict(considered=gumbel_considered, c_visit=gumbel_c_visit, c_scale=gumbel_c_scale,
                                  **(dict(base_considered=gumbel_base_considered, piece_extra=gumbel_piece_extra)
                                     if gumbel_piece_extra else {}))
                            if search == 'gumbel' else None), gumbel_leaves=gumbel_leaves,
                    gumbel_target_scale=gumbel_target_scale, sparse_alternatives=sparse_alternatives,
                    record_root_moves=record_root_moves)
    if search not in ('puct', 'gumbel'):
        raise ValueError(f'Unknown search {search!r}')
    sizes = [slots // lanes + (1 if k < slots % lanes else 0) for k in range(lanes)]
    worker_pools = [None] * lanes
    if persistent_workers:
        # The actor owns only worker pools, never the completed game trees or
        # lane objects. New sessions retain fresh counters and search identity.
        if not hasattr(evaluator, '_native_worker_pools'):
            evaluator._native_worker_pools = {}
        identity = (search_threads, lanes, private_pools)
        cached = evaluator._native_worker_pools.get(data_source)
        if cached is None or cached[0] != identity:
            cached = (identity, [native.WorkerPool(search_threads, private_pool=private_pools) for _ in sizes])
            evaluator._native_worker_pools[data_source] = cached
        worker_pools = cached[1]
    if extra:
        more = [extra['slots'] // lanes + (1 if k < extra['slots'] % lanes else 0) for k in range(lanes)]
        workers = [Lane(size + add, settings, shared, [data_source] * size + [extra['source']] * add, worker_pool=pool)
                   for size, add, pool in zip(sizes, more, worker_pools)]
    else:
        workers = [Lane(size, settings, shared, worker_pool=pool) for size, pool in zip(sizes, worker_pools)]
    finished, errors = [], []
    started = time.monotonic()
    last = [started]

    def drain():
        while True:
            try:
                finished.append(shared.finished.get_nowait())
            except queue.Empty:
                return

    def report():
        if stop and stop():
            shared.abort.set()
            raise KeyboardInterrupt
        if progress and time.monotonic() - last[0] >= progress_seconds:
            last[0] = time.monotonic()
            live = [g for w in workers for g in w.slots if g is not None]
            progress(dict(admitted_policy_positions=shared.admitted_policy, target_positions=target_positions,
                          **({'source_admitted': {str(k): p['admitted'] for k, p in shared.pools.items()}}
                             if extra else {}),
                          finished_games=len(finished), live_games=len(live),
                          pending_rows=sum(len(g.rows) for g in live),
                          longest_live_plies=max((len(g.moves) for g in live), default=0),
                          new_simulations=sum(w.new_simulations for w in workers),
                          seconds=time.monotonic() - started))

    def tick():
        drain()
        report()

    def run(worker):
        try:
            worker.run()
        except Stopped:
            pass
        except BaseException as error:  # surfaced by the calling thread
            errors.append(error)
            shared.abort.set()

    try:
        if lanes == 1:
            workers[0].run(tick)
        else:
            threads = [threading.Thread(target=run, args=(w,), name=f'selfplay-lane-{k}', daemon=True)
                       for k, w in enumerate(workers)]
            for t in threads:
                t.start()
            try:
                while any(t.is_alive() for t in threads):
                    for t in threads:
                        t.join(timeout=.2)
                    drain()
                    if errors:
                        raise errors[0]
                    report()
            except BaseException:
                shared.abort.set()  # lanes stop after their current step
                raise
            finally:
                for t in threads:
                    t.join()
            if errors:
                raise errors[0]
        drain()
    except BaseException:
        shared.abort.set()
        raise
    in_flight = [g for w in workers for g in w.slots if g is not None] + shared.carried
    in_flight.sort(key=lambda g: g.index)
    finished.sort(key=lambda item: item[0].index)
    counters = dict(
        admitted_policy_positions=shared.admitted_policy,
        admitted_rows=sum(len(g.rows) for g, _ in finished),
        generated_policy_positions=sum(1 for w in workers for g in [*(x for x, _ in finished), *w.slots]
                                       if g is not None for r in g.rows
                                       if r['policy'] and r['generated_round'] == round_number) if False else None,
        finished_games=len(finished), completed_games=sum(not r['capped'] for _, r in finished),
        capped_games=sum(r['capped'] for _, r in finished), carried_out_games=len(in_flight),
        pending_rows=sum(len(g.rows) for g in in_flight), started_new_games=shared.started_new,
        resumed_games=shared.resumed, new_simulations=sum(w.new_simulations for w in workers),
        maximum_depth=max(w.maximum_depth for w in workers),
        native_session_seconds=sum(w.native_seconds for w in workers), slots=slots, lanes=lanes,
        collection_seconds=time.monotonic() - started,
        diagnostics={})
    for w in workers:  # update() keeps zero counts; adding Counters would drop them
        totals = Counter(counters['diagnostics'])
        totals.update(w.diagnostics)
        counters['diagnostics'] = dict(totals)
    counters['generated_policy_positions'] = sum(
        bool(r['policy']) and r['generated_round'] == round_number
        for g in [*(x for x, _ in finished), *in_flight] for r in g.rows)
    for w in workers:
        stats = w.session_stats
        if stats:
            rules.positions += stats['encodings']
            rules.mate_checks += stats['mate_checks']
            rules.mate_witnesses += stats['mate_witnesses']
            rules.mate_check_seconds += stats['mate_check_seconds']
    rules.seconds += counters['native_session_seconds']
    if extra:
        # Per-source accounting, as the serial curriculum collection reports it.
        def source_counts(source):
            done = [r for g, r in finished if g.data_source == source]
            pool = shared.pools[source]
            return dict(admitted_policy_positions=pool['admitted'], target_positions=pool['target'],
                        finished_games=len(done), completed_games=sum(not r['capped'] for r in done),
                        capped_games=sum(r['capped'] for r in done),
                        carried_out_games=sum(g.data_source == source for g in in_flight),
                        started_new_games=pool['started_new'], resumed_games=pool['resumed'])
        counters['source_collection'] = {source or 'normal': source_counts(source) for source in shared.pools}
    if sparse_alternatives:
        counters['sparse_alternatives'] = [entry for w in workers for entry in w.sparse_alternatives]
    return finished, in_flight, shared.next_index, counters
