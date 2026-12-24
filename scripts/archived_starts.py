#!/usr/bin/env python3
"""Archived own-selfplay branch starts: two-stage shortlist + current-actor re-search.

Selects committed ordinary self-play positions with plausible underexplored
alternatives, searches them again with the current actor, applies the chosen
alternative move once through the independent rules engine (preserving exact
clocks and repetition history), and collects fresh self-play trajectories from
the resulting child position.

No evaluation, browser, opponent, or held-out curriculum data is admitted.
Restarted games stay in the ordinary ('normal') training source with separate
provenance so actual start shares, policy/value row exposure, branch coverage,
and outcomes are measured explicitly.
"""
import argparse
from collections import Counter, defaultdict, deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import shutil
import time
import zlib

import numpy as np

from curriculum_pipeline import atomic_write, family
from endgame_curriculum import digest, geometry_key, position_key
from gpu_replay_store import load_rows
from gpu_rules import RULES_VERSION
from gpu_schema import RESOLVER_VERSION, SCHEMA

FORMAT = 'relative-archived-starts-v2'

PHASE_ORDER = ('opening', 'early_mid', 'late_mid', 'endgame_ply')
PHASE_WEIGHTS = {
    'opening': 0.30,
    'early_mid': 0.35,
    'late_mid': 0.25,
    'endgame_ply': 0.10,
}
MATERIAL_ORDER = ('25-32', '15-24', '07-14', '03-06')
LOW_MATERIAL_MAX_SHARE = 0.15


def scaled_target(improved, prior, scale):
    """Gumbel's improved policy with sigma(q) scaled by `scale`."""
    improved = np.asarray(improved, dtype=np.float64)
    total = float(improved.sum())
    if total <= 0:
        return np.zeros_like(improved)
    if scale == 1.0:
        return improved / total
    prior = np.asarray(prior, dtype=np.float64)
    log = (1.0 - scale) * np.log(np.maximum(prior, 1e-300)) + scale * np.log(np.maximum(improved, 1e-300))
    weights = np.exp(log - log.max())
    return weights / weights.sum()


def canonical_move(mv):
    """Canonical move dict with string coordinates and optional promotion."""
    out = {
        'from': {'x': str(mv['from']['x']), 'y': str(mv['from']['y'])},
        'to': {'x': str(mv['to']['x']), 'y': str(mv['to']['y'])},
    }
    if mv.get('promotion'):
        out['promotion'] = str(mv['promotion'])
    return out


def move_key(mv):
    """Stable hashable string key for a concrete move."""
    c = canonical_move(mv)
    promo = f":{c['promotion']}" if 'promotion' in c else ''
    return f"{c['from']['x']},{c['from']['y']}->{c['to']['x']},{c['to']['y']}{promo}"


def ply_bucket(ply):
    if ply <= 24:
        return 'opening'
    if ply <= 60:
        return 'early_mid'
    if ply <= 120:
        return 'late_mid'
    return 'endgame_ply'


def material_bucket(position):
    n = len(position['pieces'])
    if n >= 25:
        return '25-32'
    if n >= 15:
        return '15-24'
    if n >= 7:
        return '07-14'
    return '03-06'


def age_bucket(age_rounds):
    if age_rounds <= 2:
        return 'fresh'
    if age_rounds <= 6:
        return 'recent'
    return 'older'


def competitive_move_stats(policy):
    """Summarize move spread from a stored 1D policy without relying on entropy alone."""
    arr = np.asarray(policy, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return dict(p_max=0.0, competitive_moves=0, effective_branches=0.0)
    total = float(arr.sum())
    if total <= 0:
        return dict(p_max=0.0, competitive_moves=0, effective_branches=0.0)
    p = arr / total
    p_max = float(p.max())
    threshold = max(0.08, 0.25 * p_max)
    competitive = int((p >= threshold).sum())
    eff = float(1.0 / max(float((p * p).sum()), 1e-12))
    return dict(p_max=p_max, competitive_moves=competitive, effective_branches=eff)


def is_heldout_geometry(position, heldout_geometries):
    """Check pawnless <=6-piece bare-king positions against reserved holdout geometries."""
    if not heldout_geometries:
        return False
    if family(position) is None:
        return False
    return geometry_key(position) in heldout_geometries


def scheduled_archive_slot(ordinary_new_index, fraction, offset=0.0):
    """Deterministic low-discrepancy schedule achieving exact `fraction` over blocks."""
    if fraction <= 0.0:
        return False
    if fraction >= 1.0:
        return True
    lo = math.floor(ordinary_new_index * fraction + offset)
    hi = math.floor((ordinary_new_index + 1) * fraction + offset)
    return hi > lo


def _extract_round_static(
    r_num,
    replay_path,
    games_path,
    *,
    effective_min_ply,
    effective_max_ply,
    max_halfmove,
    max_restart_depth,
    heldout,
    cache_dir=None,
):
    """Extract or load cached static row candidates for a single committed round."""
    cache_file = None
    cache_identity = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        manifest_path = Path(str(replay_path) + '.json')
        replay_id = (
            json.loads(manifest_path.read_text()).get('sha256')
            if manifest_path.is_file()
            else f'{replay_path.stat().st_size}:{replay_path.stat().st_mtime_ns}'
        )
        games_stat = games_path.stat()
        heldout_hash = hashlib.sha256(
            json.dumps(sorted(heldout), separators=(',', ':')).encode()
        ).hexdigest()[:16]
        cache_identity = (
            FORMAT,
            int(r_num),
            replay_id,
            games_stat.st_size,
            int(effective_min_ply),
            int(effective_max_ply),
            int(max_halfmove),
            int(max_restart_depth),
            heldout_hash,
        )
        cache_file = cache_dir / f'round-{r_num:04}.pkl'
        if cache_file.is_file():
            try:
                with cache_file.open('rb') as stream:
                    saved = pickle.load(stream)
                if isinstance(saved, dict) and saved.get('identity') == cache_identity:
                    return saved['static_counts'], saved['static_rows'], True
            except Exception:
                pass

    games_payload = json.loads(games_path.read_text())
    games_by_id = {int(g['game']): g for g in games_payload.get('games', [])}
    rows = load_rows(replay_path)
    static_counts = Counter(rounds_scanned=1, rows_scanned=len(rows))
    static_rows = []
    use_gz = cache_file is not None

    for row in rows:
        if row.get('data_source') not in (None, 'normal'):
            static_counts['skipped_non_ordinary'] += 1
            continue
        if row.get('terminal') or not row.get('full_search', True) or not len(row['policy']):
            static_counts['skipped_non_full_policy'] += 1
            continue
        action_count = int(row.get('action_count', len(row['policy'])))
        if action_count < 2 or len(row['policy']) < 2:
            static_counts['skipped_single_action'] += 1
            continue

        game_id = int(row['game'])
        game_record = games_by_id.get(game_id)
        if game_record is None or game_record.get('data_source') not in (None, 'normal'):
            static_counts['skipped_missing_game_record'] += 1
            continue

        ply = int(row['ply'])
        moves = game_record.get('moves', [])
        if not (0 <= ply < len(moves)):
            static_counts['skipped_ply_out_of_range'] += 1
            continue

        parent_restart = game_record.get('restart')
        if parent_restart:
            lineage_root = str(parent_restart.get('lineage_root_episode') or row['episode_id'])
            parent_depth = int(parent_restart.get('restart_depth', 1))
            historical_ply = int(parent_restart.get('source_ply', 0)) + 1 + ply
        else:
            lineage_root = str(row.get('episode_id') or f'round-{r_num}#game-{game_id}')
            parent_depth = 0
            historical_ply = ply

        if parent_depth >= max_restart_depth:
            static_counts['skipped_max_depth'] += 1
            continue
        if not (effective_min_ply <= historical_ply <= effective_max_ply):
            static_counts['skipped_ply_window'] += 1
            continue

        pos = row['position']
        if int(pos.get('halfmove', 0)) > max_halfmove:
            static_counts['skipped_halfmove'] += 1
            continue
        if is_heldout_geometry(pos, heldout):
            static_counts['skipped_heldout_geometry'] += 1
            continue

        r_key = position_key(pos)
        piece_count = len(pos.get('pieces', ()))
        comp = competitive_move_stats(row['policy'])
        search_meta = row.get('search') or {}
        q = search_meta.get('q')
        net = search_meta.get('net')
        search_q = float(q) if q is not None else 0.0
        search_net = float(net) if net is not None else 0.0
        disagreement = abs(search_q - search_net) if (q is not None and net is not None) else 0.0
        policy_kl = float(search_meta['policy_kl']) if search_meta.get('policy_kl') is not None else 0.0
        entropy = float(search_meta['entropy']) if search_meta.get('entropy') is not None else 0.0
        prioritized_eligible = (
            comp['competitive_moves'] >= 2
            and abs(search_q) <= 0.30
        )
        balance_factor = max(0.05, 1.0 - min(1.0, (abs(search_q) / 0.30) ** 2))
        raw_score = (
            0.75 * min(disagreement, 0.50)
            + 0.40 * min(policy_kl, 1.50)
            + 0.35 * min(max(0, comp['competitive_moves'] - 1), 4)
            + 0.15 * min(max(0.0, comp['effective_branches'] - 1.0), 4.0)
        )
        base_priority_score = balance_factor * raw_score
        item = dict(
            key=r_key,
            archived_move=canonical_move(moves[ply]),
            archived_move_key=move_key(moves[ply]),
            episode_id=str(row.get('episode_id') or f'round-{r_num}#game-{game_id}'),
            lineage_root_episode=lineage_root,
            parent_restart_depth=parent_depth,
            restart_depth=parent_depth + 1,
            source_round=r_num,
            generated_round=int(row.get('generated_round', r_num)),
            source_game=game_id,
            source_ply=historical_ply,
            local_ply=ply,
            action_count=action_count,
            action_digest=row.get('action_digest'),
            resolver_seed=row.get('resolver_seed'),
            actor_updates=int(row.get('actor_updates', 0)),
            piece_count=piece_count,
            search_q=search_q,
            search_net=search_net,
            value_disagreement=disagreement,
            policy_kl=policy_kl,
            entropy=entropy,
            competitive_moves=comp['competitive_moves'],
            effective_branches=comp['effective_branches'],
            p_max=comp['p_max'],
            prioritized_eligible=prioritized_eligible,
            base_priority_score=base_priority_score,
            ply_bucket=ply_bucket(historical_ply),
            material_bucket=material_bucket(pos),
        )
        if use_gz:
            item['position_gz'] = zlib.compress(json.dumps(pos, separators=(',', ':')).encode(), 1)
        else:
            item['position'] = pos
        static_rows.append(item)

    del rows
    static_counts_dict = dict(static_counts)
    if cache_file is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_file.with_name(cache_file.name + '.tmp')
        with tmp_path.open('wb') as stream:
            pickle.dump(
                dict(
                    identity=cache_identity,
                    static_counts=static_counts_dict,
                    static_rows=static_rows,
                ),
                stream,
                protocol=5,
            )
        tmp_path.replace(cache_file)
    return static_counts_dict, static_rows, False


def extract_candidates_from_rounds(
    round_entries,
    *,
    current_round,
    max_plies=1000,
    min_ply=4,
    max_halfmove=80,
    window_rounds=12,
    heldout_geometries=(),
    root_ledger=None,
    lineage_counts=None,
    max_restart_depth=2,
    max_per_lineage=4,
    actor_updates=0,
    recheck_updates_horizon=96,
    max_abs_q=0.30,
    min_pieces=7,
    cache_dir=None,
):
    """Extract eligible ordinary full-search positions from committed rounds."""
    root_ledger = root_ledger or {}
    lineage_counts = lineage_counts or {}
    heldout = set(heldout_geometries or ())

    # Adapt ply bounds cleanly when max_plies is small (e.g. bounded CPU integration tests).
    effective_min_ply = min(min_ply, max(0, max_plies // 8))
    safety_margin = min(100, max(2, max_plies // 4))
    effective_max_ply = max(effective_min_ply, max_plies - safety_margin)

    eligible_entries = [e for e in round_entries if e['iteration'] < current_round]
    if window_rounds > 0:
        eligible_entries = eligible_entries[-window_rounds:]

    candidates_by_key = {}
    counts = Counter()
    all_static_rows = []

    for entry in eligible_entries:
        r_num = int(entry['iteration'])
        checkpoint = Path(entry['checkpoint'])
        replay_path = Path(entry['replay'])
        games_path = replay_path.parent / f'games-{r_num:04}.json'
        if not checkpoint.is_file():
            raise ValueError(f'Uncommitted round {r_num} cannot enter the archive source')
        if not replay_path.is_file() or not games_path.is_file():
            raise ValueError(f'Committed round {r_num} is missing replay or game records')

        static_counts, static_rows, from_cache = _extract_round_static(
            r_num,
            replay_path,
            games_path,
            effective_min_ply=effective_min_ply,
            effective_max_ply=effective_max_ply,
            max_halfmove=max_halfmove,
            max_restart_depth=max_restart_depth,
            heldout=heldout,
            cache_dir=cache_dir,
        )
        counts.update(static_counts)
        if from_cache:
            counts['cached_rounds'] += 1
        all_static_rows.extend(static_rows)

    # Enforce material floor (>=min_pieces, excluding <=6-piece endgames already covered by proved
    # curriculum) and search-value balance (|q| <= max_abs_q) whenever the pool contains normal games.
    enforce_min_pieces = any(int(r.get('piece_count', 32)) >= min_pieces for r in all_static_rows)
    enforce_max_abs_q = any(abs(float(r.get('search_q', 0.0))) <= max_abs_q for r in all_static_rows)

    for raw in all_static_rows:
        if enforce_min_pieces and int(raw.get('piece_count', 32)) < min_pieces:
            counts['skipped_low_material'] += 1
            continue
        if enforce_max_abs_q and abs(float(raw.get('search_q', 0.0))) > max_abs_q:
            counts['skipped_unbalanced_q'] += 1
            continue
        if lineage_counts.get(raw['lineage_root_episode'], 0) >= max_per_lineage:
            counts['skipped_lineage_cap'] += 1
            continue
        r_key = raw['key']
        r_state = root_ledger.get(r_key, {})
        if r_state.get('last_selected_round') == current_round - 1 and current_round > 1:
            counts['skipped_root_cooldown'] += 1
            continue
        if (r_state.get('viable_alternatives') == 0
                and r_state.get('last_searched_actor_updates') is not None
                and actor_updates - int(r_state['last_searched_actor_updates']) < recheck_updates_horizon):
            counts['skipped_recent_no_viable'] += 1
            continue

        root_attempts = int(r_state.get('total_attempts', 0))
        priority_score = raw['base_priority_score'] - 0.5 * math.log1p(root_attempts)
        age_rounds = max(1, current_round - raw['generated_round'])

        candidate = dict(
            raw,
            priority_score=priority_score,
            root_attempts=root_attempts,
            age_bucket=age_bucket(age_rounds),
        )
        counts['eligible_rows'] += 1
        prev = candidates_by_key.get(r_key)
        if prev is None or priority_score > prev['priority_score']:
            candidates_by_key[r_key] = candidate

    counts['unique_eligible_roots'] = len(candidates_by_key)
    return list(candidates_by_key.values()), dict(counts)


def _select_phase_stratified(
    pool,
    target_count,
    *,
    selection_mode,
    chosen,
    chosen_keys,
    game_uses,
    max_per_game,
    max_low_material,
    low_material_count,
    has_high_material,
    rng,
    shuffle_within_stratum=False,
):
    """Select up to `target_count` items from `pool` using phase-weighted stratification."""
    by_phase_sub = {p: defaultdict(list) for p in PHASE_ORDER}
    for c in pool:
        if c['key'] in chosen_keys:
            continue
        phase = c.get('ply_bucket', 'early_mid')
        if phase not in by_phase_sub:
            phase = 'early_mid'
        sub_key = (c.get('material_bucket', '25-32'), c.get('age_bucket', 'fresh'))
        by_phase_sub[phase][sub_key].append(c)

    phase_queues = {}
    for phase in PHASE_ORDER:
        sub_map = by_phase_sub[phase]
        if not sub_map:
            continue
        for s_key in sub_map:
            if shuffle_within_stratum:
                items = sorted(sub_map[s_key], key=lambda x: x['key'])
                rng.shuffle(items)
                sub_map[s_key] = deque(items)
            else:
                sub_map[s_key].sort(key=lambda x: (-x['priority_score'], x['key']))
                sub_map[s_key] = deque(sub_map[s_key])
        # Order sub-strata so >=15-piece buckets (25-32, 15-24) are visited before 07-14.
        sub_keys = sorted(
            sub_map.keys(),
            key=lambda k: (MATERIAL_ORDER.index(k[0]) if k[0] in MATERIAL_ORDER else 99, k[1]),
        )
        phase_queues[phase] = (sub_map, sub_keys)

    # Build weighted phase schedule (e.g. opening 30%, early_mid 35%, late_mid 25%, endgame_ply 10%).
    phase_schedule = []
    for phase in PHASE_ORDER:
        if phase in phase_queues:
            slots = max(1, round(PHASE_WEIGHTS.get(phase, 0.25) * 20))
            phase_schedule.extend([phase] * slots)
    rng.shuffle(phase_schedule)

    added = 0
    while phase_queues and added < target_count:
        progressed = False
        for phase in list(phase_schedule):
            if phase not in phase_queues:
                continue
            sub_map, sub_keys = phase_queues[phase]
            picked = None
            next_sub_keys = []
            for idx, s_key in enumerate(sub_keys):
                bucket = sub_map[s_key]
                while bucket and picked is None:
                    cand = bucket.popleft()
                    if cand['key'] in chosen_keys or game_uses[cand['episode_id']] >= max_per_game:
                        continue
                    is_low_mat = cand.get('material_bucket') in ('07-14', '03-06')
                    if is_low_mat and has_high_material and low_material_count >= max_low_material:
                        continue
                    picked = cand
                if picked is not None:
                    # Rotate remaining sub-keys so subsequent visits cycle across age and material buckets.
                    next_sub_keys = [
                        k for k in (sub_keys[idx + 1:] + sub_keys[:idx]) if sub_map[k]
                    ]
                    if bucket:
                        next_sub_keys.append(s_key)
                    break
                if bucket:
                    next_sub_keys.append(s_key)
            if next_sub_keys:
                phase_queues[phase] = (sub_map, next_sub_keys)
            else:
                phase_queues.pop(phase, None)
            if picked is not None:
                chosen.append(dict(picked, selection_mode=selection_mode))
                chosen_keys.add(picked['key'])
                game_uses[picked['episode_id']] += 1
                if picked.get('material_bucket') in ('07-14', '03-06'):
                    low_material_count += 1
                added += 1
                progressed = True
                if added >= target_count or not phase_queues:
                    break
        if not progressed:
            break
    return low_material_count


def shortlist_candidates(
    candidates,
    shortlist_size=128,
    *,
    coverage_fraction=0.20,
    max_per_game=2,
    ply_spacing=8,
    seed=20261028,
):
    """Select an 80% prioritized / 20% coverage shortlist stratified by phase, material, and age."""
    if shortlist_size < 1 or not candidates:
        return [], dict(total=0, prioritized=0, coverage=0, ply_buckets={}, material_buckets={}, age_buckets={})

    rng = random.Random(seed)
    spacing = max(1, int(ply_spacing))

    # Deduplicate nearby plies within the same source episode: keep highest priority per window for prioritized,
    # and retain a shuffled pool for coverage.
    by_episode_window = {}
    for c in sorted(candidates, key=lambda x: (-x['priority_score'], x['key'])):
        win_key = (c['episode_id'], c['source_ply'] // spacing)
        if win_key not in by_episode_window:
            by_episode_window[win_key] = c
    deduped = list(by_episode_window.values())

    prioritized_target = round(shortlist_size * (1.0 - coverage_fraction))
    prioritized_pool = [c for c in deduped if c['prioritized_eligible']]
    # If too few meet strict prioritized threshold (e.g. tiny test), allow all deduped by score.
    if len(prioritized_pool) < prioritized_target:
        seen_keys = {c['key'] for c in prioritized_pool}
        prioritized_pool += [c for c in deduped if c['key'] not in seen_keys]

    has_high_material = sum(c.get('material_bucket') in ('25-32', '15-24') for c in deduped) >= shortlist_size
    max_low_material = max(1, round(shortlist_size * LOW_MATERIAL_MAX_SHARE))
    low_material_count = 0

    chosen = []
    chosen_keys = set()
    game_uses = Counter()

    low_material_count = _select_phase_stratified(
        prioritized_pool,
        prioritized_target,
        selection_mode='prioritized',
        chosen=chosen,
        chosen_keys=chosen_keys,
        game_uses=game_uses,
        max_per_game=max_per_game,
        max_low_material=max_low_material,
        low_material_count=low_material_count,
        has_high_material=has_high_material,
        rng=rng,
        shuffle_within_stratum=False,
    )

    # Coverage selection (remaining 20%, phase-weighted across strata).
    remaining_target = shortlist_size - len(chosen)
    if remaining_target > 0:
        low_material_count = _select_phase_stratified(
            deduped,
            remaining_target,
            selection_mode='coverage',
            chosen=chosen,
            chosen_keys=chosen_keys,
            game_uses=game_uses,
            max_per_game=max_per_game,
            max_low_material=max_low_material,
            low_material_count=low_material_count,
            has_high_material=has_high_material,
            rng=rng,
            shuffle_within_stratum=True,
        )

    for c in chosen:
        if 'position_gz' in c:
            c['position'] = json.loads(zlib.decompress(c.pop('position_gz')))
        elif 'position' in c:
            c['position'] = deepcopy(c['position'])

    stats = dict(
        total=len(chosen),
        prioritized=sum(c['selection_mode'] == 'prioritized' for c in chosen),
        coverage=sum(c['selection_mode'] == 'coverage' for c in chosen),
        ply_buckets=dict(Counter(c['ply_bucket'] for c in chosen)),
        material_buckets=dict(Counter(c['material_bucket'] for c in chosen)),
        age_buckets=dict(Counter(c['age_bucket'] for c in chosen)),
        unique_source_games=len({c['episode_id'] for c in chosen}),
        unique_lineages=len({c['lineage_root_episode'] for c in chosen}),
    )
    return chosen, stats


def _order_starts_phase_stratified(starts, rng):
    """Order viable branch starts across phases (opening/early_mid weighted) and by score within each phase."""
    if not starts:
        return []
    by_phase = {p: deque() for p in PHASE_ORDER}
    for s in sorted(
        starts,
        key=lambda x: (x['branch_attempts'] == 0, x['branch_score'], x['branch_id']),
        reverse=True,
    ):
        phase = s['restart'].get('ply_bucket', 'early_mid')
        if phase not in by_phase:
            phase = 'early_mid'
        by_phase[phase].append(s)

    phase_schedule = []
    for phase in PHASE_ORDER:
        if by_phase[phase]:
            slots = max(1, round(PHASE_WEIGHTS.get(phase, 0.25) * 20))
            phase_schedule.extend([phase] * slots)
    rng.shuffle(phase_schedule)

    ordered = []
    while any(by_phase.values()):
        for phase in phase_schedule:
            if by_phase[phase]:
                ordered.append(by_phase[phase].popleft())
    return ordered


def search_and_select_branches(
    shortlist,
    *,
    rules,
    evaluator,
    simulations,
    inference_batch_size=128,
    search_threads=8,
    private_pools=True,
    moves_left=None,
    draw_score=-0.1,
    twofold_draw=True,
    cpuct=1.5,
    gumbel=None,
    gumbel_leaves=4,
    gumbel_target_scale=0.3,
    target_q_slope=10.0,
    worker_pool=None,
    min_visits=4,
    max_utility_gap=0.15,
    min_policy=0.05,
    min_prior=0.03,
    max_abs_q=0.30,
    min_archived_policy=0.05,
    heldout_geometries=(),
    branch_ledger=None,
    root_ledger=None,
    current_round=1,
    actor_updates=0,
    seed=20261028,
):
    """Stage 2: Re-search shortlisted positions with the current actor and select alternatives."""
    from eval_native import NativePool
    import relative_chess_native as native

    branch_ledger = branch_ledger or {}
    root_ledger = root_ledger or {}
    heldout = set(heldout_geometries or ())

    if not shortlist:
        return [], {}, dict(
            roots_searched=0,
            simulations=simulations,
            new_simulations=0,
            wall_seconds=0.0,
            viable_roots=0,
            no_viable_roots=0,
            terminal_alternatives=0,
            heldout_filtered_children=0,
        )

    started = time.perf_counter()
    max_chunk = min(len(shortlist), int(getattr(native, 'MAX_SEARCH_GAMES', 64)))
    effective_min_visits = min(int(min_visits), max(1, int(simulations) // 4))
    strict_filters = (max_utility_gap < 1.0)

    all_records = []
    all_roots_meta = []
    total_new_sims = 0
    total_native_seconds = 0.0

    for offset in range(0, len(shortlist), max_chunk):
        chunk = shortlist[offset:offset + max_chunk]
        positions = [c['position'] for c in chunk]
        active = [True] * len(positions)
        pool = NativePool(
            positions,
            rules.seed,
            evaluator,
            mate_preflight=rules.verify_mate,
            max_batch=min(inference_batch_size, len(positions)),
            search_threads=search_threads,
            private_pool=private_pools,
            moves_left=moves_left,
            draw_score=draw_score,
            twofold_draw=twofold_draw,
            cpuct=cpuct,
            gumbel=gumbel,
            worker_pool=worker_pool,
        )
        try:
            leaves = gumbel_leaves if gumbel else 1
            pool.search(active, simulations, leaves=leaves, visit_budget='total')
            records = json.loads(pool.call(pool.session.root_records, active))
            roots_meta = json.loads(pool.call(pool.session.roots, False, active))
            stats = json.loads(pool.call(pool.session.stats))
            total_new_sims += int(stats.get('new_simulations', 0))
            total_native_seconds += pool.native_seconds
            rules.positions += int(stats.get('encodings', 0))
            rules.mate_checks += int(stats.get('mate_checks', 0))
            rules.mate_witnesses += int(stats.get('mate_witnesses', 0))
            rules.mate_check_seconds += float(stats.get('mate_check_seconds', 0.0))
            all_records.extend(records)
            all_roots_meta.extend(roots_meta)
        finally:
            pool.close()
    rules.seconds += total_native_seconds

    # Evaluate alternatives per shortlisted root.
    selected_starts = []
    root_updates = {}
    counters = Counter()

    for cand, rec, meta in zip(shortlist, all_records, all_roots_meta):
        r_key = cand['key']
        actions = meta['actions']
        priors = meta['priors']
        counts = rec['counts']
        utilities = rec['utilities']
        values = rec['values']
        gumbel_info = rec.get('gumbel')

        if (cand.get('resolver_seed') in (None, rules.seed)
                and cand.get('action_digest') is not None
                and rec['action_digest'] != cand['action_digest']):
            raise ValueError(
                f"Stage-2 re-encoded action digest mismatch for {cand['episode_id']} ply {cand['local_ply']}"
            )

        action_move_keys = [move_key(a['mv']) for a in actions]
        if cand['archived_move_key'] not in set(action_move_keys):
            raise ValueError(
                f"Archived move {cand['archived_move_key']} is not legal at {cand['episode_id']} ply {cand['local_ply']}"
            )
        archived_idx = action_move_keys.index(cand['archived_move_key'])

        visited = [i for i, n in enumerate(counts) if n > 0 and utilities[i] is not None]
        if not visited:
            counters['no_viable_roots'] += 1
            root_updates[r_key] = dict(viable_alternatives=0, last_searched_actor_updates=actor_updates)
            continue

        best_utility = max(float(utilities[i]) for i in visited)
        root_q = float(rec['q']) if rec.get('q') is not None else best_utility
        if strict_filters and abs(root_q) > max_abs_q:
            counters['unbalanced_roots'] += 1
            counters['no_viable_roots'] += 1
            root_updates[r_key] = dict(viable_alternatives=0, last_searched_actor_updates=actor_updates)
            continue

        total_visits = max(1, sum(counts))
        if gumbel_info and gumbel_info.get('policy'):
            max_n = max((int(counts[i]) for i in visited), default=0)
            c_visit = float((gumbel or {}).get('c_visit', 50.0))
            c_scale = float((gumbel or {}).get('c_scale', 1.0))
            raw_sigma = max(1e-6, (c_visit + max_n) * c_scale * 0.5)
            effective_scale = min(float(gumbel_target_scale), float(target_q_slope) / raw_sigma)
            improved = scaled_target(gumbel_info['policy'], priors, effective_scale).tolist()
        else:
            improved = [counts[i] / total_visits for i in range(len(counts))]

        archived_pi = float(improved[archived_idx])
        competitive_root_moves = sum(float(x) >= min_policy for x in improved)
        if strict_filters and competitive_root_moves < 2:
            counters['single_option_roots'] += 1
            counters['no_viable_roots'] += 1
            root_updates[r_key] = dict(viable_alternatives=0, last_searched_actor_updates=actor_updates)
            continue

        effective_min_prior = (
            min(float(min_prior), float(min_policy))
            if strict_filters
            else 0.0
        )

        r_attempts = int(root_ledger.get(r_key, {}).get('total_attempts', 0))
        viable_actions = []
        for i in visited:
            m_key = action_move_keys[i]
            if m_key == cand['archived_move_key']:
                continue
            if counts[i] < effective_min_visits:
                continue
            u_i = float(utilities[i])
            if u_i < best_utility - max_utility_gap:
                continue
            q_i = float(values[i]) if values[i] is not None else u_i
            if strict_filters and abs(q_i) > max_abs_q:
                continue
            p_i = float(priors[i])
            if p_i < effective_min_prior:
                continue
            pi_i = float(improved[i])
            if pi_i < min_policy:
                continue
            b_entry = branch_ledger.get(f'{r_key}|{m_key}', {})
            if b_entry.get('last_selected_round') == current_round - 1 and current_round > 1:
                continue
            b_attempts = int(b_entry.get('attempts', 0))
            best_other_pi = max((float(improved[j]) for j in range(len(improved)) if j != i), default=0.0)
            contest_pi = math.sqrt(max(0.0, pi_i) * max(1e-6, best_other_pi))
            balance_w = max(0.2, 1.0 - min(1.0, (abs(q_i) / max(max_abs_q, 0.30)) ** 2))
            gap = max(0.0, best_utility - u_i)
            b_score = (contest_pi * math.exp(-gap / 0.08) * balance_w) / (
                (1.0 + b_attempts) ** 1.5 * (1.0 + r_attempts) ** 0.5
            )
            viable_actions.append(dict(
                action_index=i,
                mv=canonical_move(actions[i]['mv']),
                move_key=m_key,
                visits=int(counts[i]),
                utility=u_i,
                q=float(values[i]) if values[i] is not None else None,
                improved_policy=pi_i,
                prior=p_i,
                branch_attempts=b_attempts,
                branch_score=b_score,
            ))

        if not viable_actions:
            counters['no_viable_roots'] += 1
            root_updates[r_key] = dict(viable_alternatives=0, last_searched_actor_updates=actor_updates)
            continue

        # Sort unexplored branches first, then by branch_score, improved_policy, utility.
        viable_actions.sort(
            key=lambda x: (
                x['branch_attempts'] == 0,
                x['branch_score'],
                x['improved_policy'],
                x['utility'],
                -x['action_index'],
            ),
            reverse=True,
        )

        # Verify candidate alternatives through the independent referee in order until a non-terminal child is found.
        play_items = [dict(position=cand['position'], mv=alt['mv']) for alt in viable_actions[:4]]
        checked_items = rules.engine.request('play-batch', items=play_items)['items']

        chosen_spec = None
        nonterminal_viable = 0
        for alt, after in zip(viable_actions[:4], checked_items):
            status = after['status']
            if status['state'] != 'playing':
                counters['terminal_alternatives'] += 1
                counters[f"terminal_{status['state']}"] += 1
                continue
            child_pos = after['position']
            if is_heldout_geometry(child_pos, heldout):
                counters['heldout_filtered_children'] += 1
                continue
            nonterminal_viable += 1
            if chosen_spec is None:
                restart_meta = dict(
                    origin_kind='archive_branch',
                    selection_mode=cand['selection_mode'],
                    root_key=r_key,
                    move_key=alt['move_key'],
                    branch_id=f"{r_key}|{alt['move_key']}",
                    root_position=deepcopy(cand['position']),
                    prefix_move=alt['mv'],
                    archived_move=cand['archived_move'],
                    source_episode=cand['episode_id'],
                    source_round=cand['source_round'],
                    source_game=cand['source_game'],
                    source_ply=cand['source_ply'],
                    source_local_ply=cand['local_ply'],
                    lineage_root_episode=cand['lineage_root_episode'],
                    restart_depth=cand['restart_depth'],
                    ply_bucket=cand['ply_bucket'],
                    material_bucket=cand['material_bucket'],
                    age_bucket=cand['age_bucket'],
                    selection_search=dict(
                        actor_updates=actor_updates,
                        root_visits=int(rec['n']),
                        alt_visits=alt['visits'],
                        alt_utility=alt['utility'],
                        alt_q=alt['q'],
                        best_utility=best_utility,
                        utility_gap=best_utility - alt['utility'],
                        alt_improved_policy=alt['improved_policy'],
                        archived_improved_policy=archived_pi,
                        alt_prior=alt['prior'],
                        branch_attempts_before=alt['branch_attempts'],
                        branch_score=alt['branch_score'],
                    ),
                )
                chosen_spec = dict(
                    root_key=r_key,
                    move_key=alt['move_key'],
                    branch_id=f"{r_key}|{alt['move_key']}",
                    selection_mode=cand['selection_mode'],
                    branch_score=alt['branch_score'],
                    branch_attempts=alt['branch_attempts'],
                    child_position=deepcopy(child_pos),
                    restart=restart_meta,
                )

        root_updates[r_key] = dict(
            viable_alternatives=nonterminal_viable,
            last_searched_actor_updates=actor_updates,
        )
        if chosen_spec is not None:
            counters['viable_roots'] += 1
            selected_starts.append(chosen_spec)
        else:
            counters['no_viable_roots'] += 1

    order_rng = random.Random(seed)
    # Order prioritized (80%) and coverage (20%) viable starts with phase-weighted stratification.
    prio_starts = _order_starts_phase_stratified(
        [s for s in selected_starts if s['selection_mode'] == 'prioritized'],
        order_rng,
    )
    cov_starts = _order_starts_phase_stratified(
        [s for s in selected_starts if s['selection_mode'] == 'coverage'],
        order_rng,
    )
    ordered_starts = []
    i_p = i_c = 0
    step_idx = 0
    while i_p < len(prio_starts) or i_c < len(cov_starts):
        want_cov = (step_idx % 5 == 4)
        if want_cov and i_c < len(cov_starts):
            ordered_starts.append(cov_starts[i_c])
            i_c += 1
        elif i_p < len(prio_starts):
            ordered_starts.append(prio_starts[i_p])
            i_p += 1
        elif i_c < len(cov_starts):
            ordered_starts.append(cov_starts[i_c])
            i_c += 1
        step_idx += 1

    wall_seconds = time.perf_counter() - started
    search_stats = dict(
        roots_searched=len(shortlist),
        simulations=simulations,
        new_simulations=total_new_sims,
        native_seconds=total_native_seconds,
        wall_seconds=wall_seconds,
        viable_roots=int(counters['viable_roots']),
        no_viable_roots=int(counters['no_viable_roots']),
        unbalanced_roots=int(counters['unbalanced_roots']),
        single_option_roots=int(counters['single_option_roots']),
        terminal_alternatives=int(counters['terminal_alternatives']),
        heldout_filtered_children=int(counters['heldout_filtered_children']),
        prioritized_viable=len(prio_starts),
        coverage_viable=len(cov_starts),
    )
    return ordered_starts, root_updates, search_stats


def sparse_alternative_entry(
    root_record,
    network_prior,
    chosen_index,
    *,
    round_number,
    game_index,
    ply,
    top_k=4,
    gumbel_target_scale=0.3,
    target_q_slope=10.0,
):
    """Build a compact sparse-log entry when a search root had >=2 visited competitive actions."""
    counts = root_record['counts']
    utilities = root_record['utilities']
    gumbel = root_record.get('gumbel')
    visited = [i for i, c in enumerate(counts) if c > 0 and utilities[i] is not None]
    if len(visited) < 2:
        return None
    total = max(1, sum(counts))
    if gumbel and gumbel.get('policy') and len(network_prior) == len(gumbel['policy']):
        max_n = max((int(counts[i]) for i in visited), default=0)
        raw_sigma = max(1e-6, (50.0 + max_n) * 0.5)
        effective_scale = min(float(gumbel_target_scale), float(target_q_slope) / raw_sigma)
        improved = scaled_target(gumbel['policy'], network_prior, effective_scale).tolist()
    elif gumbel and gumbel.get('policy'):
        improved = gumbel['policy']
    else:
        improved = [counts[i] / total for i in range(len(counts))]
    ranked = sorted(
        visited,
        key=lambda i: (float(improved[i]), int(counts[i]), float(utilities[i]), -i),
        reverse=True,
    )
    if float(improved[ranked[1]]) < 0.05:
        return None
    best_u = max(float(utilities[i]) for i in visited)
    return dict(
        round=round_number,
        game=game_index,
        ply=ply,
        key=position_key(root_record['position']),
        action_digest=root_record['action_digest'],
        chosen_action=chosen_index,
        best_utility=best_u,
        candidates=[
            dict(
                action=i,
                visits=int(counts[i]),
                utility=float(utilities[i]),
                improved_policy=float(improved[i]),
                prior=float(network_prior[i]) if i < len(network_prior) else None,
            )
            for i in ranked[:top_k]
        ],
    )


class ArchiveStartManager:
    """Manages persistent branch/root/lineage state and per-round start allocation."""

    def __init__(
        self,
        output_dir,
        *,
        fraction=0.20,
        coverage_fraction=0.20,
        shortlist_size=128,
        search_simulations=0,
        max_utility_gap=0.15,
        min_policy=0.05,
        min_visits=4,
        max_per_lineage=4,
        max_depth=2,
        window_rounds=12,
        min_ply=4,
        seed=20261028,
        sparse_log=False,
    ):
        self.output_dir = Path(output_dir).resolve() / 'archive-starts'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fraction = float(fraction)
        self.coverage_fraction = float(coverage_fraction)
        self.shortlist_size = int(shortlist_size)
        self.search_simulations = int(search_simulations)
        self.max_utility_gap = float(max_utility_gap)
        self.min_policy = float(min_policy)
        self.min_visits = int(min_visits)
        self.max_per_lineage = int(max_per_lineage)
        self.max_depth = int(max_depth)
        self.window_rounds = int(window_rounds)
        self.min_ply = int(min_ply)
        self.seed = int(seed)
        self.sparse_log = bool(sparse_log)

        self.state_path = self.output_dir / 'state.json'
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            self.branches = state.get('branches', {})
            self.roots = state.get('roots', {})
            self.lineages = Counter(state.get('lineages', {}))
            self.committed_round = int(state.get('committed_round', 0))
        else:
            self.branches = {}
            self.roots = {}
            self.lineages = Counter()
            self.committed_round = 0

        self.current_round = None
        self.round_offset = 0.0
        self.queue = deque()
        self.allocated_this_round = []
        self.fallback_to_default = 0
        self.scheduled_archive_requests = 0
        self.default_requests = 0
        self.stage1_counts = {}
        self.shortlist_stats = {}
        self.search_stats = {}
        self.pending_root_updates = {}

    def recover_training_state(self, committed_iteration, orphan_directory):
        """Quarantine any uncommitted per-round archive state and reload committed state."""
        for pending in sorted(self.output_dir.glob('pending-*.json')):
            number = int(pending.stem.rsplit('-', 1)[1])
            if number <= committed_iteration and (self.output_dir.parent / f'model-{number:04}.pt').is_file():
                self._apply_pending_file(pending, number)
            else:
                orphan_directory = Path(orphan_directory)
                orphan_directory.mkdir(parents=True, exist_ok=True)
                pending.rename(orphan_directory / f'archive-starts-{number:04}-{time.time_ns()}.json')
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            self.branches = state.get('branches', {})
            self.roots = state.get('roots', {})
            self.lineages = Counter(state.get('lineages', {}))
            self.committed_round = int(state.get('committed_round', 0))

    def prepare_round(
        self,
        iteration,
        report_rounds,
        *,
        carried_games,
        rules,
        evaluator,
        simulations,
        max_plies,
        inference_batch_size,
        search_threads,
        private_pools,
        moves_left,
        draw_score,
        twofold_draw,
        cpuct,
        gumbel,
        gumbel_leaves,
        gumbel_target_scale=0.3,
        worker_pool=None,
        heldout_geometries=(),
        actor_updates=0,
    ):
        """Run Stage 1 shortlisting + Stage 2 current-actor search for `iteration`."""
        self.current_round = int(iteration)
        round_rng = random.Random(f'archive-starts:{self.seed}:{iteration}')
        self.round_offset = round_rng.random()
        self.queue = deque()
        self.allocated_this_round = []
        self.fallback_to_default = 0
        self.scheduled_archive_requests = 0
        self.default_requests = 0

        # Account for carried in-flight archived-restart games in lineage counts.
        effective_lineages = Counter(self.lineages)
        for g in carried_games:
            if getattr(g, 'restart', None):
                effective_lineages[g.restart['lineage_root_episode']] += 1

        candidates, self.stage1_counts = extract_candidates_from_rounds(
            report_rounds,
            current_round=iteration,
            max_plies=max_plies,
            min_ply=self.min_ply,
            window_rounds=self.window_rounds,
            heldout_geometries=heldout_geometries,
            root_ledger=self.roots,
            lineage_counts=effective_lineages,
            max_restart_depth=self.max_depth,
            max_per_lineage=self.max_per_lineage,
            actor_updates=actor_updates,
            cache_dir=self.output_dir / 'round-cache',
        )
        shortlist, self.shortlist_stats = shortlist_candidates(
            candidates,
            self.shortlist_size,
            coverage_fraction=self.coverage_fraction,
            seed=self.seed + iteration * 1009,
        )
        search_sims = self.search_simulations or simulations
        selected, self.pending_root_updates, self.search_stats = search_and_select_branches(
            shortlist,
            rules=rules,
            evaluator=evaluator,
            simulations=search_sims,
            inference_batch_size=inference_batch_size,
            search_threads=search_threads,
            private_pools=private_pools,
            moves_left=moves_left,
            draw_score=draw_score,
            twofold_draw=twofold_draw,
            cpuct=cpuct,
            gumbel=gumbel,
            gumbel_leaves=gumbel_leaves,
            gumbel_target_scale=gumbel_target_scale,
            worker_pool=worker_pool,
            min_visits=self.min_visits,
            max_utility_gap=self.max_utility_gap,
            min_policy=self.min_policy,
            heldout_geometries=heldout_geometries,
            branch_ledger=self.branches,
            root_ledger=self.roots,
            current_round=iteration,
            actor_updates=actor_updates,
            seed=self.seed + iteration * 2027,
        )
        self.queue = deque(selected)

    def allocate_ordinary_start(self, game_index, ordinary_new_index, default_starts):
        """Return (start_position_dict, restart_metadata_or_None) for a new ordinary game."""
        want_archive = scheduled_archive_slot(ordinary_new_index, self.fraction, self.round_offset)
        if want_archive:
            self.scheduled_archive_requests += 1
            if self.queue:
                spec = self.queue.popleft()
                self.allocated_this_round.append(dict(
                    game=game_index,
                    root_key=spec['root_key'],
                    move_key=spec['move_key'],
                    branch_id=spec['branch_id'],
                    selection_mode=spec['selection_mode'],
                    lineage_root_episode=spec['restart']['lineage_root_episode'],
                    restart_depth=spec['restart']['restart_depth'],
                ))
                return deepcopy(spec['child_position']), deepcopy(spec['restart'])
            self.fallback_to_default += 1
        else:
            self.default_requests += 1
        return deepcopy(default_starts[game_index % len(default_starts)]), None

    def stage_round_output(self, iteration, finished_records, in_flight_games, round_summary):
        """Write uncommitted round archive record before the learner checkpoint commit."""
        completed_branches = []
        for r in finished_records:
            restart = r.get('restart')
            if restart and restart.get('origin_kind') == 'archive_branch':
                outcome = 'capped' if r.get('capped') else (r['status'].get('winner') or 'draw')
                completed_branches.append(dict(
                    game=r['game'],
                    root_key=restart['root_key'],
                    move_key=restart['move_key'],
                    branch_id=restart['branch_id'],
                    lineage_root_episode=restart['lineage_root_episode'],
                    restart_depth=restart['restart_depth'],
                    outcome=outcome,
                    plies=r['plies'],
                ))
        payload = dict(
            format=FORMAT,
            round=int(iteration),
            allocated=self.allocated_this_round,
            completed=completed_branches,
            root_updates=self.pending_root_updates,
            summary=round_summary,
            at_utc=datetime.now(timezone.utc).isoformat(),
        )
        pending_path = self.output_dir / f'pending-{iteration:04}.json'
        atomic_write(pending_path, payload)
        atomic_write(self.output_dir.parent / f'archive-starts-{iteration:04}.json', payload)
        return payload

    def _apply_pending_file(self, pending_path, iteration):
        payload = json.loads(Path(pending_path).read_text())
        for root_key, update in payload.get('root_updates', {}).items():
            entry = self.roots.setdefault(root_key, dict(total_attempts=0, last_selected_round=None))
            entry.update(update)
        for item in payload.get('allocated', []):
            b_id = item['branch_id']
            b_entry = self.branches.setdefault(
                b_id,
                dict(
                    root_key=item['root_key'],
                    move_key=item['move_key'],
                    attempts=0,
                    completed_games=0,
                    outcomes={},
                    last_selected_round=None,
                ),
            )
            b_entry['attempts'] = int(b_entry.get('attempts', 0)) + 1
            b_entry['last_selected_round'] = int(iteration)
            r_entry = self.roots.setdefault(item['root_key'], dict(total_attempts=0, last_selected_round=None))
            r_entry['total_attempts'] = int(r_entry.get('total_attempts', 0)) + 1
            r_entry['last_selected_round'] = int(iteration)
            self.lineages[item['lineage_root_episode']] += 1
        for done in payload.get('completed', []):
            b_id = done['branch_id']
            b_entry = self.branches.setdefault(
                b_id,
                dict(
                    root_key=done['root_key'],
                    move_key=done['move_key'],
                    attempts=1,
                    completed_games=0,
                    outcomes={},
                    last_selected_round=int(iteration),
                ),
            )
            b_entry['completed_games'] = int(b_entry.get('completed_games', 0)) + 1
            outcomes = Counter(b_entry.get('outcomes', {}))
            outcomes[done['outcome']] += 1
            b_entry['outcomes'] = dict(outcomes)
        self.committed_round = max(self.committed_round, int(iteration))
        atomic_write(
            self.state_path,
            dict(
                format=FORMAT,
                committed_round=self.committed_round,
                branches=self.branches,
                roots=self.roots,
                lineages=dict(self.lineages),
                updated_at_utc=datetime.now(timezone.utc).isoformat(),
            ),
        )
        committed_path = self.output_dir / f'committed-{iteration:04}.json'
        Path(pending_path).replace(committed_path)

    def commit_round(self, iteration):
        """Promote pending round updates after model-NNNN.pt is atomically committed."""
        pending_path = self.output_dir / f'pending-{iteration:04}.json'
        if not pending_path.exists():
            return
        if not (self.output_dir.parent / f'model-{iteration:04}.pt').is_file():
            raise ValueError('Archive start state cannot commit before its learner checkpoint')
        self._apply_pending_file(pending_path, iteration)

    def build_round_report(self, *, finished_records, in_flight_games, admitted_rows, draws, selfplay_seconds):
        """Compute start share, actual policy/value row exposure, branch coverage, and outcomes."""
        ord_records = [r for r in finished_records if r.get('data_source') in (None, 'normal')]
        def_records = [r for r in ord_records if not r.get('restart')]
        arc_records = [r for r in ord_records if r.get('restart')]

        ord_inflight = [g for g in in_flight_games if g.data_source in (None, 'normal')]
        def_inflight = [g for g in ord_inflight if not getattr(g, 'restart', None)]
        arc_inflight = [g for g in ord_inflight if getattr(g, 'restart', None)]

        ord_admitted = [r for r in admitted_rows if r.get('data_source') in (None, 'normal')]
        ord_policy = [r for r in ord_admitted if len(r['policy'])]
        ord_value = [r for r in ord_admitted if r.get('value') is not None]

        arc_policy = sum(r.get('restart_source') == 'archive_branch' for r in ord_policy)
        def_policy = len(ord_policy) - arc_policy
        arc_value = sum(r.get('restart_source') == 'archive_branch' for r in ord_value)
        def_value = len(ord_value) - arc_value

        sampled_ord_policy = [
            r for p_batch, _ in (draws or []) for r in p_batch if r.get('data_source') in (None, 'normal')
        ]
        sampled_ord_value = [
            r for _, v_batch in (draws or []) for r in v_batch if r.get('data_source') in (None, 'normal')
        ]
        sampled_arc_policy = sum(r.get('restart_source') == 'archive_branch' for r in sampled_ord_policy)
        sampled_arc_value = sum(r.get('restart_source') == 'archive_branch' for r in sampled_ord_value)

        def outcome_breakdown(records):
            out = Counter()
            draw_reasons = Counter()
            for r in records:
                if r.get('capped'):
                    out['capped'] += 1
                elif r['status']['state'] == 'draw':
                    out['draw'] += 1
                    draw_reasons[r['status'].get('reason', 'unknown')] += 1
                else:
                    out[r['status']['winner']] += 1
            plies = [int(r['plies']) for r in records]
            return dict(
                games=len(records),
                outcomes=dict(out),
                draw_reasons=dict(draw_reasons),
                mean_plies=(sum(plies) / len(plies)) if plies else 0.0,
            )

        new_total = self. default_requests + self.scheduled_archive_requests
        actual_started_archive = len(self.allocated_this_round)
        actual_started_default = new_total - actual_started_archive

        search_wall = float(self.search_stats.get('wall_seconds', 0.0))
        return dict(
            configured_fraction=self.fraction,
            coverage_fraction=self.coverage_fraction,
            stage1=self.stage1_counts,
            shortlist=self.shortlist_stats,
            search=dict(
                self.search_stats,
                share_of_selfplay_seconds=search_wall / max(1e-9, float(selfplay_seconds)),
            ),
            allocation=dict(
                new_ordinary_games=new_total,
                scheduled_archive_starts=self.scheduled_archive_requests,
                actual_archive_starts=actual_started_archive,
                actual_default_starts=actual_started_default,
                actual_archive_start_fraction=actual_started_archive / max(1, new_total),
                fallback_to_default=self.fallback_to_default,
                selection_modes=dict(Counter(x['selection_mode'] for x in self.allocated_this_round)),
                restart_depths=dict(Counter(str(x['restart_depth']) for x in self.allocated_this_round)),
                carried_out_ordinary=dict(default=len(def_inflight), archive_branch=len(arc_inflight)),
            ),
            admitted_exposure=dict(
                ordinary_policy_rows=dict(
                    default=def_policy,
                    archive_branch=arc_policy,
                    archive_fraction=arc_policy / max(1, len(ord_policy)),
                ),
                ordinary_value_rows=dict(
                    default=def_value,
                    archive_branch=arc_value,
                    archive_fraction=arc_value / max(1, len(ord_value)),
                ),
            ),
            sampled_training_exposure=dict(
                ordinary_policy_draws=dict(
                    default=len(sampled_ord_policy) - sampled_arc_policy,
                    archive_branch=sampled_arc_policy,
                    archive_fraction=sampled_arc_policy / max(1, len(sampled_ord_policy)),
                ),
                ordinary_value_draws=dict(
                    default=len(sampled_ord_value) - sampled_arc_value,
                    archive_branch=sampled_arc_value,
                    archive_fraction=sampled_arc_value / max(1, len(sampled_ord_value)),
                ),
            ),
            outcomes_by_origin=dict(
                default=outcome_breakdown(def_records),
                archive_branch=outcome_breakdown(arc_records),
            ),
            coverage=dict(
                cumulative_unique_roots=len(self.roots) + len({x['root_key'] for x in self.allocated_this_round} - set(self.roots)),
                cumulative_unique_branches=len(self.branches) + len({x['branch_id'] for x in self.allocated_this_round} - set(self.branches)),
                round_unique_roots=len({x['root_key'] for x in self.allocated_this_round}),
                round_unique_branches=len({x['branch_id'] for x in self.allocated_this_round}),
                round_unique_lineages=len({x['lineage_root_episode'] for x in self.allocated_this_round}),
            ),
        )


def run_offline_audit(
    run_dir,
    output_path,
    *,
    window_rounds=12,
    shortlist_size=128,
    coverage_fraction=0.20,
    search_simulations=0,
    device='cpu',
    heldout_bank=None,
):
    """Read-only offline audit of Stage 1 shortlisting (and optional Stage 2 search) on a committed run."""
    run_dir = Path(run_dir).resolve()
    report = json.loads((run_dir / 'training/report.json').read_text())
    if (report['rules_version'], report['tensor_schema'], report['resolver_version']) != (
        RULES_VERSION, SCHEMA, RESOLVER_VERSION
    ):
        raise ValueError('Run report schema/rules/resolver mismatch')

    heldout = set()
    if heldout_bank:
        heldout_file = Path(heldout_bank) / 'heldout-geometries.json'
        if heldout_file.exists():
            heldout = set(json.loads(heldout_file.read_text()))

    rounds = report['rounds']
    latest_round = int(rounds[-1]['iteration'])
    next_round = latest_round + 1
    candidates, stage1_counts = extract_candidates_from_rounds(
        rounds,
        current_round=next_round,
        window_rounds=window_rounds,
        heldout_geometries=heldout,
    )
    shortlist, shortlist_stats = shortlist_candidates(
        candidates,
        shortlist_size=shortlist_size,
        coverage_fraction=coverage_fraction,
        seed=int(report['configuration']['seed']) + next_round * 1009,
    )
    result = dict(
        source_run=str(run_dir),
        latest_committed_round=latest_round,
        target_next_round=next_round,
        window_rounds=window_rounds,
        stage1_counts=stage1_counts,
        shortlist_stats=shortlist_stats,
        sample_shortlist=[
            {k: v for k, v in c.items() if k != 'position'}
            for c in shortlist[:16]
        ],
    )

    if search_simulations > 0:
        from gpu_model import Evaluator
        from gpu_model_v2 import load_any
        from gpu_native import NativeRules
        from study import Engine, binary_path

        cfg = report['configuration']
        checkpoint = rounds[-1]['checkpoint']
        model, saved = load_any(checkpoint, device, weights='ema')
        if device == 'cuda' and cfg.get('inference_runtime') == 'cuda-graph':
            from gpu_cuda_graph import GraphEvaluator
            evaluator = GraphEvaluator(
                model,
                compile_trunk=cfg.get('compile_trunk', True),
                pinned_bytes=int(cfg.get('inference_pinned_mib', 128)) << 20,
                policy_graphs=cfg.get('policy_graphs', True),
                pipelined=cfg.get('pipelined_inference', True),
            )
        else:
            evaluator = Evaluator(model, device, amp=(device == 'cuda'))

        binary = cfg.get('binary') if cfg.get('binary') and Path(cfg['binary']).exists() else binary_path()
        engine = Engine(binary)
        try:
            rules = NativeRules(engine, int(cfg['seed']), verify_mate=True)
            moves_left = dict(
                slope=cfg.get('moves_left_slope', 0.002),
                max=cfg.get('moves_left_max', 0.05),
                threshold=cfg.get('moves_left_threshold', 0.75),
            )
            gumbel = (
                dict(
                    considered=cfg.get('gumbel_considered', 32),
                    c_visit=cfg.get('gumbel_c_visit', 50.0),
                    c_scale=cfg.get('gumbel_c_scale', 1.0),
                    **(
                        dict(
                            base_considered=cfg.get('gumbel_base_considered', 16),
                            piece_extra=cfg.get('gumbel_piece_extra', 1),
                        )
                        if cfg.get('gumbel_piece_extra')
                        else {}
                    ),
                )
                if cfg.get('search') == 'gumbel'
                else None
            )
            selected, _, search_stats = search_and_select_branches(
                shortlist,
                rules=rules,
                evaluator=evaluator,
                simulations=search_simulations,
                inference_batch_size=int(cfg.get('inference_batch_size', 128)),
                search_threads=int(cfg.get('search_threads', 8)),
                private_pools=bool(cfg.get('private_pools', True)),
                moves_left=moves_left,
                draw_score=float(cfg.get('draw_score', -0.1)),
                twofold_draw=bool(cfg.get('twofold_draw', True)),
                cpuct=float(cfg.get('cpuct', 1.5)),
                gumbel=gumbel,
                gumbel_leaves=int(cfg.get('gumbel_leaves', 4)),
                gumbel_target_scale=float(cfg.get('gumbel_target_scale', 0.3)),
                heldout_geometries=heldout,
                current_round=next_round,
                actor_updates=int(saved.get('updates_done', 0)),
            )
            result['stage2_search'] = search_stats
            result['sample_selected_branches'] = [
                dict(
                    root_key=s['root_key'],
                    move_key=s['move_key'],
                    selection_mode=s['selection_mode'],
                    source_episode=s['restart']['source_episode'],
                    source_round=s['restart']['source_round'],
                    source_ply=s['restart']['source_ply'],
                    archived_move=s['restart']['archived_move'],
                    prefix_move=s['restart']['prefix_move'],
                    selection_search=s['restart']['selection_search'],
                    child_halfmove=s['child_position']['halfmove'],
                    child_fullmove=s['child_position']['fullmove'],
                    child_history_len=len(s['child_position'].get('history', [])),
                )
                for s in selected[:16]
            ]
        finally:
            engine.close()

    if output_path:
        atomic_write(output_path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    audit = sub.add_parser('audit', help='Read-only offline audit on a committed run')
    audit.add_argument('--run', required=True)
    audit.add_argument('--output', required=True)
    audit.add_argument('--window-rounds', type=int, default=12)
    audit.add_argument('--shortlist-size', type=int, default=128)
    audit.add_argument('--coverage-fraction', type=float, default=0.20)
    audit.add_argument('--search-simulations', type=int, default=0)
    audit.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    audit.add_argument('--heldout-bank', default='')
    args = p.parse_args()
    if args.cmd == 'audit':
        res = run_offline_audit(
            args.run,
            args.output,
            window_rounds=args.window_rounds,
            shortlist_size=args.shortlist_size,
            coverage_fraction=args.coverage_fraction,
            search_simulations=args.search_simulations,
            device=args.device,
            heldout_bank=args.heldout_bank or None,
        )
        print(json.dumps({k: v for k, v in res.items() if not k.startswith('sample_')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
