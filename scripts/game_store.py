#!/usr/bin/env python3
"""Self-play games in compact, memory-mapped segments: for training on millions of positions, and as a replay window that is
counted in games.

A segment is one finished shard of rows (a round of some run, or a set from the TPU player), about 1.3 KB a position:
positions compressed one by one, policies as float16, the reflected copy's order (scripts/mirror_corpus.py), and per row
the game, its result and the searched value. Curriculum rows (data_source 'endgame') are left out. Sources are only read.

  game_store.py add --store DIR --name NAME --shard FILE.rows.pt --seed SEED [--mirror FILE.mirror.pt | --make-mirror]
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import zlib

import numpy as np

NONE = 127  # value of a game without a result (the ply cap)
# Rows before Dec 21 kept the root's averaged value and draw probability, not each move's. Least squares on 32,000 positions of
# TPU games, checked on 33,000 others: the best move's value from (1, q, q^2, q^3, d, q*d, |q|, d^2). The estimate predicts
# results as well as the real one (cross-entropy 0.635 against 0.636; root as recorded 0.649).
ROOT_VALUE = (.07283, 1.07388, -.61511, -.0722, -.02045, -.14774, .53776, -.05668)
ROOT_DRAW = (-.01509, -.02917, -.0042, .03234, 1.08688, -.54096, .01489, -.06649)
FIELDS = ('position', 'position_at', 'policy', 'policy_at', 'mirror', 'mirror_at', 'digest', 'mirror_digest', 'value', 'searched',
          'moves_left', 'game', 'ply', 'seed', 'generated')


def searched_wdl(row, min_visits=16):
    """(loss, draw, win) of the best move after the search, estimated from the root when its moves were not recorded; or None."""
    from gpu_targets import search_wdl
    if row.get('children'):
        return search_wdl(row, min_visits)
    search = row.get('search') or {}
    if search.get('q') is None or search.get('draw') is None:
        return None
    q, d = search['q'], search['draw']
    terms = (1., q, q * q, q ** 3, d, q * d, abs(q), d * d)
    draw = min(max(sum(a * b for a, b in zip(ROOT_DRAW, terms)), 0.), 1.)
    value = min(max(sum(a * b for a, b in zip(ROOT_VALUE, terms)), draw - 1.), 1. - draw)
    return (1. - draw - value) / 2., draw, (1. - draw + value) / 2.


def dictionary(store):
    return (Path(store) / 'positions.dict').read_bytes()


def make_dictionary(store, rows):
    """A fixed compression dictionary from sample positions; the store's first file."""
    path = Path(store) / 'positions.dict'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        step = max(1, len(rows) // 16)
        temporary = path.with_name(f'.{path.name}.{os.getpid()}')
        temporary.write_bytes(b''.join(text(r['position']) for r in rows[::step])[-32768:])
        os.replace(temporary, path)


def text(position):
    return json.dumps(position, separators=(',', ':')).encode()


def add(store, name, rows, seed, mirror=None, source=None):
    """Write one segment. `mirror`: {row index: (digest, order)} of the shard's reflected rows. Returns its counts."""
    out = Path(store) / name
    if out.exists():
        raise FileExistsError(out)
    words = dictionary(store)
    games, columns = {}, {k: [] for k in FIELDS}
    position_at = policy_at = mirror_at = 0
    for index, row in enumerate(rows):
        if row.get('data_source') == 'endgame':
            continue
        policy = np.asarray(row['policy'], np.float32)
        if len(policy) and not (np.isfinite(policy).all() and (policy >= 0).all() and abs(policy.sum() - 1) < 1e-3):
            raise ValueError(f'{name}: row {index} has no valid search policy')
        pack = zlib.compressobj(1, zlib.DEFLATED, -15, 8, zlib.Z_DEFAULT_STRATEGY, words)
        packed = pack.compress(text(row['position'])) + pack.flush()
        reflected = mirror.get(index) if mirror else None
        if reflected and len(reflected[1]) != len(policy) and len(policy):
            raise ValueError(f'{name}: row {index} has a reflected order of another length')
        key = str(row.get('episode_id') or row['game'])
        value, searched = row['value'], searched_wdl(row)
        columns['position'].append(packed)
        columns['position_at'].append(position_at)
        columns['policy'].append(policy.astype(np.float16))
        columns['policy_at'].append(policy_at)
        columns['mirror'].append(np.asarray(reflected[1] if reflected else [], np.uint16))
        columns['mirror_at'].append(mirror_at if reflected else -1)
        columns['digest'].append(int(row['action_digest'], 16) if row.get('action_digest') else 0)
        columns['mirror_digest'].append(int(reflected[0], 16) if reflected else 0)
        columns['value'].append(NONE if value is None else int(value))
        columns['searched'].append(searched or (math.nan,) * 3)
        columns['moves_left'].append(-1 if row.get('moves_left') is None or value is None else int(row['moves_left']))
        columns['game'].append(games.setdefault(key, len(games)))
        columns['ply'].append(row['ply'])
        columns['seed'].append(int(row['resolver_seed'] if row.get('resolver_seed') is not None else seed))
        columns['generated'].append(int(row.get('generated_round') or 0))
        position_at += len(packed)
        policy_at += len(policy)
        mirror_at += len(reflected[1]) if reflected else 0
    temporary = out.with_name(f'.{name}.{os.getpid()}')
    temporary.mkdir(parents=True)
    kinds = dict(position_at=np.int64, policy_at=np.int64, mirror_at=np.int64, digest=np.uint64, mirror_digest=np.uint64,
                 value=np.int8, searched=np.float16, moves_left=np.int32, game=np.int32, ply=np.int32, seed=np.int64,
                 generated=np.int32)
    save = lambda key, array: np.save(temporary / f'{key}.npy', array)
    save('position', np.frombuffer(b''.join(columns['position']), np.uint8))
    for key, kind in (('policy', np.float16), ('mirror', np.uint16)):
        save(key, np.concatenate(columns[key]) if columns[key] else np.empty(0, kind))
    for key, kind in kinds.items():
        save(key, np.asarray(columns[key] + ([position_at] if key == 'position_at' else [policy_at] if key == 'policy_at' else []), kind))
    counts = dict(rows=len(columns['ply']), games=len(games), left_out=len(rows) - len(columns['ply']),
                  mirrored=sum(at >= 0 for at in columns['mirror_at']))
    (temporary / 'meta.json').write_text(json.dumps(dict(counts, source=source, seed=seed, game_ids=list(games))) + '\n')
    os.replace(temporary, out)
    return counts


def sidecar(path, sha256=None):
    """A mirror file (mirror_corpus.py or replay_mirror.py) as {row index: (digest, order)}."""
    import torch
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if sha256 and saved.get('sha256') not in (None, sha256):
        raise ValueError(f'{path} belongs to another shard')
    at, order = saved['perm_offsets'].tolist(), saved['perm'].numpy()
    return {i: (saved['digests'][k], order[at[k]:at[k + 1]]) for k, i in enumerate(saved['rows'].tolist())}


class GameStore:
    """Rows of some segments as one sequence. Positions and policies stay on disk (the page cache holds what is used)."""

    def __init__(self, store, names):
        self.store, self.names = Path(store), list(names)
        self.words = dictionary(store)
        self.parts = [{k: np.load(self.store / n / f'{k}.npy', mmap_mode='r') for k in FIELDS} for n in self.names]
        self.meta = [json.loads((self.store / n / 'meta.json').read_text()) for n in self.names]
        self.first = np.cumsum([0] + [m['rows'] for m in self.meta])
        whole = lambda key: (np.concatenate([np.asarray(p[key]) for p in self.parts]) if self.parts else np.empty(0, np.int64))
        self.value, self.ply = whole('value'), whole('ply')
        starts = np.cumsum([0] + [m['games'] for m in self.meta])
        self.game = np.concatenate([np.asarray(p['game'], np.int64) + s for p, s in zip(self.parts, starts)])
        self.games = int(starts[-1])
        self.has_policy = np.concatenate([np.diff(np.asarray(p['policy_at'])) > 0 for p in self.parts])
        self.policy_rows = np.flatnonzero(self.has_policy)
        labelled = np.flatnonzero(self.value != NONE)
        order = labelled[np.argsort(self.game[labelled], kind='stable')]
        at = np.flatnonzero(np.r_[True, np.diff(self.game[order]) != 0]) if len(order) else np.empty(0, np.int64)
        self.value_order, self.value_at = order, np.r_[at, len(order)]
        self._epoch = None

    def __len__(self):
        return int(self.first[-1])

    def row(self, i, reflect=False):
        """One row in the trainer's shape (corpus_training reads these keys); its reflected copy when it has one."""
        s = int(np.searchsorted(self.first, i, side='right')) - 1
        p, j = self.parts[s], int(i - self.first[s])
        a, b = int(p['policy_at'][j]), int(p['policy_at'][j + 1])
        raw = zlib.decompressobj(-15, zdict=self.words).decompress(p['position'][p['position_at'][j]:p['position_at'][j + 1]].tobytes())
        policy, digest = np.asarray(p['policy'][a:b], np.float32), int(p['digest'][j])
        at = int(p['mirror_at'][j])
        reflect = bool(reflect and at >= 0)
        if reflect:
            from mirror_corpus import mirror_position
            raw = text(mirror_position(json.loads(raw)))
            policy, digest = policy[np.asarray(p['mirror'][at:at + (b - a)], np.int64)], int(p['mirror_digest'][j])
        if len(policy):
            policy = policy / policy.sum()
        import torch
        value, moves = int(p['value'][j]), int(p['moves_left'][j])
        searched = np.asarray(p['searched'][j], np.float32)
        return dict(position_json=raw, policy=torch.from_numpy(policy), value=None if value == NONE else float(value),
                    moves_left=None if moves < 0 else float(moves), searched=None if np.isnan(searched).any() else searched,
                    episode_id=int(self.game[i]), ply=int(p['ply'][j]), resolver_seed=int(p['seed'][j]),
                    action_digest=f'{digest:016x}' if digest else '', data_source='normal', index=int(i), mirrored=reflect)

    def policy_batch(self, update, size, seed):
        """Consecutive slices of seeded shuffles of all rows: every position once before any comes again."""
        n, start, out = len(self.policy_rows), update * size, []
        while len(out) < size:
            epoch, offset = divmod(start + len(out), n)
            if self._epoch is None or self._epoch[0] != (seed, epoch):
                self._epoch = (seed, epoch), np.random.default_rng([seed, epoch]).permutation(n)
            out.extend(self._epoch[1][offset:offset + size - len(out)])
        return self.policy_rows[np.asarray(out)]

    def value_batch(self, size, rng, power=.5):
        """Rows for the result target: a game with weight (its positions) ** power, then one of its positions.
        0: every game the same; 0.5: as the self-play trainer until now; 1: every position the same."""
        lengths = np.diff(self.value_at)
        if not len(lengths):
            return np.empty(0, np.int64)
        weights = lengths.astype(float) ** power
        chosen = rng.choice(len(lengths), size=size, p=weights / weights.sum())
        return self.value_order[self.value_at[chosen] + (rng.random(size) * lengths[chosen]).astype(np.int64)]

    def sample(self, per_game, seed, games=None):
        """Fixed evaluation rows: up to `per_game` positions from each game (or from `games` of them), with a result and a policy."""
        rng, out = np.random.default_rng(seed), []
        for g in rng.permutation(len(self.value_at) - 1)[:games]:
            rows = self.value_order[self.value_at[g]:self.value_at[g + 1]]
            rows = rows[self.has_policy[rows]]
            out.extend(rng.permutation(rows)[:per_game].tolist())
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('add',))
    p.add_argument('--store', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--shard', required=True)
    p.add_argument('--seed', type=int, required=True, help='Resolver seed of rows that record none')
    p.add_argument('--mirror')
    p.add_argument('--make-mirror', action='store_true')
    a = p.parse_args()
    print(json.dumps(add_shard(a.store, a.name, a.shard, a.seed, a.mirror, a.make_mirror)))


def add_shard(store, name, shard, seed, mirror=None, make_mirror=False):
    """One replay file as a segment; its checksum is verified first."""
    from carry_replay import source_rows
    rows, record = source_rows(shard)
    if not mirror:  # moves after a quick search (the TPU player's `quick`) were only played: no policy, and a value from few visits
        rows = [r for r in rows if r.get('full_search') is not False]
    make_dictionary(store, rows)
    found = sidecar(mirror, record['sha256']) if mirror else None
    if make_mirror and not mirror:
        from mirror_corpus import mirror_rows
        found = {i: (digest, order) for i, digest, order in mirror_rows(rows, seed=seed)[0]}
    return dict(add(store, name, rows, seed, found, dict(path=str(Path(shard).resolve()), sha256=record['sha256'])), name=name)


if __name__ == '__main__':
    main()
