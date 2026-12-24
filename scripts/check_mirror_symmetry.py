#!/usr/bin/env python3
"""Is reflecting files (x -> -x) a symmetry of our rules and action grouping?

Castling is hard-coded to the standard geometry (king on file 5, rooks on 1/8),
so only positions without castling rights qualify. For each such position this
encodes the position and its mirror (pieces and en-passant square reflected) and
checks: same game status and action count; each action class maps to exactly one
mirrored class (same piece, same regions with reflected direction); the
per-piece features are equal. A region ending at the 64-bit coordinate limit
counts as unbounded and represented-square counts are compared within one: the
limit is asymmetric by one. History is a list
of position hashes, which cannot be reflected, so positions with history are
checked with it removed and their repetition features are not compared.
With --corpus, also the share of sampled ordinary corpus rows that can be
mirrored exactly: no castling rights, and an encoding unchanged when history is
replaced by distinct dummy hashes of the same length (no repetition reaches the
features, so none does in the mirror either; history length is a feature).
With --checkpoints, also each network's value of every position and its mirror
(first seed, full encodings): a network that already respects the symmetry gives
both the same value. Exploratory: a candidate data augmentation, nothing trains on it.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch
import relative_chess_native as native

from gpu_model import collate
from gpu_model_v2 import load_any
from gpu_schema import SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def mirror(position):
    q = json.loads(json.dumps(position))
    for piece in q['pieces']:
        piece['at']['x'] = str(-int(piece['at']['x']))
    if q.get('ep'):
        q['ep']['x'] = str(-int(q['ep']['x']))
    return q


def classes(actions, reflect):
    sign = -1 if reflect else 1
    out = collections.Counter()
    for a in actions:
        x, y = int(a['mv']['from']['x']), int(a['mv']['from']['y'])
        end = lambda r: max(abs(x + int(r['last_step']) * r['direction'][0]), abs(y + int(r['last_step']) * r['direction'][1]))
        last = lambda r: 'unbounded' if end(r) > 2 ** 63 - 16 else r['last_step']
        regions = tuple(sorted((sign * r['direction'][0], r['direction'][1], r['first_step'], last(r),
                                r['step_parity']) for r in a['regions']))
        if not regions:
            mv = a['mv']
            regions = ((sign * int(mv['to']['x']), int(mv['to']['y'])),)
        out[(a['piece_id'], regions)] += 1
    return out


def tensors(arrays):
    item = {k: torch.from_numpy(v) for k, v in arrays.items() if k != 'schema'}
    item.update(schema=SCHEMA, _packed=True)
    return item


def mirror_values(pairs, path):
    model, _ = load_any(path, 'cpu')
    model.eval()
    values = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16):
            chunk = pairs[i:i + 16]
            _, v = model(collate([tensors(a) for pair in chunk for a in pair], 'cpu'), value_only=True)
            values.extend(v.reshape(-1, 2).tolist())
    v = np.array(values)
    diff = v[:, 0] - v[:, 1]
    return dict(positions=len(v), value_std=float(v[:, 0].std()), mean_abs_diff=float(np.abs(diff).mean()),
                rms_diff=float(np.sqrt((diff ** 2).mean())), share_abs_diff_over_0_1=float((np.abs(diff) > 0.1).mean()),
                correlation=float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]))


def mirrorable_share(corpus, files, per_file, seed=5):
    import glob
    import random
    from carry_replay import source_rows
    random.seed(seed)
    stats = collections.Counter()
    for path in random.sample(sorted(glob.glob(str(ROOT / corpus / 'train' / '*.rows.pt'))), files):
        rows = [r for r in source_rows(path)[0] if r.get('data_source') != 'endgame']
        for row in random.sample(rows, min(per_file, len(rows))):
            position = row['position']
            stats['rows'] += 1
            if position.get('castling'):
                stats['castling_rights'] += 1
                continue
            dummy = dict(position, history=[str(i + 1) for i in range(len(position.get('history') or []))])
            (m1, a1), (m2, a2) = native.encode(json.dumps([dict(position=position), dict(position=dummy)]),
                                               int(row['resolver_seed']))
            same = json.loads(m1)['actions'] == json.loads(m2)['actions'] and all(
                np.array_equal(a1[k], a2[k]) for k in a1 if k != 'schema')
            stats['mirrorable' if same else 'repetition_dependent'] += 1
    return dict(stats, mirrorable_share=stats['mirrorable'] / stats['rows'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--positions', default='runs/encode-cost-20261029/positions.json')
    p.add_argument('--seeds', type=int, nargs='+', default=[20261028, 7])
    p.add_argument('--checkpoints', nargs='*', default=[])
    p.add_argument('--corpus')
    p.add_argument('--corpus-files', type=int, default=6)
    p.add_argument('--corpus-rows-per-file', type=int, default=500)
    p.add_argument('--output')
    args = p.parse_args()
    torch.set_num_threads(4)
    positions = [p for p in json.loads((ROOT / args.positions).read_text()) if not p.get('castling')]
    stats, pairs = collections.Counter(), []
    for seed in args.seeds:
        for position in positions:
            position = dict(position, history=[], history_squares=[])
            (m1, a1), (m2, a2) = native.encode(json.dumps([dict(position=position), dict(position=mirror(position))]), seed)
            if seed == args.seeds[0] and args.checkpoints:
                pairs.append((a1, a2))
            m1, m2 = json.loads(m1), json.loads(m2)
            stats['positions'] += 1
            stats['status_equal'] += m1['status'] == m2['status']
            stats['action_count_equal'] += len(m1['actions']) == len(m2['actions'])
            stats['classes_equal'] += classes(m1['actions'], False) == classes(m2['actions'], True)
            stats['piece_features_equal'] += np.array_equal(a1['pieces'], a2['pieces'])
            stats['global_features_equal'] += np.array_equal(a1['global'], a2['global'])
            counts = lambda m: sorted(int(a['represented_squares']) for a in m['actions'])
            c1, c2 = counts(m1), counts(m2)
            stats['represented_equal'] += c1 == c2
            stats['represented_within_one'] += len(c1) == len(c2) and all(abs(x - y) <= 1 for x, y in zip(c1, c2))
    out = dict(positions=args.positions, seeds=args.seeds, results=dict(stats),
               values={path: mirror_values(pairs, path) for path in args.checkpoints},
               corpus=args.corpus and mirrorable_share(args.corpus, args.corpus_files, args.corpus_rows_per_file))
    print(json.dumps(out, indent=1))
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
