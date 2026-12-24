#!/usr/bin/env python3
"""File-reflected (x -> -x) copies of corpus rows, for training augmentation.

Reflection is an exact symmetry of our rules and action grouping for positions
without castling rights (scripts/check_mirror_symmetry.py). History is stored as
position hashes, which cannot be reflected; a mirrored row gets distinct dummy
hashes of the same length instead, which is exact only when no repetition reaches
the row's features. So a row qualifies when it has no castling rights and its full
encoding is unchanged with dummy history. For each qualifying row this records the
mirrored position's action digest and the permutation taking the row's policy
target (recorded action order) to the mirrored action order, matching action
classes by piece and reflected regions (or reflected destination and promotion).
Both action orders are checked against digests. Writes <output>/<shard>.mirror.pt
and a manifest naming the corpus; the corpus itself is not modified.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

LIMIT = 2 ** 63 - 16  # a region ending here runs to the coordinate limit (asymmetric by one)


def mirror_position(position):
    """Reflected position with dummy history (same length) and reflected history squares."""
    q = json.loads(json.dumps(position))
    for piece in q['pieces']:
        piece['at']['x'] = str(-int(piece['at']['x']))
    if q.get('ep'):
        q['ep']['x'] = str(-int(q['ep']['x']))
    q['history'] = dummy_history(position)
    q['history_squares'] = [dict(s, x=str(-int(s['x']))) for s in position.get('history_squares') or []]
    return q


def dummy_history(position):
    return [str(i + 1) for i in range(len(position.get('history') or []))]


def class_key(action, reflect):
    """An action class's identity under reflection of the mover's actions."""
    sign = -1 if reflect else 1
    mv = action['mv']
    x, y = int(mv['from']['x']), int(mv['from']['y'])
    if not action['regions']:
        return action['piece_id'], (sign * int(mv['to']['x']), int(mv['to']['y']), mv.get('promotion'))
    regions = []
    for r in action['regions']:
        dx, dy, last = r['direction'][0], r['direction'][1], int(r['last_step'])
        end = max(abs(x + last * dx), abs(y + last * dy))
        regions.append((sign * dx, dy, r['first_step'], 'unbounded' if end > LIMIT else r['last_step'], r['step_parity']))
    return action['piece_id'], tuple(sorted(regions))


def mirror_rows(rows, threads=1, seed=None):
    """(index, mirrored digest, permutation) for each qualifying row, plus counts. `seed`
    is the resolver seed of rows that record none (a run's own self-play rows)."""
    import relative_chess_native as native
    stats = dict(rows=len(rows), castling_rights=0, repetition_dependent=0, unmatched=0, mirrored=0)
    out = []
    for index, row in enumerate(rows):
        position = row['position']
        if position.get('castling'):
            stats['castling_rights'] += 1
            continue
        row_seed = int(row['resolver_seed'] if row.get('resolver_seed') is not None else seed)
        dummy = dict(position, history=dummy_history(position))
        (d1, n1, a1), (d2, n2, a2) = native.encode_rows(json.dumps([dict(position=position, value_only=False),
                                                                    dict(position=dummy, value_only=False)]), row_seed, threads)
        if (d1, n1) != (d2, n2) or any(not np.array_equal(a1[k], a2[k]) for k in a1 if k != 'schema'):
            stats['repetition_dependent'] += 1
            continue
        (m1, _), (m2, _) = native.encode(json.dumps([dict(position=dummy), dict(position=mirror_position(position))]),
                                         row_seed)
        original, mirrored = json.loads(m1)['actions'], json.loads(m2)['actions']
        if native.action_digest([a['id'] for a in original]) != d1 or (row.get('action_digest') or d1) != d1:
            raise ValueError(f'row {index}: described actions differ from the recorded/encoded order')
        where = {class_key(a, False): i for i, a in enumerate(original)}
        keys = [class_key(a, True) for a in mirrored]
        if len(where) != len(original) or len(keys) != len(original) or set(keys) != set(where):
            stats['unmatched'] += 1
            continue
        out.append((index, native.action_digest([a['id'] for a in mirrored]), [where[k] for k in keys]))
        stats['mirrored'] += 1
    return out, stats


def shard(path, output):
    from gpu_replay_store import load_rows
    rows = list(load_rows(path))
    found, stats = mirror_rows(rows)
    lengths = [len(p) for _, _, p in found]
    torch.save(dict(rows=torch.tensor([i for i, _, _ in found], dtype=torch.int64),
                    digests=[d for _, d, _ in found],
                    perm_offsets=torch.tensor(np.cumsum([0] + lengths), dtype=torch.int64),
                    perm=torch.tensor([j for _, _, p in found for j in p], dtype=torch.int32)), output)
    return str(path), stats


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mirror_file(directory, shard_path):
    return Path(directory) / (Path(shard_path).name.removesuffix('.rows.pt') + '.mirror.pt')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', required=True)
    p.add_argument('--output', required=True, help='Fresh directory')
    p.add_argument('--split', default='train')
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args(argv)
    from corpus_training import corpus_files
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    files = corpus_files(args.corpus, args.split)
    started = datetime.now(timezone.utc).isoformat()
    totals, shards = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for path, stats in pool.map(shard, files, [mirror_file(directory, f) for f in files]):
            shards[Path(path).name] = dict(stats, sha256=sha256(mirror_file(directory, path)))
            totals = {k: totals.get(k, 0) + v for k, v in stats.items()}
            print(json.dumps(dict(shard=Path(path).name, **stats)), flush=True)
    manifest = dict(format='relative-corpus-mirror-v1', corpus=str(Path(args.corpus).resolve()),
                    corpus_manifest_sha256=sha256(Path(args.corpus) / 'manifest.json'), split=args.split,
                    reflection='x -> -x; dummy history of equal length; reflected history squares',
                    totals=totals, shards=shards, started_at_utc=started,
                    finished_at_utc=datetime.now(timezone.utc).isoformat())
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
