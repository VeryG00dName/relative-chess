"""File-reflected (x -> -x) training rows for the self-play replay window.

The corpus trainer's augmentation (scripts/mirror_corpus.py) for gpu_train.py
--mirror-probability: a qualifying row (no castling rights, encoding unchanged by
dummy history) has an exact mirror with the same value and moves-left targets and
its policy target permuted class to class. Each replay shard gets a sidecar in the
run's own mirror/ directory, named by the shard and its SHA-256 (carried shards of
other runs are never written next to), holding every qualifying row's mirrored
action digest and permutation. Rows are annotated in memory (`row['mirror']`,
never saved); a drawn row is replaced by its reflection with a seeded probability.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from mirror_corpus import mirror_position, mirror_rows
from file_cache import release_file_cache

CHUNK = 256


def _chunk(task):
    rows, seed = task
    return mirror_rows(rows, seed=seed)


def compute(rows, seed, workers):
    """(index, digest, permutation) of every qualifying row, plus counts. Spawned
    workers: the trainer holds CUDA and threads, so it must not fork."""
    slim = [dict(position=r['position'], resolver_seed=r.get('resolver_seed'), action_digest=r.get('action_digest'))
            for r in rows]
    tasks = [(slim[i:i + CHUNK], seed) for i in range(0, len(slim), CHUNK)]
    found, stats = [], {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for start, (part, counts) in zip(range(0, len(slim), CHUNK), pool.map(_chunk, tasks)):
            found += [(start + i, digest, perm) for i, digest, perm in part]
            stats = {k: stats.get(k, 0) + v for k, v in counts.items()}
    return found, stats


def sidecar_path(directory, replay_path):
    record = json.loads(Path(str(replay_path) + '.json').read_text())
    name = Path(replay_path).name.removesuffix('.rows.pt')
    return Path(directory) / f"{name}-{record['sha256'][:16]}.mirror.pt", record


def annotate_file(directory, replay_path, rows, seed, workers):
    """Annotate `rows`, the last len(rows) rows of the shard, from its sidecar
    (computed from the whole shard and saved when missing). Returns its counts."""
    from gpu_replay_store import load_rows
    path, record = sidecar_path(directory, replay_path)
    if path.exists():
        side = torch.load(path, map_location='cpu', weights_only=True)
        release_file_cache(path)
        if side['sha256'] != record['sha256'] or side['total'] != record['rows']:
            raise ValueError(f'{path}: mirror sidecar does not match {replay_path}')
    else:
        whole = rows if len(rows) == record['rows'] else load_rows(replay_path)
        found, stats = compute(whole, seed, workers)
        lengths = [len(p) for _, _, p in found]
        side = dict(sha256=record['sha256'], total=record['rows'], seed=seed, stats=stats,
                    rows=torch.tensor([i for i, _, _ in found], dtype=torch.int64), digests=[d for _, d, _ in found],
                    perm_offsets=torch.tensor(np.cumsum([0] + lengths), dtype=torch.int64),
                    perm=torch.tensor([j for _, _, p in found for j in p], dtype=torch.int32))
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + '.tmp')
        torch.save(side, temporary)
        temporary.replace(path)
        release_file_cache(path, written=True)
    first = record['rows'] - len(rows)
    where = {int(i): k for k, i in enumerate(side['rows'].tolist())}
    offsets = side['perm_offsets'].tolist()
    annotated = 0
    for j, row in enumerate(rows):
        k = where.get(first + j)
        if k is not None:
            row['mirror'] = (side['digests'][k], side['perm'][offsets[k]:offsets[k + 1]])
            annotated += 1
    return dict(side['stats'], annotated=annotated)


def reflected(row):
    """The row's exact mirror: reflected position (dummy history), permuted policy."""
    digest, perm = row['mirror']
    policy = row['policy']
    return dict(row, position=mirror_position(row['position']), action_digest=digest, mirrored=True,
                policy=policy[perm.long()] if len(policy) else policy)


def reflect(rows, probability, rng_key):
    """Replace each annotated row by its mirror with `probability`, seeded by `rng_key`."""
    if not probability:
        return rows
    flips = np.random.default_rng(rng_key).random(len(rows)) < probability
    return [reflected(r) if flip and 'mirror' in r else r for r, flip in zip(rows, flips)]
