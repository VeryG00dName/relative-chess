#!/usr/bin/env python3
"""Carry a checkpoint's replay window into one shard for a new run (--init-replay).

Replay rows store exact positions and their recorded search targets, not
tensors, so they stay valid under new input features as long as the rules and
move resolver are unchanged: training re-encodes every row with the resolver
seed it was recorded under and checks its action digest. Curriculum rows are
dropped (a new run brings its own curriculum and labels); the rest keep their
positions, targets and observed outcomes and are re-tagged as older than round
1. Source shards are only read, after their checksums are verified.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import torch

from gpu_replay_store import FORMAT, save_rows
from gpu_rules import RULES_VERSION
from gpu_schema import RESOLVER_VERSION


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_rows(path):
    """Rows of one replay shard of any tensor schema, refusing other rules/resolvers."""
    record = json.loads(Path(str(path) + '.json').read_text())
    if (record['format'], record['resolver'], record['rules']) != (FORMAT, RESOLVER_VERSION, RULES_VERSION):
        raise ValueError(f'{path}: replay format, resolver or rules differ; it cannot be re-encoded faithfully')
    if digest(path) != record['sha256']:
        raise ValueError(f'{path}: replay checksum mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    rows = json.loads(gzip.decompress(payload['metadata_gz']))
    lengths = payload['policy_lengths'].tolist()
    if len(lengths) != len(rows) or sum(lengths) != payload['policy'].numel():
        raise ValueError(f'{path}: malformed replay policy columns')
    offset = 0
    for row, n in zip(rows, lengths):
        row['policy'] = payload['policy'][offset:offset + n]
        offset += n
    return rows, record


def carry(checkpoint, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a fresh carried-replay output')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    seed, run = saved['run_configuration']['seed'], str(Path(checkpoint).resolve().parent)
    carried, sources = [], []
    for path in saved['replay_files']:
        rows, record = source_rows(path)
        kept = [r for r in rows if r.get('data_source') != 'endgame']
        for row in kept:
            # Rows this run itself carried keep the seed and source they were recorded under.
            row.update(source_admitted_round=row.get('admitted_round'), admitted_round=0,
                       resolver_seed=row.get('resolver_seed', seed), carried_from=row.get('carried_from', run))
        carried += kept
        sources.append(dict(path=str(path), sha256=record['sha256'], schema=record['schema'], rows=len(rows),
                            carried=len(kept)))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_rows(output, carried)
    provenance = dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=digest(checkpoint),
                      iteration=saved.get('iteration'), resolver_seed=seed, sources=sources, rows=len(carried),
                      policy_rows=sum(bool(len(r['policy'])) for r in carried),
                      value_rows=sum(r['value'] is not None for r in carried),
                      dropped='curriculum rows (data_source endgame)',
                      created_at_utc=datetime.now(timezone.utc).isoformat())
    Path(str(output) + '.provenance.json').write_text(json.dumps(provenance, indent=1) + '\n')
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Checkpoint whose replay window is carried')
    p.add_argument('--output', required=True, help='Fresh shard path (e.g. runs/<run>/carried/replay.rows.pt)')
    args = p.parse_args()
    result = carry(args.checkpoint, args.output)
    print(json.dumps({k: result[k] for k in ('rows', 'policy_rows', 'value_rows', 'resolver_seed', 'iteration')}))


if __name__ == '__main__':
    main()
