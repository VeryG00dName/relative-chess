#!/usr/bin/env python3
"""Freeze committed self-play replay of several runs into one checksummed corpus.

For training new networks from data instead of from weights. Only shards of
committed rounds (their checkpoint exists) are read, after their checksums are
verified, and they must share the current rules, resolver and replay format;
their tensor schema may differ, because rows hold positions and targets that
training re-encodes. Every row keeps the resolver seed it was recorded under.
Curriculum rows keep their search policies but, as in v3k, a value label only
from a certified proof or an exact terminal verdict. Whole episodes go to the
train or held-out split by a salted hash of their episode id. Sources are only
read; the output directory must be new.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from carry_replay import source_rows
from endgame_curriculum import withhold_unproved_values
from gpu_replay_store import FORMAT, save_rows
from gpu_rules import RULES_VERSION
from gpu_schema import RESOLVER_VERSION

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ('rebuild-v3f-sweep-20261026', 'rebuild-v3g-20261027', 'rebuild-v3h-distance-20261027',
                'rebuild-v3i-random-knights-20261028', 'rebuild-v3j-proved-knights-20261028',
                'rebuild-v3k-certified-knights-20261028', 'rebuild-v3l-carried-replay-20261028')


def split_of(episode, salt, fraction):
    """'heldout' for a salted-hash fraction of episodes, else 'train'."""
    bucket = int.from_bytes(hashlib.sha256(f'{salt}:{episode}'.encode()).digest()[:8], 'big') / 2**64
    return 'heldout' if bucket < fraction else 'train'


def committed_shards(run):
    """(resolver seed, [(round, shard)]) for the rounds whose checkpoint was written."""
    training = Path(run) / 'training'
    rounds = json.loads((training / 'report.json').read_text())['rounds']
    numbers = [e['iteration'] for e in rounds]
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError(f'{run}: report rounds are not 1..{len(numbers)}')
    shards = []
    for entry in rounds:
        if not Path(entry['checkpoint']).is_file():
            raise ValueError(f'{run}: round {entry["iteration"]} has no checkpoint')
        shards.append((entry['iteration'], Path(entry['replay'])))
    saved = torch.load(rounds[-1]['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    return saved['run_configuration']['seed'], shards


def counts(rows):
    return dict(rows=len(rows), policy_rows=sum(bool(len(r['policy'])) for r in rows),
                value_rows=sum(r['value'] is not None for r in rows),
                endgame_rows=sum(r.get('data_source') == 'endgame' for r in rows),
                episodes=len({r['episode_id'] for r in rows}))


def build(runs, output, fraction, salt):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a fresh corpus output')
    if not 0 < fraction < 1:
        raise ValueError('Held-out fraction must be in (0, 1)')
    for split in ('train', 'heldout'):
        (output / split).mkdir(parents=True)
    seen, sources = set(), []
    totals = {s: dict(rows=0, policy_rows=0, value_rows=0, endgame_rows=0, episodes=set(), withheld=0)
              for s in ('train', 'heldout')}
    for run in runs:
        run = Path(run)
        seed, shards = committed_shards(run)
        for number, path in shards:
            rows, record = source_rows(path)
            for row in rows:
                key = (row['episode_id'], row['ply'], bool(row.get('terminal', False)))
                if key in seen:
                    raise ValueError(f'Duplicate replay row {key}')
                seen.add(key)
                row.setdefault('resolver_seed', seed)
                row.update(source_run=run.name, source_round=number)
            withheld = withhold_unproved_values(rows)
            parts = {'train': [], 'heldout': []}
            for row in rows:
                parts[split_of(row['episode_id'], salt, fraction)].append(row)
            source = dict(run=run.name, round=number, path=str(path.resolve()), sha256=record['sha256'],
                          schema=record['schema'], resolver_seed=seed, withheld_values=withheld)
            for split, part in parts.items():
                name = f'{run.name}--selfplay-{number:04}.rows.pt'
                if part:
                    save_rows(output / split / name, part)
                source[split] = counts(part)
                total = totals[split]
                for k, v in source[split].items():
                    if k != 'episodes':
                        total[k] += v
                total['episodes'].update(r['episode_id'] for r in part)
                total['withheld'] += sum(r.get('value_withheld') == 'unproved_curriculum' for r in part)
            sources.append(source)
    for total in totals.values():
        total['episodes'] = len(total['episodes'])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = dict(format=FORMAT, rules=RULES_VERSION, resolver=RESOLVER_VERSION, runs=[Path(r).name for r in runs],
                    split=dict(rule='sha256(salt:episode_id)[:8] / 2**64 < fraction -> heldout', salt=salt,
                               heldout_fraction=fraction),
                    curriculum_values='certified proof or terminal verdict only (withhold_unproved_values)',
                    totals=totals, sources=sources, code_commit=commit,
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', default=[f'runs/{r}' for r in DEFAULT_RUNS])
    p.add_argument('--output', required=True, help='Fresh directory (e.g. runs/corpus-<date>)')
    p.add_argument('--heldout-fraction', type=float, default=.03)
    p.add_argument('--salt', default='corpus-v1')
    args = p.parse_args()
    manifest = build(args.runs, args.output, args.heldout_fraction, args.salt)
    print(json.dumps(manifest['totals']))


if __name__ == '__main__':
    main()
