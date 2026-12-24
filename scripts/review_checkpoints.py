#!/usr/bin/env python3
"""Run a training config's Apeiron review on checkpoints outside any run.

For each labelled checkpoint, the exact review command a run controller would
issue (gpu_league_run.evaluation_command: main search, then every
`evaluation_extra` search, all `evaluation_levels` in one process each), run
serially, alternating checkpoints per search so a stopped job leaves matched
results. Each finished level is checked as the controller checks it: complete
verified games of the actual suite, the same checkpoint unchanged, budget and
opponent as configured. Writes <output>/summary.json. One guarded GPU job at a
time; a STOP file in the output directory ends it before the next job.
Evaluation only: nothing here trains or feeds openings, games or scores anywhere.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_league_run import (evaluation_command, evaluation_plies, evaluation_visits, validate_evaluation_games)

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(directory, checkpoint, level, visits, plies, milliseconds):
    verified = json.loads((directory / 'summary.json').read_text())
    report = json.loads((directory / 'report.json').read_text())
    validate_evaluation_games(verified, report)
    c = report['configuration']
    if (Path(c['checkpoint']).resolve() != Path(checkpoint).resolve() or c['level'] != level
            or not report['checkpoint_unchanged'] or report['checkpoint_sha256_after'] != sha256(checkpoint)
            or (c['visits'], c['plies'], c['opponent_ms']) != (visits, plies, milliseconds)):
        raise SystemExit(f'{directory}: report does not match the requested review')
    return dict(verified['summary'], games=verified['games'], opponent_depth=c.get('opponent_depth'),
                suite=c['suite'], directory=str(directory))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, help='Training config whose review settings are used')
    p.add_argument('--checkpoint', nargs=2, action='append', required=True, metavar=('LABEL', 'PATH'))
    p.add_argument('--output', required=True, help='Fresh directory')
    p.add_argument('--guard-shared-gib', type=float, default=2.5)
    args = p.parse_args()
    os.chdir(ROOT)
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    levels = config['evaluation_levels']
    searches = [None, *config.get('evaluation_extra', [])]
    plies, milliseconds = evaluation_plies(config), config['evaluation_opponent']['milliseconds']
    summary = dict(purpose='evaluation_only', config=args.config, config_sha256=sha256(args.config),
                   opponent=config['evaluation_opponent'], levels=levels,
                   checkpoints={label: dict(path=path, sha256=sha256(path)) for label, path in args.checkpoint},
                   started_at_utc=datetime.now(timezone.utc).isoformat(), results=[])
    write = lambda: (output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    write()
    for extra in searches:
        name = f"{extra['search']}{extra['visits']}" if extra else f'puct{evaluation_visits(config)}'
        visits = extra['visits'] if extra else evaluation_visits(config)
        for label, path in args.checkpoint:
            if (output / 'STOP').exists():
                summary['stopped_by_marker'] = True
                write()
                return
            directories = {level: output / f'{label}-level{level}-{name}' for level in levels}
            command = evaluation_command(config, path, directories, extra)
            guard = [sys.executable, 'scripts/guarded_gpu.py', '--mode', 'routine', '--max-shared-gib',
                     str(args.guard_shared_gib), '--output', str(output / f'guard-{label}-{name}'), '--']
            with (output / f'{label}-{name}.log').open('w') as log:
                code = subprocess.call(guard + command, stdout=log, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                                RAYON_NUM_THREADS='1', APEIRON_THREADS='1', PYTHONUNBUFFERED='1'))
            if code:
                summary['results'].append(dict(label=label, search=name, failed=code, log=f'{label}-{name}.log'))
                write()
                raise SystemExit(f'{label} {name} failed ({code})')
            for level, directory in directories.items():
                summary['results'].append(dict(label=label, search=name, level=level,
                                               **check(directory, path, level, visits, plies, milliseconds)))
            write()
    summary['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    write()


if __name__ == '__main__':
    main()
