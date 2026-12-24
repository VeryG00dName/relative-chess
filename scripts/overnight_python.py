#!/usr/bin/env python3
"""Route the existing training watchdog's GPU workers through the memory guard.

Controllers remain unchanged. Each GPU worker is the guard's direct child so
the allocator ceiling is applied before loading weights or making CUDA graphs.
"""
import os
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REAL_PYTHON = sys.executable
GPU_SCRIPTS = {'gpu_train.py', 'gpu_league_eval.py'}
CONTROLLERS = {'gpu_training_watch.py', 'gpu_league_run.py'}


def stop_before_training(arguments):
    """Honor a review-only stop before a future trainer can initialize CUDA."""
    if not arguments or Path(arguments[0]).name != 'gpu_train.py' or '--reconcile-only' in arguments:
        return False
    if '--output' not in arguments:
        return False
    run = Path(arguments[arguments.index('--output') + 1]).resolve().parent
    if not (run / 'STOP_AFTER_REVIEW').exists():
        return False
    try:
        with (run / 'STOP').open('x') as stream:
            stream.write('User requested stopping after this checkpoint review; further training blocked.\n')
    except FileExistsError:
        pass
    print(json.dumps(dict(phase='training_blocked_after_review', run=str(run))), flush=True)
    return True


def route(arguments, guard_root, token=None):
    """Return a guard command only for GPU entrypoints, not reconciliation."""
    script = Path(arguments[0]).name
    if script not in GPU_SCRIPTS or '--reconcile-only' in arguments:
        return None
    token = token or f'{time.time_ns()}-{os.getpid()}'
    return [REAL_PYTHON, str(ROOT / 'scripts/guarded_gpu.py'), '--mode', 'routine', '--output',
            str(Path(guard_root) / f'{script[:-3]}-{token}'), '--', REAL_PYTHON,
            str(Path(__file__).resolve()), '--guarded-worker', *arguments]


def start_log_relay(arguments):
    """The CPU relay follows genuine worker bytes across every guard transition."""
    config_path = arguments[arguments.index('--config') + 1]
    config = json.loads(Path(config_path).read_text())
    guards = Path(os.environ['RELATIVE_CHESS_OVERNIGHT_GUARDS']).resolve()
    guards.mkdir(parents=True, exist_ok=True)
    output = guards / f'log-relay-{time.time_ns()}-{os.getpid()}'
    with output.with_suffix('.log').open('x') as log:
        return subprocess.Popen([REAL_PYTHON, str(ROOT / 'scripts/overnight_log_relay.py'),
            '--run', str(Path(config['output']).resolve()), '--guards', str(guards),
            '--output', str(output), '--watcher-pid', str(os.getpid())],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def main():
    arguments = sys.argv[1:]
    if not arguments:
        raise SystemExit('An existing project Python entrypoint is required')
    worker = arguments[0] == '--guarded-worker'
    if stop_before_training(arguments[1:] if worker else arguments):
        return
    if worker:
        arguments = arguments[1:]
        from guarded_gpu import configure_cuda_limit
        limit = configure_cuda_limit()
        print({'phase': 'overnight_cuda_limit', **limit}, flush=True)
    else:
        command = route(arguments, os.environ['RELATIVE_CHESS_OVERNIGHT_GUARDS'])
        if command:
            os.execv(REAL_PYTHON, command)
    if Path(arguments[0]).name in CONTROLLERS:
        # Their existing subprocess creation now comes through this router.
        sys.executable = str(Path(__file__).resolve())
    if Path(arguments[0]).name == 'gpu_training_watch.py':
        start_log_relay(arguments)
    sys.argv = arguments
    runpy.run_path(arguments[0], run_name='__main__')


if __name__ == '__main__':
    main()
