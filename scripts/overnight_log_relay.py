#!/usr/bin/env python3
"""Mirror guarded workers' real output to the existing watchdog's log path.

This CPU-only helper neither launches nor signals workers and never invents
heartbeats. The guard keeps its original worker.log; controller logs receive
the same bytes so their existing inactivity check observes actual progress.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import os
import time


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def identity(pid):
    try:
        fields = Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except OSError:
        return None


def relay_once(run, guards, offsets):
    run, guards = Path(run).resolve(), Path(guards).resolve()
    controller = read(run / 'state.json')
    pid = controller.get('child_pid')
    if not isinstance(pid, int) or not controller.get('log'):
        return None
    target = Path(controller['log']).resolve()
    if not target.is_relative_to(run) or target.suffix != '.log':
        raise ValueError('Controller log must be inside the owned run')
    candidates = [p for p in guards.glob(f'*-{pid}/state.json') if read(p).get('guard_pid') == pid]
    if len(candidates) > 1:
        raise ValueError('Ambiguous worker guard identity')
    if not candidates:
        return None
    source = candidates[0].parent / 'worker.log'
    if not source.exists():
        return None
    key = str(source)
    record = offsets.get(key, dict(offset=0, target=str(target)))
    if record['target'] != str(target) or source.stat().st_size < record['offset']:
        raise ValueError('Worker log mapping changed or evidence was truncated')
    with source.open('rb') as stream:
        stream.seek(record['offset'])
        chunk = stream.read(1024 * 1024)
    if chunk:
        with target.open('ab', buffering=0) as stream:
            stream.write(chunk)
        record = dict(offset=record['offset'] + len(chunk), target=str(target))
        offsets[key] = record
    return dict(source=key, target=str(target), bytes_copied=len(chunk), total_bytes=record['offset'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--guards', required=True)
    p.add_argument('--output', required=True, help='Fresh helper evidence directory')
    p.add_argument('--watcher-pid', required=True, type=int)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir()  # Fresh evidence; duplicate relays must not append twice.
    with (out / 'relay.lock').open('x') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watcher = identity(args.watcher_pid)
        if watcher is None:
            raise SystemExit('Owned watcher has already exited')
        offsets = {}
        state = dict(pid=os.getpid(), run=str(Path(args.run).resolve()), watcher_pid=args.watcher_pid,
                     watcher_identity=watcher, phase='relaying', offsets=offsets)
        while True:
            state['last_copy'] = relay_once(args.run, args.guards, offsets)
            done = identity(args.watcher_pid) != watcher
            state.update(phase='completed' if done else 'relaying',
                         updated_at_utc=datetime.now(timezone.utc).isoformat())
            temporary = out / 'state.tmp'
            temporary.write_text(json.dumps(state, indent=2) + '\n')
            temporary.replace(out / 'state.json')
            if done:
                return
            time.sleep(1)


if __name__ == '__main__':
    main()
