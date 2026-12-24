#!/usr/bin/env python3
"""Self-play training counted in games: the TPU plays, this trains.

  loop.py --run runs/<run> --student model.pt --teacher teacher.pt --store runs/games-20261222 [--new-games 300] [--window 6000]

A round starts when --new-games finished games have arrived that no round has used; it takes the oldest, up to --most-games. Games in the
store when the run begins count as used, or those listed in RUN/before.json when that was written first. In order:
1. both models are scored on those games BEFORE training on them (scores.jsonl): the honest test of result prediction, every round;
   the same score on games already in the window shows how much is memorised;
2. the games join the window: the newest --window games, whatever their length;
3. (new games) x --updates-per-game updates, or fewer with --position-uses, on positions drawn from the whole window; the result target takes few positions a step,
   so one game's result is used about (--updates-per-game x --results) times over its life in the window;
4. training/model-NNNN.pt is written, which can be sent to a machine that plays the games.
Every --review-every rounds the usual match against Apeiron runs (evaluation only). Touch STOP in the run to end after the
current step; starting the same command again goes on from the last committed round. The first number is --first-round, above
every older run's, since the link sends the highest."""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import torch

import corpus_training
import ready
from game_store import GameStore
from gpu_model import EMA
from gpu_training_options import learning_rate, make_optimizer
import collect
import train as scratch


def segments(store):
    """Finished segments, oldest first (time of the source file)."""
    found = []
    for folder in store.iterdir():
        if (folder / 'meta.json').exists() and not folder.name.startswith('.'):
            meta = json.loads((folder / 'meta.json').read_text())
            found.append((os.path.getmtime(meta['source']['path']), folder.name, meta['games'], meta['rows']))
    return sorted(found)


def choose_window(found, fresh, games):
    """Names of the newest segments holding at least `games` games; every fresh one is in it."""
    names, total = [], 0
    for _, name, count, _ in reversed(found):
        if total >= games and name not in fresh:
            continue
        names.append(name)
        total += count
    return names[::-1]


def take(found, used, most):
    """The segments of the next round: the oldest unused ones, until they hold `most` games (0: all); and what the window may hold."""
    fresh, games = [], 0
    for _, name, count, _ in found:
        if name not in used and not (most and games >= most):
            fresh.append(name)
            games += count
    known = set(fresh) | set(used)
    return fresh, games, [x for x in found if x[1] in known]


class Arrivals:
    """Turns arriving sets of games into segments beside the training, in its own processes."""

    def __init__(self, store, workers):
        self.store, self.jobs = store, {}
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))

    def look(self):
        for name, job in list(self.jobs.items()):
            if job.done():
                job.result()  # a bad file stops the run
                del self.jobs[name]
        for name, shard, seed, mirror in collect.sources(True):
            if name.startswith('tpu-') and name not in self.jobs and not (self.store / name).exists():
                self.jobs[name] = self.pool.submit(collect.one, (self.store, name, shard, seed, mirror))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--student', type=Path, required=True)
    p.add_argument('--teacher', type=Path)
    p.add_argument('--first-round', type=int, default=1001)
    p.add_argument('--rounds', type=int, default=1000)
    p.add_argument('--new-games', type=int, default=300)
    p.add_argument('--most-games', type=int, default=600, help='In one round, so that waiting games do not hold up new models (0: all)')
    p.add_argument('--window', type=int, default=6000, help='games')
    p.add_argument('--updates-per-game', type=float, default=.32)
    p.add_argument('--position-uses', type=float, default=3.7, help='At most this often a position is used for its moves: fewer '
                   'updates when many moves of a game were quick searches, which are not recorded')
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--results', type=int, default=256)
    p.add_argument('--game-power', type=float, default=.5)
    p.add_argument('--searched-share', type=float, default=.5)
    p.add_argument('--mirror', type=float, default=.5)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--teacher-lr', type=float, default=7e-5)
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--ema', type=float, default=.99)
    p.add_argument('--label-moves', type=float, default=.5)
    p.add_argument('--label-results', type=float, default=.5)
    p.add_argument('--micro', type=int, default=128)
    p.add_argument('--teacher-micro', type=int, default=16)
    p.add_argument('--teacher-moves', type=float, default=1., help='The teacher learns moves from this part of each batch, results from all')
    p.add_argument('--teacher-work', type=float, default=0, help='Micro-batches by size (ready.split): most token pairs; 0: --teacher-micro rows')
    p.add_argument('--teacher-label-work', type=float, default=6e7, help='The same for its answers')
    p.add_argument('--teacher-fixed', type=float, default=4e6, help='Fixed cost of a micro-batch, in token pairs')
    p.add_argument('--teacher-linear', type=float, default=300., help='Cost of a token, in token pairs')
    p.add_argument('--teacher-label-micro', type=int, default=32)
    p.add_argument('--check-games', type=int, default=400)
    p.add_argument('--check-per-game', type=int, default=4)
    p.add_argument('--keep-teachers', type=int, default=10, help='Every Nth round')
    p.add_argument('--review-every', type=int, default=0, help='0: none')
    p.add_argument('--review-config', type=Path, default=scratch.RUNS / 'rebuild-v8-tpu-games/config.json')
    p.add_argument('--minimum-free-gib', type=float, default=20)
    p.add_argument('--seed', type=int, default=20261223)
    p.add_argument('--threads', type=int, default=3, help='Of each worker')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--convert-workers', type=int, default=2)
    p.add_argument('--poll', type=float, default=10)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--cuda-gib', type=float, default=20, help='Above this it fails instead of spilling into shared memory')
    a = p.parse_args()
    device, amp, training = a.device, a.device == 'cuda', a.run / 'training'
    training.mkdir(parents=True, exist_ok=True)
    rounds_file = a.run / 'rounds.json'
    state = torch.load(a.run / 'state.pt', map_location='cpu', weights_only=True) if (a.run / 'state.pt').exists() else None
    rounds = json.loads(state['rounds']) if state else []  # state.pt is the truth; rounds.json and the model follow from it
    torch.manual_seed(a.seed)
    if amp:
        torch.cuda.set_per_process_memory_fraction(min(1., a.cuda_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        torch.set_float32_matmul_precision('high')
    torch.set_num_threads(4)
    say = lambda **entry: print(json.dumps(dict(at=time.strftime('%H:%M:%S'), **entry)), flush=True)
    stop = lambda: (a.run / 'STOP').exists()

    def health(phase, **more):
        temporary = a.run / '.health.tmp'
        temporary.write_text(json.dumps(dict(phase=phase, at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), pid=os.getpid(),
                                             last_round=rounds[-1]['round'] if rounds else None, **more), indent=1) + '\n')
        os.replace(temporary, a.run / 'health.json')

    workers = ready.Ready(a.workers)
    arrivals = Arrivals(a.store, a.convert_workers)
    student = scratch.fresh('student', device)
    begin = state['student'] if state else torch.load(a.student, map_location='cpu', weights_only=True)
    student.load_state_dict(begin['model'] if state else begin['ema']['model'])  # a new run starts from the averaged weights
    ema = EMA(student, a.ema, begin['ema'] if state else None, warmup=False)
    optimizer = make_optimizer(student, a.lr, begin['optimizer'] if state else None, True)
    teacher = None
    if a.teacher:
        kept = state['teacher'] if state else None
        if kept is None:
            saved = torch.load(a.teacher, map_location='cpu', weights_only=True)
            kept = dict(model=saved['ema']['model'], ema=dict(saved['ema'], warmup=False), optimizer=None, updates_done=0)
        teacher = scratch.Teacher(a, device, kept)
    done = state['updates_done'] if state else 0
    if not (a.run / 'start.json').exists():
        (a.run / 'start.json').write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, indent=1) + '\n')
    encode = lambda rows, full: corpus_training.encode(rows, full, 8, lines=True)

    def scores(names, seed):
        part = GameStore(a.store, names)
        rows = encode([part.row(i) for i in part.sample(a.check_per_game, seed, a.check_games)], True)
        found = dict(student=scratch.check(ema.model, rows, device, a.micro)[0], games=len({r['episode_id'] for r in rows}))
        if teacher is not None:
            found['teacher'] = scratch.check(teacher.label_model, rows, device, a.teacher_label_micro)[0]
        return found

    def publish():
        """The last round's record, and its model for the link (whole files only)."""
        entry = rounds[-1]
        (a.run / '.rounds.tmp').write_text(json.dumps(rounds, indent=1) + '\n')
        os.replace(a.run / '.rounds.tmp', rounds_file)
        student.save(training / f"model-{entry['round']:04}.pt", ema=ema.state(), iteration=entry['round'], updates_done=done,
                     round_record=entry)

    if rounds and not (training / f"model-{rounds[-1]['round']:04}.pt").exists():
        publish()  # stopped between the state and the model
    baseline = {n for r in rounds for n in r['new_segments']}
    number = rounds[-1]['round'] + 1 if rounds else a.first_round
    known = set(json.loads((a.run / 'before.json').read_text())) if (a.run / 'before.json').exists() else None
    if known is None:  # games that were there before the run: they fill the window, but no round starts because of them
        known = {name for _, name, _, _ in segments(a.store)}
        (a.run / 'before.json').write_text(json.dumps(sorted(known)) + '\n')
    try:
        while number < a.first_round + a.rounds and not stop():
            if os.statvfs(a.run).f_bavail * os.statvfs(a.run).f_frsize < a.minimum_free_gib * 2 ** 30:
                health('disk_full')
                say(phase='disk_full')
                return 1
            waited = time.time()
            while not stop():
                arrivals.look()
                fresh, games, found = take(segments(a.store), known | baseline, a.most_games)
                health('waiting' if games < a.new_games else 'training', round=number, new_games=games)
                if games >= a.new_games:
                    break
                time.sleep(a.poll)
            if stop():
                break
            waited, tick = time.time() - waited, time.time()
            window = [n for n in choose_window(found, set(fresh), a.window)]
            older = [n for n in window if n not in set(fresh)]
            unseen, trained = scores(fresh, number), scores([n for n in older if n in baseline] or older, number)
            play = GameStore(a.store, window)
            recorded = len(GameStore(a.store, fresh).policy_rows)
            updates = max(1, round(min(games * a.updates_per_game, recorded * a.position_uses / a.batch)))

            losses = []
            steps = workers.updates((a.store, window), 0, updates, scratch.sampling(a, teacher, a.seed + number), device)
            for k, tree in enumerate(steps):
                line = {}
                if teacher is not None:
                    line['teacher'] = teacher.learn(tree, amp)
                    ready.label(teacher.label_model, tree, 'labels', teacher.label_groups, amp, a.label_moves, a.label_results)
                line['student'] = ready.update(student, ema, optimizer, learning_rate(done, a.lr, a.lr, a.warmup, 0), tree, 'student',
                                               scratch.student_groups(a), amp)
                del tree
                done += 1
                losses.append(line)
                if k % 10 == 9:
                    health('training', round=number, update=k + 1, updates=updates)
                if stop():
                    steps.close()
                    raise KeyboardInterrupt  # nothing of this round is kept; its games come again
            kept = dict(round=number, updates_done=done,
                        student=dict(model=student.state_dict(), ema=ema.state(), optimizer=optimizer.state_dict()))
            if teacher is not None:
                kept['teacher'] = dict(model=teacher.model.state_dict(), ema=teacher.ema.state(),
                                       optimizer=teacher.optimizer.state_dict(), updates_done=teacher.updates_done)
                if number % a.keep_teachers == 0:
                    teacher.model.save(training / f'teacher-{number:04}.pt', ema=teacher.ema.state(), updates_done=done)
            mean = lambda kind, key: float(np.mean([x[kind][key] for x in losses]))
            entry = dict(round=number, new_games=games, new_positions=recorded, new_segments=fresh, window_games=play.games, window_rows=len(play),
                         updates=updates, waited=round(waited), seconds=round(time.time() - tick), unseen=unseen, trained=trained,
                         loss={kind: {k: round(mean(kind, k), 4) for k in ('policy', 'value', 'gradient_norm')} for kind in losses[0]})
            rounds.append(entry)
            kept['rounds'] = json.dumps(rounds)
            torch.save(kept, a.run / '.state.tmp')
            os.replace(a.run / '.state.tmp', a.run / 'state.pt')  # from here on the round counts
            publish()
            baseline.update(fresh)
            brief = lambda s: {kind: {k: round(s[kind][k], 3) for k in ('moves', 'results')} for kind in s if kind != 'games'}
            say(round=number, new_games=games, window=play.games, updates=updates, waited=entry['waited'], seconds=entry['seconds'],
                unseen=brief(unseen), trained=brief(trained))
            if a.review_every and (number - a.first_round + 1) % a.review_every == 0 and not stop():
                health('reviewing', round=number)
                if amp:
                    torch.cuda.empty_cache()
                command = [sys.executable, 'scripts/review_checkpoints.py', '--config', str(a.review_config), '--checkpoint', f'r{number}',
                           str(training / f'model-{number:04}.pt'), '--output', str(a.run / f'review-{number:04}')]
                with (a.run / f'review-{number:04}.log').open('w') as log:
                    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
                say(phase='review', round=number, returncode=code)  # a failed review does not stop training
            number += 1
        health('stopped' if stop() else 'completed')
    except KeyboardInterrupt:
        health('stopped')
    finally:
        arrivals.pool.shutdown(cancel_futures=True)
        workers.close()
    say(phase='ended', last_round=rounds[-1]['round'] if rounds else None)
    return 0


if __name__ == '__main__':
    sys.exit(main())
