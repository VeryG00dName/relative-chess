#!/usr/bin/env python3
"""Equal-time match against Apeiron: both sides get the same seconds per move, no depth or visit limit. Evaluation only.

Our clock runs from the request until the move, tree reuse included; no side thinks on the opponent's time. One game after
another: with two at once Apeiron 8.3 searched 26% fewer nodes a second while our search ran, ours stayed the same (-2%;
runs/clock-match-20261224/side-by-side). Between moves the match waits, on nobody's clock, while the training loop works or
someone plays on the website. Finished games are kept: the same command continues a stopped match.
    eval_clock_match.py --checkpoint MODEL --output DIR [--seconds 1] [--openings 21] [--apeiron eval/apeiron-v8.3-threads.json]
Pause: touch DIR/PAUSE, remove it to go on. Stop: touch DIR/STOP (at once; the unfinished game is played again later)."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
import time

import torch

import eval_native
from eval_apeiron import Apeiron, move_token, parse_move, position_to_icn, sha256
from eval_compile_match import match_summary, verify_report
from eval_native import NativePool
from gpu_cuda_graph import GraphEvaluator
from gpu_model import RelativeTransformer
from gpu_rules import RULES_VERSION
from gpu_schema import RESOLVER_VERSION, SCHEMA
from provenance import provenance
from study import Engine, binary_path, write

SUITE = str(Path(__file__).resolve().parents[1] / 'eval/match-openings-v1.json')
SEED, MOVES_LEFT = 291019, dict(slope=.002, max=.05, threshold=.75)


def busy(a):
    """Why the machine is not free for a fair move, or None."""
    if (a.output / 'PAUSE').exists():
        return 'asked'
    try:
        health = json.loads(a.training_health.read_text())
        if health['phase'] in ('training', 'reviewing') and Path(f"/proc/{health['pid']}").exists():
            return 'training'
    except (OSError, ValueError, KeyError):
        pass  # no training loop
    try:
        if time.time() - a.website_log.stat().st_mtime < 60:
            return 'website'
    except OSError:
        pass
    return None


class Stopped(Exception):
    pass


def wait_until_free(a):
    begin = time.time()
    while (why := busy(a)) and not (a.output / 'STOP').exists():
        a.paused[why] = a.paused.get(why, 0) + 2
        time.sleep(2)
    if time.time() - begin > 1:
        print(json.dumps(dict(at=datetime.now().strftime('%H:%M:%S'), waited_seconds=round(time.time() - begin))), flush=True)
    if (a.output / 'STOP').exists():
        raise Stopped


def pool_for(position, evaluator, threads):
    return NativePool([position], SEED, evaluator, max_batch=64, search_threads=threads, private_pool=True, draw_score=-.1,
                      twofold_draw=True, moves_left=MOVES_LEFT)


def our_move(pool, a, gpu):
    with gpu:
        begin = time.perf_counter()
        r = pool.search([True], 1 << 20, leaves=a.leaves, visit_budget='new', ahead=True, deadline=begin + a.seconds)[0]
        used = time.perf_counter() - begin
    return dict(player='relative', model_key='candidate', move=r['mv'], wall_seconds=used, root_visits=r['root_visits'],
                retained_visits=r['retained_visits'], search=dict(r['search'], new_simulations=r['root_visits'] - r['retained_visits']))


def play(case, color, a, evaluator, engine, opponent, gpu):
    position, prefix = case['position'], case.get('moves', [])
    base_icn = position_to_icn(position)
    for m in prefix:
        position = engine.request('play', position=position, mv=m)['position']
    game = dict(case=case['name'], relative_color=color, initial_position=position, base_position=case['position'], base_icn=base_icn,
                prefix=prefix, outcome='capped', termination='ply_limit', moves=[])
    status, pool = engine.request('moves', position=position)['status'], pool_for(position, evaluator, a.threads)
    try:
        while status['state'] == 'playing' and len(game['moves']) < a.plies:
            wait_until_free(a)
            if position['turn'] == color:
                detail = our_move(pool, a, gpu)
            else:
                history = prefix + [m['move'] for m in game['moves']]
                begin = time.perf_counter()
                answer = opponent.request(base_icn + (' ' + '|'.join(map(move_token, history)) if history else ''),
                                          round(1000 * a.seconds), SEED + len(game['moves']), 8)
                if answer['bestmove'] is None:
                    raise ValueError('Apeiron returned no move in a position our rules consider ongoing')
                detail = dict(player='apeiron', move=parse_move(answer['bestmove']), wall_seconds=time.perf_counter() - begin,
                              reported_elapsed_ms=answer.get('elapsed_ms'), reported_depth=answer.get('depth'))
            after = engine.request('play', position=position, mv=detail['move'])
            pool.accept([dict(before=position, mv=detail['move'], after=after['position'])], True)
            game['moves'].append(detail)
            position, status = after['position'], after['status']
            write(a.output / 'live.json', dict(at=datetime.now().strftime('%H:%M:%S'), case=case['name'], our_color=color, half_moves=len(game['moves']),
                                               pieces=len(position['pieces'])))
    finally:
        pool.close()
    if status['state'] != 'playing':
        game['termination'] = status['reason']
        game['outcome'] = 'draws' if status['winner'] is None else 'wins' if status['winner'] == color else 'losses'
    return dict(game, plies=len(game['moves']), final_position=position)


def speed(games):
    out = {}
    for side in ('relative', 'apeiron'):
        moves = [m for g in games for m in g['moves'] if m['player'] == side]
        if moves:
            clock = sorted(m['wall_seconds'] for m in moves)
            out[side] = dict(moves=len(moves), mean_seconds=sum(clock) / len(clock), longest_seconds=clock[-1])
            if side == 'relative':
                new = sorted(m['search']['new_simulations'] for m in moves)
                out[side].update(median_new_visits=new[len(new) // 2], lowest_tenth_new_visits=new[len(new) // 10])
            else:
                depth = sorted(m['reported_depth'] for m in moves if m['reported_depth'])  # not in every build's answers
                out[side].update(median_depth=depth[len(depth) // 2] if depth else None)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--apeiron', type=Path, default=Path(__file__).resolve().parents[1] / 'eval/apeiron-v8.3-threads.json')
    p.add_argument('--suite', default=SUITE)
    p.add_argument('--seconds', type=float, default=1.)
    p.add_argument('--openings', type=int, default=21)
    p.add_argument('--leaves', type=int, default=16)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--games-at-once', type=int, default=1)
    p.add_argument('--plies', type=int, default=768)
    p.add_argument('--training-health', type=Path, default=Path('runs/self-training/health.json'))
    p.add_argument('--website-log', type=Path, default=Path('runs/website/engine-server.log'))
    a = p.parse_args()
    a.paused = {}
    eval_native.POLICY_CELLS = 1 << 18
    torch.set_num_threads(2)
    manifest = json.loads(a.apeiron.read_text())
    opponent = str(Path(manifest['target_directory']) / 'release/sprt')
    source = json.loads(Path(a.suite).read_text())['cases']
    cases = [source[round(i * (len(source) - 1) / max(1, a.openings - 1))] for i in range(a.openings)]
    config = dict(checkpoint=str(Path(a.checkpoint).resolve()), seconds_per_move=a.seconds, visit_budget='time', visits=None, tree_reuse=True, search='puct',
                  leaves_per_wave=a.leaves, waves_in_flight=2, search_threads=a.threads, games_at_once=a.games_at_once, openings=a.openings,
                  plies=a.plies, suite=a.suite, seed=SEED, draw_score=-.1, twofold_draw=True, moves_left=MOVES_LEFT, moves_left_bonus_applied=True,
                  binary=binary_path(), opponent=opponent, opponent_version=manifest['upstream_version'], opponent_threads=manifest.get('threads', 1), opponent_strength=8,
                  opponent_depth=None, opponent_ms=round(1000 * a.seconds))
    path, digest = a.output / 'report.json', sha256(config['checkpoint'])
    if path.exists():
        report = json.loads(path.read_text())
        if (report['configuration'], report['checkpoint_sha256_before']) != (config, digest):
            raise SystemExit('The folder holds a match with other settings')
        if report['state'] == 'completed':
            raise SystemExit('This match is complete')
    else:
        a.output.mkdir(parents=True, exist_ok=True)  # it exists after a stop during the first game
        report = dict(purpose='evaluation_only', state='running', configuration=config, rules_version=RULES_VERSION, tensor_schema=SCHEMA,
                      resolver_version=RESOLVER_VERSION, requested_games=2 * len(cases), games=[], checkpoint_unchanged=True, wall_seconds=0.,
                      checkpoint_sha256_before=digest, checkpoint_hashes={config['checkpoint']: digest}, opponent_sha256=sha256(opponent),
                      opponent={k: manifest[k] for k in ('name', 'repository', 'commit', 'upstream_version', 'license')},
                      started_at_utc=datetime.now(timezone.utc).isoformat(), provenance=provenance(binary_path()))
    model, _ = RelativeTransformer.load(a.checkpoint, 'cuda', weights='ema')
    evaluator = GraphEvaluator(model.eval(), max_cache_bytes=1 << 30, pinned_bytes=64 << 20, policy_graphs=True, pipelined=True, pinned_slots=3)
    evaluator.reads_moves = True  # every leaf's moves are scored at once: about five times the visits per second for one game
    warm = Engine(binary_path())  # record the common graph shapes before any clock counts
    for case in cases:
        position = case['position']
        for m in case.get('moves', []):
            position = warm.request('play', position=position, mv=m)['position']
        pool = pool_for(position, evaluator, a.threads)
        our_move(pool, argparse.Namespace(seconds=.4, leaves=a.leaves), threading.Lock())
        pool.close()
    warm.close()
    done, todo = {(g['case'], g['relative_color']) for g in report['games']}, queue.Queue()
    for case in cases:
        for color in ('white', 'black'):
            if (case['name'], color) not in done:
                todo.put((case, color))
    gpu, lock, failures, start, before = threading.Lock(), threading.Lock(), [], time.time(), report['wall_seconds']

    def lane(number):
        engine = Engine(binary_path())
        try:
            while not failures and not (a.output / 'STOP').exists():
                try:
                    case, color = todo.get_nowait()
                except queue.Empty:
                    return
                rival = Apeiron(opponent, a.output / f"{case['name']}-{color}.log", threads=manifest.get('threads', 1))
                try:
                    game = play(case, color, a, evaluator, engine, rival, gpu)
                finally:
                    rival.close()
                with lock:
                    report['games'].append(game)
                    report.update(summary=match_summary(report['games'], report['requested_games']), speed=speed(report['games']), paused_seconds_this_start=a.paused,
                                  wall_seconds=before + time.time() - start)
                    write(path, report)
                    s = report['summary']
                    print(json.dumps(dict(at=datetime.now().strftime('%H:%M:%S'), case=game['case'], color=color, outcome=game['outcome'], plies=game['plies'],
                                          reason=game['termination'], total=f"{s['wins']}W {s['draws']}D {s['losses']}L {s['capped']} capped",
                                          speed=report['speed'])), flush=True)
        except Stopped:
            return
        except BaseException as error:
            failures.append(error)
            raise
        finally:
            engine.close()

    lanes = [threading.Thread(target=lane, args=(i,)) for i in range(a.games_at_once)]
    for t in lanes: t.start()
    for t in lanes: t.join()
    if failures:
        raise SystemExit(f'Stopped by an error, finished games are kept: {failures[0]!r}')
    if len(report['games']) < report['requested_games']:
        raise SystemExit('Stopped; the same command continues')
    report.update(state='completed', checkpoint_sha256_after=sha256(config['checkpoint']), finished_at_utc=datetime.now(timezone.utc).isoformat())
    write(path, report)
    verify_report(path, a.output / 'verified.json')
    print(json.dumps(dict(verified=json.loads((a.output / 'verified.json').read_text())['passed'], summary=report['summary'], speed=report['speed'])), flush=True)


if __name__ == '__main__':
    main()
