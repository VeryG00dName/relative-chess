#!/usr/bin/env python3
"""Evaluation-only paired matches against a pinned, external Apeiron process.

Run inside WSL. No optimizer, replay writer, or teacher labels are used. Unknown
outcomes at the ply cap and protocol/rule disagreements remain separate.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import select
import subprocess
import time

from study import Engine, ROOT, binary_path, write, apeiron_binary
from gpu_rules import RULES_VERSION, DEFAULT_EVAL_PLIES, require_engine_version


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def square_token(square):
    return f"{int(square['x'])},{int(square['y'])}"


def move_token(move):
    token = f"{square_token(move['from'])}>{square_token(move['to'])}"
    if move.get('promotion'):
        if move['promotion'] not in ('Q', 'R', 'B', 'N'):
            raise ValueError('Unsupported promotion')
        token += '=' + move['promotion']
    return token


def parse_move(text):
    match = re.fullmatch(r'(-?\d+),(-?\d+)\s+(-?\d+),(-?\d+)(?:\s+([qrbnQRBN]))?', text)
    if not match:
        raise ValueError(f'Unsupported opponent move: {text!r}')
    x, y, tx, ty, promotion = match.groups()
    result = {'from': {'x': str(int(x)), 'y': str(int(y))},
              'to': {'x': str(int(tx)), 'y': str(int(ty))}}
    if promotion:
        result['promotion'] = promotion.upper()
    return result


def position_to_icn(position):
    """Encode a fresh standard-piece start; subsequent moves supply both histories."""
    if position.get('history'):
        raise ValueError('Start history cannot be reconstructed from foreign hashes; use a fresh base plus moves')
    rules = position['rules']
    if rules.get('bounds') is not None or not rules['fifty_move']:
        raise ValueError('This evaluation suite requires an unbounded board and the 50-move rule')
    rights = position.get('castling', '')
    if any(c not in 'KQkq' for c in rights):
        raise ValueError('Unsupported castling rights')
    tokens = []
    for piece in position['pieces']:
        color, kind = piece['color'], piece['kind']
        if color not in ('white', 'black') or kind not in ('K', 'Q', 'R', 'B', 'N', 'P'):
            raise ValueError('Only ordinary chess pieces supported')
        x, y = int(piece['at']['x']), int(piece['at']['y'])
        back = 1 if color == 'white' else 8
        side_rights = 'KQ' if color == 'white' else 'kq'
        special = kind == 'P' and y == (2 if color == 'white' else 7)
        if kind == 'K' and (x, y) == (5, back):
            special = any(r in rights for r in side_rights)
        if kind == 'R' and y == back:
            special = ((x == 8 and side_rights[0] in rights)
                       or (x == 1 and side_rights[1] in rights))
        code = kind if color == 'white' else kind.lower()
        tokens.append(f"{code}{x},{y}{'+' if special else ''}")
    turn = {'white': 'w', 'black': 'b'}[position['turn']]
    result = (f"{turn} {int(position['halfmove'])}/100 {int(position['fullmove'])} "
              f"({int(rules['white_promotion'])};Q,R,B,N|{int(rules['black_promotion'])};Q,R,B,N) "
              + '|'.join(tokens))
    if position.get('ep'):
        result += ' ' + square_token(position['ep'])
    return result


class Apeiron:
    def __init__(self, binary, log, timeout=30., threads=1):
        self.log = open(log, 'w', encoding='utf-8')
        self.timeout = timeout
        self.process = subprocess.Popen([str(binary), 'serve'], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log, text=True, encoding='utf-8',
            env={**os.environ, 'RAYON_NUM_THREADS': str(threads), 'OMP_NUM_THREADS': '1', 'APEIRON_THREADS': str(threads)})

    def request(self, icn, milliseconds, seed, strength=8, max_depth=None):
        """One move. Levels 1-7 add Apeiron's skill limiter (sampled candidates,
        deliberate errors); level 8 is its full search. `max_depth` caps the search
        depth, `milliseconds` its time."""
        if not 1 <= strength <= 8:
            raise ValueError('Opponent strength must be 1..8')
        if max_depth is not None and not 1 <= max_depth <= 100:
            raise ValueError('Opponent depth must be 1..100')
        request = {'icn': icn, 'variant': 'Classical', 'wtime': 0, 'btime': 0,
                   'winc': 0, 'binc': 0, 'fixed_time': milliseconds, 'max_depth': max_depth,
                   'noise_amp': 0, 'seed': seed, 'strength': strength}
        self.process.stdin.write(json.dumps(request) + '\n')
        self.process.stdin.flush()
        deadline = max(self.timeout, milliseconds / 1000 * 4 + 1)
        if not select.select([self.process.stdout], [], [], deadline)[0]:
            raise TimeoutError('Opponent protocol deadline exceeded; this is not scored as a loss')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Opponent exited: {self.process.poll()}')
        result = json.loads(line)
        if result.get('panic'):
            raise RuntimeError('Opponent panic: ' + result['panic'])
        return result

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write('quit\n')
                    self.process.stdin.flush()
                    self.process.wait(timeout=3)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    self.process.kill()
                    self.process.wait(timeout=3)
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            self.log.close()


def summarize(games):
    result = {'wins': 0, 'losses': 0, 'draws': 0, 'capped': 0, 'errors': 0}
    for game in games:
        result[game['outcome']] += 1
    completed = result['wins'] + result['losses'] + result['draws']
    result['completed_games'] = completed
    result['completed_score_fraction'] = ((result['wins'] + .5 * result['draws']) / completed
                                          if completed else None)
    total = len(games)
    scored = result['wins'] + .5 * result['draws']
    unresolved = result['capped'] + result['errors']
    result['all_games_score_bounds'] = [scored / total, (scored + unresolved) / total] if total else None
    return result


def play_game(case, relative_color, engine, model, opponent_binary, output, args):
    from gpu_model import Evaluator
    from gpu_selfplay import Node, Rules, search_batch, policy_target, select_move
    from eval_tree import ModelTree
    prefix = list(case.get('moves', []))
    position = deepcopy(case['position'])
    base_icn = position_to_icn(position)
    for move in prefix:
        position = engine.request('play', position=position, mv=move)['position']
    initial = deepcopy(position)
    result = {'case': case['name'], 'relative_color': relative_color,
              'initial_position': initial, 'base_icn': base_icn, 'prefix': prefix,
              'outcome': 'capped', 'termination': 'ply_limit', 'moves': []}
    rules_type = Rules
    if getattr(args,'rules_backend','protocol') == 'native':
        from gpu_native import NativeRules
        rules_type = NativeRules
    rules = rules_type(engine, args.seed, verify_mate=args.mate_preflight)
    evaluator = Evaluator(model, device=args.device, amp=args.device == 'cuda')
    retained_tree = ModelTree('relative') if getattr(args,'tree_reuse',False) else None
    rng = random.Random(args.seed)
    opponent = Apeiron(opponent_binary, output / f"{case['name']}-{relative_color}.log")
    relative_seconds = opponent_seconds = 0.
    try:
        for ply in range(args.plies):
            # The exact play endpoint accepts legal remote squares even if they
            # are absent from our finite generated relative representatives.
            status = engine.request('moves', position=position)['status']
            if status['state'] != 'playing':
                result['termination'] = status['reason']
                result['outcome'] = ('draws' if status['winner'] is None else
                                     'wins' if status['winner'] == relative_color else 'losses')
                break
            started = time.perf_counter()
            if position['turn'] == relative_color:
                if retained_tree is not None:
                    steps = retained_tree.search(position, rules, args.visits, rng)
                    try:
                        key,items = next(steps)
                        while True:
                            assert key=='relative'
                            key,items = steps.send(evaluator(items))
                    except StopIteration as done:
                        move,stats,visits,retained = done.value
                    finally:
                        steps.close()
                else:
                    item = rules([{'position': position}])[0]
                    root = Node(item, *evaluator([item])[0])
                    stats = search_batch([root], rules, evaluator, args.visits, rng, noise=0.)
                    assert root.n == args.visits
                    index = select_move(policy_target(root), rng, 0.)
                    move = root.item['actions'][index]['mv']
                    visits,retained=root.n,0
                seconds = time.perf_counter() - started
                relative_seconds += seconds
                detail = {'player': 'relative', 'move': move, 'wall_seconds': seconds,
                          'root_visits': visits, 'retained_visits':retained, 'search': stats}
            else:
                history = prefix + [entry['move'] for entry in result['moves']]
                icn = base_icn + (' ' + '|'.join(map(move_token, history)) if history else '')
                answer = opponent.request(icn, args.opponent_ms, args.seed + ply, args.opponent_strength)
                seconds = time.perf_counter() - started
                opponent_seconds += seconds
                if answer['bestmove'] is None:
                    raise ValueError('Opponent returned no move in a position our referee considers ongoing')
                move = parse_move(answer['bestmove'])
                detail = {'player': 'apeiron', 'move': move, 'wall_seconds': seconds,
                          'reported_elapsed_ms': answer.get('elapsed_ms')}
                # Opponent scores are deliberately not persisted as targets.
            result['attempted_move'] = detail
            played = engine.request('play', position=position, mv=move)
            if retained_tree is not None:
                retained_tree.accept_move(position,move,played['position'])
            position, status = played['position'], played['status']
            result['moves'].append(detail)
            del result['attempted_move']
            if status['state'] != 'playing':
                result['termination'] = status['reason']
                result['outcome'] = ('draws' if status['winner'] is None else
                                     'wins' if status['winner'] == relative_color else 'losses')
                break
            if (ply + 1) % 16 == 0:
                print(json.dumps({'phase': 'match', 'case': case['name'],
                    'relative_color': relative_color, 'plies': ply + 1}), flush=True)
    except (ValueError, RuntimeError, TimeoutError, OSError) as error:
        result['outcome'] = 'errors'
        result['termination'] = 'evaluation_error'
        result['error_type'] = type(error).__name__
        result['error'] = str(error)
    finally:
        opponent.close()
    result.update(plies=len(result['moves']), final_position=position,
                  relative_search_seconds=relative_seconds, opponent_request_seconds=opponent_seconds,
                  additional_exact_mate_checks=rules.mate_checks,
                  additional_exact_mate_witnesses=rules.mate_witnesses,
                  tree_reuse=retained_tree.statistics() if retained_tree is not None else None,
                  additional_exact_mate_check_seconds=rules.mate_check_seconds)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--opponent', default=apeiron_binary())
    parser.add_argument('--manifest', default=str(ROOT / 'eval/apeiron.json'))
    parser.add_argument('--suite', default=str(ROOT / 'eval/apeiron-v1.json'))
    parser.add_argument('--binary', default=binary_path())
    parser.add_argument('--rules-backend', choices=('protocol','native'), default='protocol')
    parser.add_argument('--output', required=True)
    parser.add_argument('--visits', type=int, default=64)
    parser.add_argument('--tree-reuse', action=argparse.BooleanOptionalAction, default=False,
                        help='Retain exact played subtrees; use --visits 128 for the training root budget')
    parser.add_argument('--opponent-ms', type=int, default=100)
    parser.add_argument('--opponent-strength', type=int, choices=range(1,9), default=8)
    parser.add_argument('--plies', type=int, default=DEFAULT_EVAL_PLIES)
    parser.add_argument('--seed', type=int, default=291019)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--mate-preflight', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if os.name != 'posix':
        parser.error('Run inside WSL/Linux')
    if args.visits < 2 or args.opponent_ms < 1 or not 1 <= args.plies <= 512:
        parser.error('Require visits >= 2, opponent-ms >= 1, plies in 1..512')
    output = Path(args.output)
    if output.exists():
        parser.error('Choose a new output directory')
    manifest = json.loads(Path(args.manifest).read_text())
    identity = json.loads(subprocess.check_output([args.opponent, 'commit-info'], text=True))
    if identity['dirty'] or not manifest['commit'].startswith(identity['commit']) or not identity['commit']:
        parser.error('Opponent build does not match the pinned clean upstream commit')
    suite = json.loads(Path(args.suite).read_text())
    names = [case['name'] for case in suite['cases']]
    if len(set(names)) != len(names) or any(not re.fullmatch(r'[a-z0-9-]+', n) for n in names):
        parser.error('Suite case names must be unique lowercase filename-safe names')
    from gpu_model import configure, RelativeTransformer
    import torch
    configure(args.seed)
    model, saved = RelativeTransformer.load(args.checkpoint, args.device)
    model.eval()
    if not all(torch.isfinite(t).all().item() for t in model.state_dict().values()):
        raise ValueError('Checkpoint contains nonfinite weights')
    del saved
    output.mkdir(parents=True)
    report = {'configuration': vars(args), 'purpose': 'evaluation_only', 'state': 'running',
        'rules_version': RULES_VERSION,
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'requested_games': len(suite['cases']) * 2,
        'opponent': {**manifest, 'build_identity': identity, 'binary_sha256': sha256(args.opponent)},
        'checkpoint_sha256_before': sha256(args.checkpoint),
        'rules_binary_sha256': sha256(args.binary), 'suite_sha256': sha256(args.suite),
        'games': [], 'summary': summarize([]),
        'rules': 'Unbounded ordinary pieces; Q/R/B/N promotion, castling, en passant, repetition and 50-move rule. Relative Chess exact play is referee. Disagreements are errors, not wins.',
        'budget_scope': 'Fresh trees with the configured visit count vs fixed-time single-thread opponent. Measured per-side wall time; these are not matched compute budgets.',
        'interpretation': 'Paired exploratory fixed-opponent matches, no Elo claim. Capped games and errors are unresolved; completed-only score is conditional on completion. No weights or training replay written.'}
    write(output / 'report.json', report)
    engine = Engine(args.binary)
    try:
        require_engine_version(engine)
        with torch.inference_mode():
            for case in suite['cases']:
                for color in ('white', 'black'):
                    game = play_game(case, color, engine, model, args.opponent, output, args)
                    report['games'].append(game)
                    report['summary'] = summarize(report['games'])
                    write(output / 'report.json', report)
                    print(json.dumps({k: game[k] for k in ('case', 'relative_color', 'plies', 'outcome', 'termination')}), flush=True)
    finally:
        engine.close()
        report['checkpoint_sha256_after'] = sha256(args.checkpoint)
        report['checkpoint_unchanged'] = report['checkpoint_sha256_before'] == report['checkpoint_sha256_after']
        report['state'] = ('completed' if len(report['games']) == report['requested_games'] else 'incomplete')
        report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        write(output / 'report.json', report)
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
