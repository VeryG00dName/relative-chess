#!/usr/bin/env python3
"""Train a student, a teacher or both from scratch on whole self-play games (scripts/game_store.py), watched on games that are
never trained on.

  train.py --store runs/games-20261222 --train v5b,v7,v8 --unseen tpu --output runs/<fresh> --model student
  --model both: the teacher learns from the recorded targets; the student from a mix of those and the teacher's answers.

Targets: moves, the recorded search; results, half the game's result and half the best move's searched value. Every
--check-every updates both are scored on the unseen games; when result prediction there has not improved for --patience checks,
training ends, or with --moves-after N goes on for the moves: a game has one result, which can be memorised, but every position has
its own search. From then on no game results are used. The value target is half each position's searched value and half the
answer of a frozen copy of the model that predicted unseen results best, so the shared layers keep what they know about
results while the moves go on, until those stop improving too. Touch STOP in the output folder to end it earlier; --resume goes on from the last checkpoint."""
import argparse, json, os, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import corpus_training
import ready
from game_store import GameStore
from gpu_model import EMA, ModelConfig, RelativeTransformer, collate
from gpu_model_actions import ActionModelConfig, ActionTokenTransformer
from gpu_training_options import learning_rate, make_optimizer
from teacher_loop import LoopTeacher

RUNS = Path(__file__).resolve().parents[2] / 'runs'
SHAPE = dict(student=RUNS / 'rebuild-v8-tpu-games/training/model-0066.pt',
             teacher=RUNS / 'big-teacher-20261031/a768x8-m8/model-002250.pt')  # only their shapes are read, never their weights


def fresh(kind, device):
    config = torch.load(SHAPE[kind], map_location='cpu', weights_only=True, mmap=True)['config']
    model = RelativeTransformer(ModelConfig(**config)) if kind == 'student' else ActionTokenTransformer(ActionModelConfig(**config))
    model.moves_left_trained = True
    return model.to(device)


def compile_blocks(*models):
    import torch._dynamo as dynamo
    import torch._inductor.config as inductor_config
    inductor_config.triton.coalesce_tiling_analysis = False
    dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 32)
    for model in models:
        for block in model.blocks:
            block.forward = torch.compile(block.forward, dynamic=True)


def frozen(kind, path, device, compiled):
    """The averaged weights of a saved model, to answer only."""
    model = fresh(kind, device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['ema']['model'])
    model.token_multiple = 16 if compiled and kind == 'teacher' else 0
    if compiled and kind == 'teacher':
        compile_blocks(model)
    return model


def unimproved(history, kind, key, since=0):
    """Checks since the best one (after update `since`)."""
    values = [h[kind][key] for h in history if h['update'] > since]
    return len(values) - 1 - int(np.argmin(values)) if values else 0


class Teacher(LoopTeacher):
    """The self-play loop's teacher (its step, compiled blocks and labels), starting from random weights."""

    def __init__(self, args, device, saved=None):
        super(LoopTeacher, self).__init__()
        options = SimpleNamespace(device=device, teacher_lr=args.teacher_lr, teacher_lr_warmup=args.warmup, clip=1., ema_decay=args.ema,
                                  value_loss_weight=1., moves_left_weight=.5, teacher_micro_batch_size=args.teacher_micro,
                                  teacher_policy_weight=args.label_moves, teacher_value_weight=args.label_results)
        self.args, self.origin_sha256 = options, None
        self.model = fresh('teacher', device)
        if saved:
            self.model.load_state_dict(saved['model'])
        self.ema = EMA(self.model, args.ema, saved['ema'] if saved else None, warmup=True)
        self.optimizer = make_optimizer(self.model, args.teacher_lr, saved['optimizer'] if saved else None, True)
        self.updates_done, self.seconds = saved['updates_done'] if saved else 0, 0.
        self.train_model, self.label_model = self.model, self.ema.model
        self.model.token_multiple = self.ema.model.token_multiple = 16 if args.compile else 0
        if args.compile:
            compile_blocks(self.model, self.ema.model)
        self.groups = dict(micro=args.teacher_micro, tokens=True, token_multiple=self.model.token_multiple, reads_moves=True)
        self.label_groups = dict(self.groups)  # it answers for every position, also those it does not learn moves from
        if getattr(args, 'teacher_work', 0):
            cost = dict(fixed=args.teacher_fixed, linear=args.teacher_linear)
            self.groups.update(cost, work=args.teacher_work, most=128)
            self.label_groups.update(cost, work=args.teacher_label_work, most=256)
        self.groups['share'] = getattr(args, 'teacher_moves', 1.)
        self.reads_moves, self.parameters = corpus_training.reads_moves(self.model), sum(p.numel() for p in self.model.parameters())

    def learn(self, tree, amp):
        lr = learning_rate(self.updates_done, self.args.teacher_lr, self.args.teacher_lr, self.args.teacher_lr_warmup, 0)
        self.updates_done += 1
        return ready.update(self.model, self.ema, self.optimizer, lr, tree, 'teacher', self.groups, amp)


def student_groups(a):
    return dict(micro=a.micro, tokens=False, token_multiple=0, reads_moves=False)


def sampling(a, teacher, seed, student=True):
    """The options of ready.rows_of and ready.group from the command line's."""
    models = {}
    if student:
        models['student'] = student_groups(a)
    if teacher is not None:
        models.update(teacher=teacher.groups, labels=teacher.label_groups)
    return dict(seed=seed, mirror=a.mirror, batch=a.batch, results=a.results, game_power=a.game_power, searched_share=a.searched_share,
                threads=a.threads, models=models)


@torch.no_grad()
def check(model, rows, device, micro):
    """Mean error over games on fixed encoded rows: moves and results (cross-entropy), and results by part of the game."""
    model.eval()
    tokens = getattr(model, 'sorts_by_tokens', False)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]['input']['pieces']) + (len(rows[i]['policy']) if tokens else 0))
    games = defaultdict(lambda: defaultdict(list))
    for s in range(0, len(order), micro):
        part = [rows[i] for i in order[s:s + micro]]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            logits, _, raw, _ = model(collate([r['input'] for r in part], device, getattr(model, 'token_multiple', 0)),
                                      return_wdl_logits=True, return_moves_left=True)
        logits, raw = logits.float().cpu(), raw.float().log_softmax(-1).cpu()
        for j, r in enumerate(part):
            n = len(r['policy'])
            lp = logits[j, :n].log_softmax(-1)
            game, result = games[r['episode_id']], -raw[j, int(r['value']) + 1].item()
            game['moves'].append(-(r['policy'] * lp).sum().item())
            game['best_move'].append(float(lp.argmax() == r['policy'].argmax()))
            game['results'].append(result)
            game['early' if r['ply'] < 60 else 'middle' if r['ply'] < 160 else 'late'].append(result)
            if r['searched'] is not None:
                searched = torch.from_numpy(r['searched'])
                game['searched'].append(-(searched / searched.sum() * raw[j]).sum().item())
    means = {g: {k: sum(v) / len(v) for k, v in m.items()} for g, m in games.items()}
    keys = sorted({k for m in means.values() for k in m})
    return {k: sum(m[k] for m in means.values() if k in m) / sum(k in m for m in means.values()) for k in keys}, means


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--train', required=True, help='Segments: comma-separated beginnings of names (v5b,v7), or all')
    p.add_argument('--unseen', required=True, help='Segments never trained on, the same way; or a number: the newest games')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', choices=('student', 'teacher', 'both'), required=True)
    p.add_argument('--updates', type=int, default=5000)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--results', type=int, default=512, help='Positions a step for the result target')
    p.add_argument('--game-power', type=float, default=.5, help='Weight of a game: its positions ** this (0: every game the same)')
    p.add_argument('--searched-share', type=float, default=.5)
    p.add_argument('--mirror', type=float, default=.5)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--teacher-lr', type=float, default=3.5e-4)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--ema', type=float, default=.99)
    p.add_argument('--label-moves', type=float, default=.5, help="The teacher's share of the student's move target")
    p.add_argument('--label-results', type=float, default=.5)
    p.add_argument('--micro', type=int, default=128)
    p.add_argument('--teacher-micro', type=int, default=16)
    p.add_argument('--teacher-label-micro', type=int, default=32)
    p.add_argument('--check-every', type=int, default=250)
    p.add_argument('--check-games', type=int, default=700)
    p.add_argument('--check-per-game', type=int, default=6)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--moves-after', type=int, default=0, help='Updates at most that go on for the moves once results have peaked; 0: none')
    p.add_argument('--results-until', type=int, default=0, help='Take results as peaked at this update at the latest; 0: no limit')
    p.add_argument('--keep-share', type=float, default=.5, help="The frozen copy's share of the value target in that phase")
    p.add_argument('--seed', type=int, default=20261222)
    p.add_argument('--threads', type=int, default=3, help='Of each worker')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--compile', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--device', default='cuda')
    p.add_argument('--cuda-gib', type=float, default=20, help='Above this it fails instead of spilling into shared memory')
    a = p.parse_args()
    out, amp, device = a.output, a.device == 'cuda', a.device
    if out.exists() != a.resume:
        raise SystemExit('Choose a fresh output, or --resume one that exists')
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(d.name for d in a.store.iterdir() if (d / 'meta.json').exists())
    pick = lambda text: [n for n in names if text == 'all' or n in text.split(',') or n.split('-')[0] in text.split(',')]
    if a.unseen.isdigit():  # the newest segments holding that many games
        from loop import choose_window, segments
        unseen = choose_window(segments(a.store), set(), int(a.unseen))
    else:
        unseen = pick(a.unseen)
    train = [n for n in pick(a.train) if n not in unseen]
    if a.resume:  # the same games, even if the store has grown
        train, unseen = (json.loads((out / 'start.json').read_text())[k] for k in ('train', 'unseen'))
    train, unseen = GameStore(a.store, train), GameStore(a.store, unseen)
    torch.manual_seed(a.seed)
    if amp:
        torch.cuda.set_per_process_memory_fraction(min(1., a.cuda_gib * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        torch.set_float32_matmul_precision('high')
    torch.set_num_threads(4)
    encode = lambda rows, full: corpus_training.encode(rows, full, 8, lines=True)
    checks = encode([unseen.row(i) for i in unseen.sample(a.check_per_game, 7, a.check_games)], True)

    last = max(out.glob('state-*.pt'), default=None)
    saved = torch.load(last, map_location='cpu', weights_only=True) if a.resume and last else None
    done = saved['updates_done'] if saved else 0
    student = teacher = None
    if a.model != 'teacher':
        student = fresh('student', device)
        if saved:
            student.load_state_dict(saved['student']['model'])
        student_ema = EMA(student, a.ema, saved['student']['ema'] if saved else None, warmup=True)
        optimizer = make_optimizer(student, a.lr, saved['student']['optimizer'] if saved else None, True)
    if a.model != 'student':
        teacher = Teacher(a, device, saved['teacher'] if saved else None)
    if not a.resume:
        (out / 'start.json').write_text(json.dumps(dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            train=train.names, unseen=unseen.names, train_rows=len(train), train_games=train.games, unseen_games=unseen.games,
            check_rows=len(checks), started=datetime.now(timezone.utc).isoformat()), indent=1) + '\n')
    print(json.dumps(dict(train_games=train.games, train_rows=len(train), unseen_games=unseen.games, check_rows=len(checks),
                          passes=round(a.updates * a.batch / len(train.policy_rows), 2),
                          result_uses_per_game=round(a.updates * a.results / train.games))), flush=True)

    def write(k):
        """What the self-play trainer starts from (model-, teacher-) and this script's own state."""
        note = dict(updates_done=k, arguments=json.loads((out / 'start.json').read_text())['arguments'])
        state = dict(updates_done=k)
        if student is not None:
            state['student'] = dict(model=student.state_dict(), ema=student_ema.state(), optimizer=optimizer.state_dict())
            student.save(out / f'model-{k:06}.pt', ema=student_ema.state(), optimizer=optimizer.state_dict(), **note)
        if teacher is not None:
            state['teacher'] = dict(model=teacher.model.state_dict(), ema=teacher.ema.state(), optimizer=teacher.optimizer.state_dict(),
                                    updates_done=teacher.updates_done)
            teacher.model.save(out / f'teacher-{k:06}.pt', ema=teacher.ema.state(), **note)
        torch.save(state, out / '.state.tmp')
        os.replace(out / '.state.tmp', out / f'state-{k:06}.pt')
        for old in sorted(out.glob('state-*.pt'))[:-1]:
            old.unlink()  # only this script's own superseded resume files; every model stays

    history = [json.loads(line) for line in (out / 'checks.jsonl').read_text().splitlines()] if (out / 'checks.jsonl').exists() else []
    history = [h for h in history if h['update'] <= done]
    tick, spent = time.time(), 0.
    main_kind = 'teacher' if teacher is not None else 'student'
    main_groups = teacher.groups if teacher is not None else student_groups(a)
    phase_file, keeper, last_update = out / 'moves-phase.json', None, a.updates
    phase = json.loads(phase_file.read_text()) if phase_file.exists() else None
    workers = ready.Ready(a.workers)

    def begin(k):
        """The update stream from k on, and the frozen copy when the moves go on alone."""
        options = sampling(a, teacher, a.seed, student is not None)
        if phase:
            options['searched_share'] = 1.
        kept = frozen(main_kind, out / phase['frozen'], device, a.compile) if phase else None
        final = phase['from'] + a.moves_after if phase else a.updates
        return workers.updates((a.store, train.names), k, final, options, device), kept, final
    steps, keeper, last_update = begin(done)
    with (out / 'updates.jsonl').open('a') as log, (out / 'checks.jsonl').open('a') as checked:
        k = done - 1
        while k + 1 < last_update:
            k += 1
            wait = time.time()
            tree = next(steps)
            if keeper is not None:
                ready.label(keeper, tree, main_kind, main_groups, amp, 0., a.keep_share)
            line = dict(update=k + 1, waited=round(time.time() - wait, 3))
            if teacher is not None:
                line['teacher'] = teacher.learn(tree, amp)
                if student is not None:
                    ready.label(teacher.label_model, tree, 'labels', teacher.label_groups, amp, a.label_moves, a.label_results)
            if student is not None:
                line['student'] = ready.update(student, student_ema, optimizer, learning_rate(k, a.lr, a.lr, a.warmup, 0), tree,
                                               'student', student_groups(a), amp)
            del tree
            log.write(json.dumps(line) + '\n')
            ended = (out / 'STOP').exists()
            if (k + 1) % a.check_every == 0 or k + 1 == last_update or ended:
                log.flush()
                spent = time.time()
                scores = {}
                if student is not None:
                    scores['student'] = check(student_ema.model, checks, device, a.micro)[0]
                if teacher is not None:
                    scores['teacher'] = check(teacher.label_model, checks, device, a.teacher_label_micro)[0]
                write(k + 1)
                entry = dict(update=k + 1, seconds=round(spent - tick, 1), check_seconds=round(time.time() - spent, 1),
                             gpu_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if amp else None, **scores)
                tick = time.time()
                history.append(entry)
                checked.write(json.dumps(entry) + '\n')
                checked.flush()
                print(json.dumps({key: ({m: round(v, 4) for m, v in value.items()} if isinstance(value, dict) else value)
                                  for key, value in entry.items()}), flush=True)
                if ended:
                    break
                if phase:
                    if unimproved(history, main_kind, 'moves', phase['from']) >= a.patience:
                        break
                    continue
                peaked = unimproved(history, main_kind, 'results') >= a.patience or k + 1 >= (a.results_until or a.updates)
                if peaked and not a.moves_after:
                    break
                if peaked:
                    top = min(history, key=lambda h: h[main_kind]['results'])['update']
                    phase = {'from': k + 1, 'frozen': f"{'teacher' if main_kind == 'teacher' else 'model'}-{top:06}.pt"}
                    phase_file.write_text(json.dumps(phase) + '\n')
                    print(json.dumps(dict(moves_phase=phase)), flush=True)
                    steps.close()
                    steps, keeper, last_update = begin(k + 1)
                    tick = time.time()
    steps.close()
    workers.close()
    best = {kind: min((h for h in history), key=lambda h: h[kind]['results'])['update']
            for kind in ('student', 'teacher') if history and kind in history[0]}
    for kind in list(best):  # the best at moves among those that predict results (nearly) as well as the best
        good = [h for h in history if h[kind]['results'] <= min(x[kind]['results'] for x in history) + .003]
        best[f'{kind}_moves'] = min(good, key=lambda h: h[kind]['moves'])['update']
    (out / 'done.json').write_text(json.dumps(dict(best=best, stopped=(out / 'STOP').exists(), last=history[-1] if history else None,
                                                   finished=datetime.now(timezone.utc).isoformat()), indent=1) + '\n')
    print(json.dumps(dict(done=True, best=best)), flush=True)


if __name__ == '__main__':
    main()
