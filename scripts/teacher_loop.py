"""The teacher in the self-play loop.

A bigger teacher of any architecture trains beside the self-play student. Every update it
first takes its own training step on the student's batch (the recorded search targets,
outcomes, curriculum proofs and moves-left: the objective the student has without a teacher),
then its EMA labels the batch's ordinary rows for the student: each policy target becomes
(1 - a) * search + a * teacher policy, each value target (1 - b) * outcome WDL + b * teacher
WDL and each moves-left target (1 - b) * recorded + b * teacher's; with a = b = 1 the student learns those rows from the teacher alone. Curriculum rows keep
their proved targets for the student. The student plays the games; the teacher never searches. Its weights, EMA and optimizer carry across rounds in one file per round.
"""
from pathlib import Path
import time

import torch

from corpus_training import grouped_loss, value_inputs
from gpu_model import EMA, MOVES_LEFT_SCALE, collate, wdl_targets
from gpu_model_v2 import load_any, reads_moves
from gpu_targets import blended_wdl, has_moves_left_target, search_wdl, value_target
from gpu_training_options import learning_rate, make_optimizer
from file_cache import release_file_cache, sha256 as file_sha256


def sha256(path):
    return file_sha256(path)


class LoopTeacher:
    def __init__(self, args, previous=None):
        """Round 1: the --teacher checkpoint's EMA weights, a fresh EMA and AdamW. Later rounds:
        `previous`, the record a committed round's checkpoint holds (its teacher file)."""
        self.args = args
        self.origin_sha256 = sha256(args.teacher)
        if previous:
            if previous['origin_sha256'] != self.origin_sha256:
                raise SystemExit('--teacher differs from the teacher this run started from')
            if sha256(previous['path']) != previous['sha256']:
                raise ValueError('Teacher file changed since its round committed')
            # Constructing a model initializes temporary weights before loading
            # the checkpoint. Do not consume the student's restored RNG stream
            # merely to reload the teacher during a continuation.
            devices = [torch.cuda.current_device()] if args.device == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                self.model, saved = load_any(previous['path'], args.device, weights='online')
        else:
            self.model, _ = load_any(args.teacher, args.device, weights='ema')
            saved = None
        self.ema = EMA(self.model, args.ema_decay, saved['ema'] if saved else None, warmup=args.ema_warmup)
        self.optimizer = (make_optimizer(self.model, args.teacher_lr, saved.get('optimizer') if saved else None,
                                         args.exclude_norm_bias_decay) if args.teacher_lr else None)
        if self.optimizer is None:
            self.model.requires_grad_(False)
        self.updates_done = saved['updates_done'] if saved else 0
        # Optional torch.compile (dynamic shapes) of the training model and of the EMA copy that labels;
        # both read the live parameters, so optimizer and EMA updates stay visible. Same function.
        self.train_model, self.label_model = self.model, self.ema.model
        # Optional: pad each batch's moves (masked) so the token count is a multiple of this; aligned
        # attention, and one compiled variant where token counts would otherwise split two.
        self.model.token_multiple = self.ema.model.token_multiple = getattr(args, 'teacher_token_multiple', 0)
        if getattr(args, 'teacher_compile', False):
            import torch._dynamo as dynamo
            import torch._inductor.config as inductor_config
            inductor_config.triton.coalesce_tiling_analysis = False  # as train_from_corpus --compile-model
            # Train/eval, policy/value and size-threshold variants exceed the default 8, after which
            # dynamo silently runs the rest eager.
            dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 32)
            if getattr(args, 'teacher_compile_scope', 'model') == 'blocks':
                # Identical blocks share one compiled forward/backward across
                # layers and EMA copies. Keep mode-specific heads outside it,
                # so policy/value/label calls do not retrace the whole stack.
                # Replacing forward preserves parameter names and save format.
                for model in (self.model, self.ema.model):
                    for block in model.blocks:
                        block.forward = torch.compile(block.forward, dynamic=True)
            else:
                self.train_model = torch.compile(self.model, dynamic=True)
                self.label_model = torch.compile(self.ema.model, dynamic=True)
        self.label_micro = getattr(args, 'teacher_label_micro_batch_size', 0) or args.teacher_micro_batch_size
        self.reads_moves = reads_moves(self.model)
        self.parameters = sum(p.numel() for p in self.model.parameters())
        self.seconds = 0.

    def step(self, batch, values, amp):
        """Train on the batch's recorded targets, then label it for the student (the rows are the
        encoder's copies; the replay keeps its own)."""
        args, tick, metric = self.args, time.perf_counter(), {}
        if self.optimizer is not None:
            self.model.train()
            lr = learning_rate(self.updates_done, args.teacher_lr, args.teacher_lr, args.teacher_lr_warmup, 0)
            for group in self.optimizer.param_groups:
                group['lr'] = lr
            self.optimizer.zero_grad(set_to_none=True)
            share = getattr(args, 'teacher_value_search_weight', 0.)
            floor = getattr(args, 'teacher_value_search_min_visits', 16)
            searched = 0
            if share:
                # The teacher's own value target (Lc0's blend): outcome mixed with the best root move's
                # searched WDL; every row gets a WDL target, since grouped_loss reads one kind per micro-batch.
                for r in values:
                    r['wdl_target'] = torch.tensor(blended_wdl(r, share, floor), dtype=torch.float32)
                    searched += not r.get('oracle') and search_wdl(r, floor) is not None
            total, metric = grouped_loss(self.train_model, batch, args.device, amp, values, args.teacher_micro_batch_size,
                                         backward=True, value_weight=args.value_loss_weight,
                                         moves_left_weight=args.moves_left_weight)
            if share:
                for r in values:  # the student's targets are set by label() alone
                    del r['wdl_target']
                metric = dict(metric, value_search_rows=searched)
            gradient = torch.nn.utils.clip_grad_norm_(self.model.parameters(), args.clip)
            if not (torch.isfinite(total) and torch.isfinite(gradient)):
                raise RuntimeError('Non-finite teacher loss or gradient')
            self.optimizer.step()
            self.ema.update(self.model)
            self.updates_done += 1
            metric = dict(metric, total=total.item(), lr=lr, gradient_norm=gradient.item())
        self.label(batch, values, amp)
        self.seconds += time.perf_counter() - tick
        return metric

    @torch.no_grad()
    def label(self, batch, values, amp):
        """Ordinary rows only: curriculum rows keep their proved targets for the student too."""
        a, b = self.args.teacher_policy_weight, self.args.teacher_value_weight
        device, micro = self.args.device, self.label_micro
        self.ema.model.eval()
        teacher = self.label_model
        tokens = getattr(teacher, 'sorts_by_tokens', False)
        if a:
            order = sorted((r for r in batch if len(r['policy']) and r.get('data_source') != 'endgame'),
                           key=lambda r: len(r['input']['pieces']) + (len(r['policy']) if tokens else 0))
            use_async = device == 'cuda'
            pending_policy = []
            for s in range(0, len(order), micro):
                part = order[s:s + micro]
                with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                    logits, _ = teacher(collate([r['input'] for r in part], device, getattr(teacher, 'token_multiple', 0)))
                probs_dev = logits.float().softmax(-1)
                if use_async:
                    probs_cpu = torch.empty_like(probs_dev, device='cpu', pin_memory=True)
                    probs_cpu.copy_(probs_dev, non_blocking=True)
                    pending_policy.append((part, probs_cpu))
                else:
                    probs = probs_dev.cpu()
                    for j, r in enumerate(part):
                        r['policy'] = (1 - a) * r['policy'].float() + a * probs[j, :len(r['policy'])]
            if pending_policy:
                torch.cuda.current_stream().synchronize()
                for part, probs in pending_policy:
                    for j, r in enumerate(part):
                        r['policy'] = (1 - a) * r['policy'].float() + a * probs[j, :len(r['policy'])]
        if not b:
            return
        moves_left = teacher.moves_left is not None
        for r in values:
            if r.get('data_source') == 'endgame':
                # grouped_loss reads mixed targets per micro-batch: their own (proved) outcome's WDL.
                r['wdl_target'] = wdl_targets(torch.tensor([value_target(r)], dtype=torch.float32))[0]
        order = sorted((r for r in values if r.get('data_source') != 'endgame'),
                       key=lambda r: len(r['input']['pieces']) + (len(r['input']['actions']) if tokens else 0))
        use_async = device == 'cuda'
        pending_values = []
        for s in range(0, len(order), micro):
            part = order[s:s + micro]
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                _, _, raw, moves = teacher(collate(value_inputs(teacher, part), device, getattr(teacher, 'token_multiple', 0)),
                                           value_only=True,
                                           return_wdl_logits=True, return_moves_left=True)
            wdl_dev, plies_dev = raw.float().softmax(-1), moves.float() * MOVES_LEFT_SCALE
            if use_async:
                wdl_cpu = torch.empty_like(wdl_dev, device='cpu', pin_memory=True)
                plies_cpu = torch.empty_like(plies_dev, device='cpu', pin_memory=True)
                wdl_cpu.copy_(wdl_dev, non_blocking=True)
                plies_cpu.copy_(plies_dev, non_blocking=True)
                pending_values.append((part, wdl_cpu, plies_cpu))
            else:
                wdl, plies = wdl_dev.cpu(), plies_dev.cpu()
                outcomes = wdl_targets(torch.tensor([value_target(r) for r in part], dtype=torch.float32))
                for j, r in enumerate(part):
                    r['wdl_target'] = (1 - b) * outcomes[j] + b * wdl[j]
                    if moves_left and has_moves_left_target(r):
                        r['moves_left'] = (1 - b) * float(r['moves_left']) + b * float(plies[j])
        if pending_values:
            torch.cuda.current_stream().synchronize()
            for part, wdl, plies in pending_values:
                outcomes = wdl_targets(torch.tensor([value_target(r) for r in part], dtype=torch.float32))
                for j, r in enumerate(part):
                    r['wdl_target'] = (1 - b) * outcomes[j] + b * wdl[j]
                    if moves_left and has_moves_left_target(r):
                        r['moves_left'] = (1 - b) * float(r['moves_left']) + b * float(plies[j])

    def save(self, path):
        """The round's teacher file; returns the record the student checkpoint keeps."""
        self.model.save(path, ema=self.ema.state(), updates_done=self.updates_done,
                        optimizer=self.optimizer.state_dict() if self.optimizer else None,
                        origin=dict(checkpoint=str(Path(self.args.teacher).resolve()), sha256=self.origin_sha256))
        record = dict(path=str(Path(path).resolve()), sha256=sha256(path), origin_sha256=self.origin_sha256,
                      updates_done=self.updates_done)
        release_file_cache(path, written=True)
        return record
