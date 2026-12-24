"""Search inference for models whose value reads legal moves (gpu_model_v2).

Native search defers move generation for most leaves (value-only requests), which
such a model cannot evaluate, so NativePool asks for every leaf's full encoding
when its evaluator `reads_moves` (lazy=False). Each policy group of a wave then runs
the whole model: every row's trunk inputs are gathered from the wave's trunk groups,
its moves from the group. Rows without moves (none should reach a model in a
non-lazy search) get only the learned null move token. Eager PyTorch with bf16
autocast; no CUDA graphs yet, so this is slower per leaf than GraphEvaluator.
"""
from time import perf_counter

import numpy as np
import torch

from gpu_model import ACTION_DIM, MOVES_LEFT_SCALE, REL_DIM, Evaluator


class MoveEvaluator(Evaluator):
    reads_moves = True

    def evaluate_group(self, items, value_only):
        if value_only:
            raise ValueError('This model reads legal moves; request full encodings (lazy=False)')
        return super().evaluate_group(items, value_only)

    @torch.inference_mode()
    def evaluate_bucketed(self, event):
        self.model.eval()
        counts = event['counts']
        rows = len(counts)
        priors = np.zeros((rows, max(counts, default=0)), np.float32)
        if not rows:
            return priors, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        start = perf_counter()
        trunk_groups, policy_groups = event['trunk_groups'], event['policy_groups']
        indices = lambda g: g['index'] if 'index' in g else np.asarray(g['indices'], np.int64)
        width = max(g['arrays']['pieces'].shape[1] for g in trunk_groups)
        state = None
        for group in trunk_groups:
            index = self.upload(indices(group))
            batch = self.trunk_batch(group['arrays'])
            if state is None:
                state = dict(pieces=batch['pieces'].new_zeros((rows, width, batch['pieces'].shape[-1])),
                             relations=batch['relations'].new_zeros((rows, width, width, batch['relations'].shape[-1])),
                             proximity=batch['proximity'].new_zeros((rows, width, width)),
                             piece_mask=torch.zeros((rows, width), dtype=torch.bool, device=self.device),
                             **{'global': batch['global'].new_zeros((rows, batch['global'].shape[-1]))})
            n = batch['pieces'].shape[1]
            state['pieces'][index, :n] = batch['pieces']
            state['relations'][index, :n, :n] = batch['relations'].to(state['relations'].dtype)
            state['proximity'][index, :n, :n] = batch['proximity']
            state['piece_mask'][index, :n] = batch['piece_mask']
            state['global'][index] = batch['global']
        values = torch.zeros(rows, dtype=torch.float32, device=self.device)
        moves_left = torch.zeros(rows, dtype=torch.float32, device=self.device)
        draws = torch.zeros(rows, dtype=torch.float32, device=self.device)

        def run(index, n, actions, destinations, from_indices, action_mask, approach):
            batch = dict(pieces=state['pieces'][index, :n], relations=state['relations'][index, :n, :n],
                         proximity=state['proximity'][index, :n, :n], piece_mask=state['piece_mask'][index, :n],
                         actions=actions, destinations=destinations, from_indices=from_indices,
                         action_mask=action_mask, destination_approach=approach,
                         **{'global': state['global'][index]})
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.amp):
                logits, value, raw, moves = self.model(batch, return_wdl_logits=True, return_moves_left=True)
            values[index] = value.float()
            moves_left[index] = moves.float()
            draws[index] = raw.softmax(-1)[:, 1].float()
            return logits

        outputs, covered = [], np.zeros(rows, bool)
        for group in policy_groups:
            rows_of = indices(group)
            logits = run(self.upload(rows_of), group['pieces'], *self.policy_inputs(group['arrays']))
            outputs.append((rows_of, logits.softmax(-1)))
            covered[rows_of] = True
        rest = np.flatnonzero(~covered)
        if len(rest):
            g, dev = len(rest), self.device
            run(self.upload(rest.astype(np.int64)), width, torch.zeros(g, 1, ACTION_DIM, device=dev),
                torch.zeros(g, 1, width, REL_DIM, device=dev), torch.zeros(g, 1, dtype=torch.long, device=dev),
                torch.zeros(g, 1, dtype=torch.bool, device=dev), torch.zeros(g, 1, width, 2, device=dev))
        packed = torch.cat([values, moves_left * MOVES_LEFT_SCALE, draws]
                           + [p.reshape(-1) for _, p in outputs]).cpu().numpy()
        result, plies, draw_result = packed[:rows], packed[rows:2 * rows], packed[2 * rows:3 * rows]
        offset = 3 * rows
        for rows_of, probabilities in outputs:
            count = probabilities.numel()
            probabilities = packed[offset:offset + count].reshape(probabilities.shape)
            offset += count
            priors[np.asarray(rows_of), :probabilities.shape[1]] = probabilities
        with self.lock:
            self.forward_seconds += perf_counter() - start
            self.calls += len(policy_groups) + bool(len(rest))
            self.policy_calls += len(policy_groups)
            self.positions += rows
        return priors, result, plies, draw_result
