"""Native search with a model whose value reads legal moves (move_inference.MoveEvaluator)."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from eval_native import NativePool
from gpu_model import Evaluator, collate
from gpu_model_v2 import MoveModelConfig, MoveTransformer
from gpu_schema import SCHEMA
from move_inference import MoveEvaluator
from study import Engine, binary_path

TINY_MOVES = dict(width=32, layers=2, heads=2, template_dim=8, move_layer=1, move_dim=16, move_template_dim=8,
                  move_pool_heads=2, move_pool_head_dim=8, move_pool_value_dim=8, policy_dim=16, policy_heads=2,
                  policy_head_dim=8, policy_value_dim=8, policy_destination_dim=8)


def presets(*names):
    engine = Engine(binary_path())
    try:
        found = {p['id']: p['position'] for p in engine.request('presets')['presets']}
    finally:
        engine.close()
    return [found[n] for n in names]


class CheckedEvaluator(MoveEvaluator):
    """Recomputes every row alone, unpadded, from that row's own arrays."""
    checked = 0
    lazy_rows = 0

    def evaluate_bucketed(self, event):
        priors, values, plies, draws = super().evaluate_bucketed(event)
        CheckedEvaluator.lazy_rows += sum(c == 0 for c in event['counts'])
        trunk = {row: (g['arrays'], k) for g in event['trunk_groups'] for k, row in enumerate(g['indices'])}
        for group in event['policy_groups']:
            moves = group['arrays']
            for k, row in enumerate(group['indices']):
                arrays, j = trunk[row]
                n, a = int(arrays['piece_mask'][j].sum()), int(moves['action_mask'][k].sum())
                item = dict(schema=SCHEMA, _packed=True,
                            pieces=torch.from_numpy(arrays['pieces'][j, :n]),
                            relations=torch.from_numpy(arrays['relations'][j, :n, :n]),
                            proximity=torch.from_numpy(arrays['proximity'][j, :n, :n]),
                            actions=torch.from_numpy(moves['actions'][k, :a]),
                            destinations=torch.from_numpy(moves['destinations'][k, :a, :n]),
                            destination_approach=torch.from_numpy(moves['destination_approach'][k, :a, :n]),
                            from_indices=torch.from_numpy(moves['from_indices'][k, :a]),
                            **{'global': torch.from_numpy(arrays['global'][j])})
                with torch.no_grad():
                    logits, value = self.model(collate([item], 'cpu'))
                assert abs(value.item() - values[row]) < 1e-4, (value.item(), values[row])
                assert torch.allclose(logits[0, :a].softmax(-1), torch.from_numpy(priors[row, :a]), atol=1e-5)
                CheckedEvaluator.checked += 1
        return priors, values, plies, draws


class MoveInferenceTest(unittest.TestCase):
    def test_every_leaf_is_fully_encoded_and_rows_match_unpadded_forwards(self):
        torch.manual_seed(0)
        model = MoveTransformer(MoveModelConfig(**TINY_MOVES)).eval()
        CheckedEvaluator.checked = CheckedEvaluator.lazy_rows = 0
        pool = NativePool(presets('classical', 'open', 'check'), 3, CheckedEvaluator(model, 'cpu', False), max_batch=8)
        try:
            results = pool.search([True, True, True], 24, leaves=2)
        finally:
            pool.close()
        self.assertEqual(len(results), 3)
        self.assertGreater(CheckedEvaluator.checked, 20)
        self.assertEqual(CheckedEvaluator.lazy_rows, 0)

    def test_models_without_move_tokens_keep_deferred_leaves(self):
        from gpu_model import ModelConfig, RelativeTransformer
        torch.manual_seed(0)
        model = RelativeTransformer(ModelConfig(width=32, layers=2, heads=2, template_dim=8, policy_dim=16, policy_heads=2,
                                                policy_head_dim=8, policy_value_dim=8, policy_destination_dim=8)).eval()
        counts = []

        class Recording(Evaluator):
            def evaluate_bucketed(self, event):
                counts.extend(event['counts'])
                return super().evaluate_bucketed(event)

        pool = NativePool(presets('classical'), 3, Recording(model, 'cpu', False), max_batch=8)
        try:
            pool.search([True], 24, leaves=2)
        finally:
            pool.close()
        self.assertIn(0, counts)  # value-only leaves remain deferred


if __name__ == '__main__':
    unittest.main()
