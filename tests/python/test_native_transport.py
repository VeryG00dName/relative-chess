"""CPU checks of the native bucketed work transport (no CUDA context)."""
import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import relative_chess_native as native  # noqa: E402
from eval_native import native_layout  # noqa: E402
from gpu_model import Evaluator, ModelConfig, RelativeTransformer, REL_SCALE, collate, evaluate_wave  # noqa: E402

STARTS = json.loads((ROOT / 'curricula/diverse-mates-v3/starts.json').read_text())


def small_model():
    torch.manual_seed(5)
    return RelativeTransformer(ModelConfig(width=32, layers=2, heads=2, template_dim=8, policy_dim=16,
                                           policy_heads=2, policy_head_dim=4, policy_value_dim=4)).eval()


class TransportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.starts = (STARTS * 3)[:24]
        cls.model = small_model()
        # Nonzero feature projections catch a lost float side channel that zero
        # legacy weights would conceal even if response/tree parity passed.
        with torch.no_grad():
            cls.model.templates.approach.weight.normal_(0., .2)
            cls.model.policy.approach.weight.normal_(0., .2)
        cls.evaluator = Evaluator(cls.model, 'cpu', False)

    def session(self):
        return native.SearchSession(json.dumps(self.starts), seed=11, verify_mate=True)

    def test_groups_partition_rows_and_respect_budget(self):
        s = self.session()
        layout = dict(native_layout(self.evaluator), policy_cells=20000)
        event = s.prepare(5, **layout)
        rows = len(event['counts'])
        trunk = sorted(i for g in event['trunk_groups'] for i in g['indices'])
        self.assertEqual(trunk, list(range(rows)))
        policy = [i for g in event['policy_groups'] for i in g['indices']]
        self.assertEqual(sorted(policy), sorted(i for i in range(rows) if event['counts'][i]))
        for g in event['trunk_groups'] + event['policy_groups']:
            self.assertLessEqual(len(g['indices']), 5)
        for g in event['policy_groups']:
            p, a, n = g['arrays']['destinations'].shape[:3]
            self.assertTrue(p == 1 or p * a * n <= 20000)
            self.assertEqual(g['arrays']['destinations'].dtype, np.int8)
        s.close()

    def test_int8_transport_matches_exported_tensors(self):
        s = self.session()
        event = s.prepare(64, **native_layout(self.evaluator))
        roots = s.root_items()
        scale = torch.tensor(REL_SCALE)
        for g in event['trunk_groups']:
            relations = torch.from_numpy(g['arrays']['relations'])
            for r, i in enumerate(g['indices']):
                exported = roots[i][1]['relations']
                n = exported.shape[0]
                self.assertTrue(torch.equal(relations[r, :n, :n].float(), torch.from_numpy(exported)))
                # On-device scaling equals the CPU collate scaling bit for bit.
                ours = self.evaluator.device_relations(g['arrays']['relations'])[r, :n, :n]
                self.assertTrue(torch.equal(ours, torch.from_numpy(exported) / scale))
        s.close()

    def test_bucketed_rows_equal_unpadded_single_row_evaluation(self):
        s = self.session()
        event = s.prepare(5, **native_layout(self.evaluator))
        priors, values, moves, draws = evaluate_wave(self.evaluator, event)
        self.assertTrue(all(x.flags.c_contiguous for x in (priors, values, moves, draws)))
        s.submit(event['ticket'], priors, values, moves, draws)
        roots = s.root_items()
        for i, (metadata, arrays, _, _) in enumerate(roots):
            item = {k: (v if k == 'schema' else torch.from_numpy(v)) for k, v in arrays.items()}
            with torch.no_grad():
                logits, value, raw, ml = self.model(collate([item], 'cpu'), return_wdl_logits=True, return_moves_left=True)
            a = event['counts'][i]
            self.assertLess(abs(float(value[0]) - values[i]), 1e-5)
            self.assertLess(abs(float(raw.softmax(-1)[0, 1]) - draws[i]), 1e-5)
            self.assertLess(abs(float(ml[0]) * 64 - moves[i]), 1e-4)
            if a:
                expected = logits[0, :a].softmax(-1).numpy()
                self.assertLess(np.abs(expected - priors[i, :a]).max(), 1e-5)
        s.close()

    def test_value_only_and_empty_wave_responses(self):
        s = self.session()
        try:
            event = s.prepare(5, **native_layout(self.evaluator))
            full = evaluate_wave(self.evaluator, event)
            cheap = evaluate_wave(self.evaluator, dict(event, counts=[0] * len(event['counts']), policy_groups=[]))
            self.assertEqual(cheap[0].shape, (len(event['counts']), 0))
            for a, b in zip(full[1:], cheap[1:]):
                np.testing.assert_array_equal(a, b)
            empty = evaluate_wave(self.evaluator, dict(counts=[], trunk_groups=[], policy_groups=[]))
            self.assertEqual([x.size for x in empty], [0, 0, 0, 0])
            self.assertTrue(all(x.dtype == np.float32 and x.flags.c_contiguous for x in empty))
        finally:
            s.close()

    def test_compact_policy_transport_preserves_features_responses_and_tree(self):
        from policy_transport import dense_policy_arrays
        raw, compact = self.session(), self.session()
        layout = native_layout(self.evaluator)
        try:
            events = [raw.prepare(5, **layout), compact.prepare(5, **layout, compact_policy=True)]
            for wave in range(8):
                a, b = events
                self.assertEqual(a['counts'], b['counts'])
                self.assertEqual(len(a['policy_groups']), len(b['policy_groups']))
                for x, y in zip(a['policy_groups'], b['policy_groups']):
                    self.assertEqual(x['indices'], y['indices'])
                    self.assertEqual(y['arrays']['destinations'].shape[-1], 5)
                    restored = dense_policy_arrays(y['arrays'])
                    for key in ('actions', 'from_indices', 'action_mask', 'destination_approach'):
                        np.testing.assert_array_equal(x['arrays'][key], restored[key])
                    expected = self.evaluator.device_relations(x['arrays']['destinations'])
                    decoded = self.evaluator.device_relations(restored['destinations'])
                    self.assertTrue(torch.equal(expected, decoded), 'relative features or zero padding changed')
                for session, event in zip((raw, compact), events):
                    response = evaluate_wave(self.evaluator, event)
                    if session is raw:
                        reference = response
                    else:
                        for x, y in zip(reference, response):
                            np.testing.assert_array_equal(x, y)
                    session.submit(event['ticket'], *response)
                if wave == 0:
                    for session in (raw, compact):
                        session.begin(8, session.root_priors())
                if wave > 0 and a['done']:
                    break
                events = [raw.advance(5, **layout), compact.advance(5, **layout, compact_policy=True)]
            records = json.loads(raw.root_records(None))
            self.assertGreater(sum(r['n'] for r in records), 0)
            self.assertEqual(records, json.loads(compact.root_records(None)))
        finally:
            raw.close()
            compact.close()

    def test_replace_roots_loads_new_games_transactionally(self):
        s = self.session()
        e = s.prepare(64, **native_layout(self.evaluator))
        p, v, m, d = evaluate_wave(self.evaluator, e)
        s.submit(e['ticket'], p, v, m, d)
        before = json.loads(s.roots())
        with self.assertRaises(ValueError):
            s.replace_roots(json.dumps([None] * (len(self.starts) - 1)))
        bad = [None] * len(self.starts)
        bad[3] = {'pieces': [], 'turn': 'white'}
        with self.assertRaises(ValueError):
            s.replace_roots(json.dumps(bad))
        self.assertEqual(json.loads(s.roots()), before)
        replacement = [None] * len(self.starts)
        replacement[2] = STARTS[0]
        s.replace_roots(json.dumps(replacement))
        after = json.loads(s.roots())
        self.assertEqual(after[2]['n'], 0)
        self.assertEqual(after[0], before[0])
        s.close()


if __name__ == '__main__':
    unittest.main()
