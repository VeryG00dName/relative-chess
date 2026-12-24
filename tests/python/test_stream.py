"""CPU checks of continuous carry-over self-play (no CUDA context).

The row-wise evaluator makes each prediction depend only on its own position,
so any slot/lane schedule must give each game (by global index) the same
moves: a game seen in two schedules has one move list a prefix of the other's.
Carry-over through the persisted in-flight files must equal in-memory carry.
"""
import json
import os
import random
import sys
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from gpu_model import Evaluator, ModelConfig, RelativeTransformer, REL_SCALE  # noqa: E402
from gpu_native import NativeRules  # noqa: E402
from gpu_stream import collect, select_move, temperature  # noqa: E402
from gpu_train import load_inflight, save_inflight  # noqa: E402
from study import Engine, binary_path  # noqa: E402

STARTS = json.loads((ROOT / 'curricula/diverse-mates-v3/starts.json').read_text())


class RowwiseEvaluator(Evaluator):
    """Evaluates every row alone and unpadded: outputs are batch-invariant."""

    def __init__(self, model, fail_after=None):
        super().__init__(model, 'cpu', False)
        self.fail_after = fail_after
        self.scale = torch.tensor(REL_SCALE)

    @torch.inference_mode()
    def evaluate_bucketed(self, event):
        with self.lock:
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after:
                raise RuntimeError('injected evaluator failure')
        counts = event['counts']
        priors = np.zeros((len(counts), max(counts, default=0)), np.float32)
        values = np.zeros(len(counts), np.float32)
        moves = np.zeros(len(counts), np.float32)
        draws = np.zeros(len(counts), np.float32)
        policy = {i: (g, r) for g in event['policy_groups'] for r, i in enumerate(g['indices'])}
        for g in event['trunk_groups']:
            a = g['arrays']
            for r, i in enumerate(g['indices']):
                n = int(a['piece_mask'][r].sum())
                batch = {'pieces': torch.from_numpy(a['pieces'][r:r + 1, :n]),
                         'relations': torch.from_numpy(a['relations'][r:r + 1, :n, :n]).float() / self.scale,
                         'proximity': torch.from_numpy(a['proximity'][r:r + 1, :n, :n]),
                         'global': torch.from_numpy(a['global'][r:r + 1]),
                         'piece_mask': torch.ones(1, n, dtype=torch.bool)}
                if i in policy:
                    pg, pr = policy[i]
                    pa, k = pg['arrays'], counts[i]
                    batch.update(actions=torch.from_numpy(pa['actions'][pr:pr + 1, :k]),
                                 destinations=torch.from_numpy(pa['destinations'][pr:pr + 1, :k, :n]).float() / self.scale,
                                 destination_approach=torch.from_numpy(pa['destination_approach'][pr:pr + 1, :k, :n]),
                                 from_indices=torch.from_numpy(pa['from_indices'][pr:pr + 1, :k]),
                                 action_mask=torch.ones(1, k, dtype=torch.bool))
                    logits, value, raw, m = self.model(batch, return_wdl_logits=True, return_moves_left=True)
                    priors[i, :k] = logits.softmax(-1)[0].numpy()
                else:
                    _, value, raw, m = self.model(batch, value_only=True, return_wdl_logits=True, return_moves_left=True)
                values[i] = float(value[0])
                moves[i] = float(m[0]) * 64
                draws[i] = float(raw.softmax(-1)[0, 1])
        with self.lock:
            self.positions += len(counts)
        return priors, values, moves, draws


def small_model(seed):
    torch.manual_seed(seed)
    return RelativeTransformer(ModelConfig(width=32, layers=1, heads=2, template_dim=8, policy_dim=16,
                                           policy_heads=2, policy_head_dim=4, policy_value_dim=4)).eval()


class StreamTest(unittest.TestCase):
    def test_visit_ties_anchor_cutoffs_on_search_utility_then_prior(self):
        self.assertEqual(select_move([5,5],random.Random(1),0,values=[.1,.8],priors=[.9,.1]),1)
        self.assertEqual(select_move([5,5],random.Random(1),0,priors=[.1,.9]),1)
        for seed in range(30):
            self.assertIn(select_move([5,5,5],random.Random(seed),1,values=[.1,.8,.75],value_cutoff=.1),(1,2))
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.engine = Engine(binary_path())
        cls.model = small_model(1)
        cls.starts = [deepcopy(s) for s in STARTS[:6]]
        presets = {p['id']: p['position'] for p in cls.engine.request('presets')['presets']}
        cls.long_starts = [presets['mate'], presets['classical'], presets['mate'], presets['open']]

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def round(self, carried=(), next_index=0, slots=4, lanes=1, target=40, max_plies=10, evaluator=None,
              round_number=1, stop=None, progress=None, starts=None, **search):
        return collect(starts or self.starts, NativeRules(self.engine, 42, True), evaluator or RowwiseEvaluator(self.model),
                       carried=list(carried), next_index=next_index, target_positions=target, simulations=6,
                       round_number=round_number, seed=7, slots=slots, lanes=lanes, max_plies=max_plies,
                       noise=.25, noise_alpha_scale=10.83, temperature_plies=4, inference_batch_size=5,
                       stop=stop, progress=progress, progress_seconds=0., **search)

    def test_playout_caps_draw_aware_search_and_diagnostics(self):
        search = dict(fast_visits=3, full_probability=.4, root_policy_temperature=1.25, draw_score=-.1,
                      twofold_draw=True)
        runs = [self.round(slots=s, lanes=l, target=20, **search) for s, l in ((4, 1), (5, 2))]
        reference = self.moves_by_game(*runs[0][:2])
        other = self.moves_by_game(*runs[1][:2])
        for index in set(reference) & set(other):  # still independent of slots and lanes
            shorter = min(len(reference[index]), len(other[index]))
            self.assertEqual(reference[index][:shorter], other[index][:shorter], f'game {index}')
        finished, in_flight, _, c = runs[0]
        rows = [r for g, _ in finished for r in g.rows if not r['terminal']]
        full = [r for r in rows if r['full_search']]
        fast = [r for r in rows if not r['full_search']]
        self.assertTrue(full and fast)
        self.assertTrue(all(r['policy'] and r['action_digest'] and r['visits'] == 6 for r in full))
        self.assertTrue(all(not r['policy'] and r['action_digest'] is None and r['visits'] == 3 for r in fast))
        self.assertEqual(c['admitted_policy_positions'], len(full))  # only full searches are policy targets
        d = c['diagnostics']
        pending = [r for g in in_flight for r in g.rows]
        self.assertEqual(d['full_searches'] + d['fast_searches'], len(rows) + len(pending))
        self.assertEqual(d['moves'], sum(d.get(f'moves_{k}', 0) for k in 'KQRBNP'))  # unmoved kinds are absent
        self.assertLessEqual(d['checks'], d['moves'])

    def test_gumbel_search_targets_moves_and_layout_independence(self):
        search = dict(search='gumbel', gumbel_considered=4, gumbel_leaves=3, draw_score=-.1, twofold_draw=True)
        runs = [self.round(slots=s, lanes=l, target=20, **search) for s, l in ((4, 1), (5, 2))]
        reference = self.moves_by_game(*runs[0][:2])
        other = self.moves_by_game(*runs[1][:2])
        for index in set(reference) & set(other):  # independent of slots and lanes
            shorter = min(len(reference[index]), len(other[index]))
            self.assertEqual(reference[index][:shorter], other[index][:shorter], f'game {index}')
        finished, in_flight, _, c = runs[0]
        rows = [r for g, _ in finished for r in g.rows if not r['terminal']]
        self.assertTrue(rows)
        for r in rows:
            # Every move is a full search whose target is the dense improved policy.
            self.assertTrue(r['full_search'] and r['action_digest'] and r['visits'] == 6)
            self.assertEqual(len(r['policy']), r['action_count'])
            self.assertAlmostEqual(sum(r['policy']), 1., places=5)
            self.assertTrue(all(p > 0 for p in r['policy']))
            self.assertEqual(r['search']['kind'], 'gumbel')
            self.assertEqual(r['search']['considered'], min(4, r['action_count']))
            self.assertEqual(r['retained_visits'], 0)  # fresh trees: no reuse
        self.assertEqual(c['admitted_policy_positions'], len(rows))
        d = c['diagnostics']
        self.assertEqual(d.get('fast_searches', 0), 0)

    def test_gumbel_target_scale_softens_targets_without_changing_play(self):
        from gpu_stream import scaled_target
        prior = np.array([.5, .3, .15, .05])
        sigma = np.array([2., -1., 4., 0.])
        improved = prior * np.exp(sigma) / (prior * np.exp(sigma)).sum()
        np.testing.assert_allclose(scaled_target(improved, prior, 1.), improved)
        np.testing.assert_allclose(scaled_target(improved, prior, 0.), prior)
        soft = prior * np.exp(.25 * sigma)
        np.testing.assert_allclose(scaled_target(improved, prior, .25), soft / soft.sum())
        search = dict(search='gumbel', gumbel_considered=4, gumbel_leaves=3)
        sharp, softer = (self.round(slots=4, target=20, gumbel_target_scale=t, **search) for t in (1., .25))
        rows = lambda run: {(r['game'], r['ply']): r for g, _ in run[0] for r in g.rows if not r['terminal']}
        a, b = rows(sharp), rows(softer)
        self.assertEqual(self.moves_by_game(*sharp[:2]), self.moves_by_game(*softer[:2]))  # same games
        self.assertEqual(a.keys(), b.keys())
        entropy = lambda r: float(-(np.asarray(r['policy']) * np.log(np.maximum(r['policy'], 1e-30))).sum())
        self.assertTrue(all(entropy(b[k]) >= entropy(a[k]) - 1e-5 for k in a))
        self.assertTrue(any(entropy(b[k]) > entropy(a[k]) + 1e-3 for k in a))

    @staticmethod
    def moves_by_game(finished, in_flight):
        result = {g.index: list(g.moves) for g, _ in finished}
        result.update({g.index: list(g.moves) for g in in_flight})
        return result

    def test_games_do_not_depend_on_slots_or_lanes(self):
        runs = [self.round(slots=s, lanes=l) for s, l in ((4, 1), (3, 1), (6, 2), (5, 2))]
        reference = self.moves_by_game(*runs[0][:2])
        for finished, in_flight, _, _ in runs[1:]:
            other = self.moves_by_game(finished, in_flight)
            for index in set(reference) & set(other):
                a, b = reference[index], other[index]
                shorter = min(len(a), len(b))
                self.assertEqual(a[:shorter], b[:shorter], f'game {index}')

    def test_accounting_labels_and_starts(self):
        finished, in_flight, next_index, c = self.round(slots=4, lanes=2, target=40)
        self.assertGreaterEqual(c['admitted_policy_positions'], 40)
        self.assertEqual(c['admitted_policy_positions'], sum(bool(r['policy']) for g, _ in finished for r in g.rows))
        self.assertEqual(c['finished_games'] + c['carried_out_games'], next_index)
        self.assertEqual(len({g.index for g, _ in finished} | {g.index for g in in_flight}), next_index)
        for g, record in finished:
            self.assertEqual(g.start, self.starts[g.index % len(self.starts)])
            self.assertEqual(record['plies'], len(g.moves))
            if record['capped']:
                self.assertEqual(len(g.moves), 10)
                self.assertTrue(all(r['value'] is None and not r['terminal'] for r in g.rows))
                self.assertTrue(all(r.get('moves_left') is None for r in g.rows))
            else:
                w = record['status']['winner']
                self.assertTrue(g.rows[-1]['terminal'])
                for r in g.rows:
                    self.assertEqual(r['value'], 0 if w is None else 1 if w == r['position']['turn'] else -1)
                    self.assertEqual(r['moves_left'], record['plies'] - r['ply'])
                self.assertEqual(g.rows[-1]['moves_left'], 0)
        for g in in_flight:
            self.assertTrue(all(r['value'] is None for r in g.rows))
            self.assertEqual(len(g.rows), len(g.moves))

    def test_persisted_carry_over_equals_in_memory_carry(self):
        long = dict(slots=4, target=12, max_plies=40, starts=self.long_starts)
        finished, in_flight, next_index, _ = self.round(**long)
        self.assertTrue(in_flight)
        with tempfile.TemporaryDirectory() as directory:
            record = save_inflight(Path(directory), 1, deepcopy(in_flight), directory)
            restored = load_inflight(record)
        self.assertEqual([g.state() for g in restored], [g.state() for g in in_flight])
        a = self.round(carried=deepcopy(in_flight), next_index=next_index, round_number=2, **long)
        b = self.round(carried=restored, next_index=next_index, round_number=2, **long)
        key = lambda run: (self.moves_by_game(run[0], run[1]),
                           sorted((r['game'], r['ply'], r['value'], tuple(r['policy']))
                                  for g, _ in run[0] for r in g.rows))
        self.assertEqual(key(a), key(b))
        # Carried games resume first and keep their earlier rows and moves.
        resumed = {g.index: g for g, _ in a[0]} | {g.index: g for g in a[1]}
        for g in in_flight:
            self.assertEqual(resumed[g.index].moves[:len(g.moves)], g.moves)
            self.assertEqual(resumed[g.index].rows[0]['generated_round'], g.rows[0]['generated_round'])

    def test_errors_and_stop_propagate(self):
        with self.assertRaisesRegex(RuntimeError, 'injected evaluator failure'):
            self.round(slots=4, lanes=2, evaluator=RowwiseEvaluator(self.model, fail_after=3))
        with self.assertRaises(KeyboardInterrupt):
            self.round(slots=4, lanes=2, stop=lambda: True)
        self.assertEqual([t.name for t in threading.enumerate() if t.name.startswith('selfplay-lane')], [])

    def test_temperature_and_selection(self):
        self.assertEqual(temperature(0, 1., .3, 30), 1.)
        self.assertAlmostEqual(temperature(15, 1., .3, 30), .65)
        self.assertEqual(temperature(30, 1., .3, 30), 0.)
        self.assertEqual(temperature(500, 1., .3, 30, final=.3), .3)  # floor holds for the whole game
        rng = random.Random(1)
        self.assertEqual(select_move([1, 5, 1], rng, 0.), 1)
        picks = {select_move([1, 5, 1], rng, 1., visit_offset=1) for _ in range(200)}
        self.assertEqual(picks, {1})  # one-visit exploration children never sampled
        picks = {select_move([3, 5, 1], rng, 1., visit_offset=1) for _ in range(400)}
        self.assertEqual(picks, {0, 1})
        # Value cutoff (Lc0): child 0 is 0.3 worse than the most-visited child, so never sampled.
        values = [.1, .4, .35]
        picks = {select_move([4, 5, 4], rng, 1., 1, values, value_cutoff=.2) for _ in range(400)}
        self.assertEqual(picks, {1, 2})
        self.assertEqual({select_move([4, 5, 4], rng, 1., 1, values, 0.) for _ in range(400)}, {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
