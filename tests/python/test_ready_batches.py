"""experiments/by_games/ready.py gives the losses, gradients and labels of the trainers it replaces."""
from pathlib import Path
import os
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), os.environ.get('BY_GAMES', str(ROOT / 'experiments/by_games'))]
import corpus_training  # noqa: E402
import ready  # noqa: E402
import train  # noqa: E402

STORE = ROOT / 'runs/games-20261222'
OPTIONS = dict(seed=5, mirror=.5, batch=20, results=10, game_power=.5, searched_share=.5, threads=2, models=dict(
    student=dict(micro=8, tokens=False, token_multiple=0, reads_moves=False),
    teacher=dict(micro=4, tokens=True, token_multiple=16, reads_moves=True),
    by_size=dict(work=1.5e6, most=8, fixed=2e5, linear=300., tokens=True, token_multiple=16, reads_moves=True),
    fewer_moves=dict(work=1.5e6, most=8, fixed=2e5, linear=300., tokens=True, token_multiple=16, reads_moves=True, share=.25)))


@unittest.skipUnless((STORE / 'v8-0090').exists(), 'needs the game store')
class TestReady(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.rows = ready.rows_of((STORE, ['v8-0090']), 3, OPTIONS)
        self.tree = self.step()

    def step(self):
        block, table = ready.flatten(ready.group(*self.rows, OPTIONS['models']))
        return ready.unflatten(torch.from_numpy(block), table)

    def test_padding_is_collate(self):
        from gpu_model import collate
        for name, m in OPTIONS['models'].items():
            for kind, rows in zip(('policy', 'value'), self.rows):
                for part, got in ready.groups(self.tree, name, kind, m):
                    chosen = [rows[i] for i in part]
                    full = kind == 'policy' or m['reads_moves']
                    items = [r['input'] if full else {k: v for k, v in r['input'].items() if k in corpus_training.STATE_KEYS}
                             | {'actions': [], 'destinations': [], 'from_indices': []} for r in chosen]
                    want = collate(items, 'cpu', m['token_multiple'])
                    for key in want:
                        if key in got:
                            self.assertTrue(torch.equal(got[key], want[key]), (name, kind, key))
                        else:  # inputs only the move head reads
                            self.assertEqual(kind, 'value')

    def compare(self, kind, name=None, moves=None):
        model, batch, values = train.fresh(kind, 'cpu'), *self.rows
        batch, name = batch[:moves], name or kind
        model.token_multiple = OPTIONS['models'][kind]['token_multiple']
        want, metric = corpus_training.grouped_loss(model, batch, 'cpu', False, values, OPTIONS['models'][kind]['micro'], backward=True,
                                                    value_weight=1., moves_left_weight=.5)
        gradients = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        policy, value, moves = ready.losses(model, self.tree, name, OPTIONS['models'][name], False)
        for got, key in ((policy, 'policy'), (value, 'value'), (moves, 'moves_left')):
            self.assertAlmostEqual(got.item(), metric[key], places=4)
        found = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        self.assertEqual(set(found), set(gradients))
        gap = sum((found[n] - g).square().sum() for n, g in gradients.items()).sqrt()
        size = sum(g.square().sum() for g in gradients.values()).sqrt()
        self.assertLess(float(gap / size), 1e-3)

    def test_student(self):
        self.compare('student')

    def test_teacher(self):
        self.compare('teacher')

    def test_teacher_in_batches_by_size(self):
        self.compare('teacher', 'by_size')

    def test_teacher_with_a_quarter_of_the_moves(self):
        self.compare('teacher', 'fewer_moves', OPTIONS['batch'] // 4)

    def test_split(self):
        import itertools
        import numpy as np
        m = dict(work=4e5, most=5, fixed=3e4, linear=100., token_multiple=16)
        width = lambda t: -(-t // 16) * 16
        def cost(tokens, cuts):
            parts = [(b - a, width(tokens[b - 1])) for a, b in zip(cuts, cuts[1:])]
            good = all(2 <= k and (k <= 3 or k <= 5 and k * t * t <= 4e5) for k, t in parts)
            return sum(3e4 + k * (t * t + 100 * t) for k, t in parts) if good else np.inf
        rng = np.random.default_rng(1)
        for n in (2, 3, 4, 5, 7, 11):
            tokens = sorted(rng.integers(20, 500, n).tolist())
            every = [cost(tokens, (0, *c, n)) for r in range(n) for c in itertools.combinations(range(1, n), r)]
            cuts = ready.split(tokens, m)
            self.assertEqual((cuts[0], cuts[-1]), (0, n))
            self.assertAlmostEqual(cost(tokens, cuts), min(every))

    def test_labels_by_size(self):
        self.test_labels('by_size')

    def test_labels(self, name='teacher'):
        """Against LoopTeacher.label, whose value labels start from the bare result (the searched part is added back here)."""
        from types import SimpleNamespace
        from teacher_loop import LoopTeacher
        batch, values = self.rows
        teacher = LoopTeacher.__new__(LoopTeacher)
        model = train.fresh('teacher', 'cpu').eval()
        model.token_multiple = 16
        teacher.args = SimpleNamespace(teacher_policy_weight=.5, teacher_value_weight=.5, device='cpu')
        teacher.ema, teacher.label_model, teacher.label_micro = SimpleNamespace(model=model), model, 4
        recorded = [r['wdl_target'] for r in values]
        ready.label(model, self.tree, name, OPTIONS['models'][name], False, .5, .5)
        teacher.label(batch, values, False)
        for i, r in enumerate(batch):
            n = len(r['policy'])
            torch.testing.assert_close(self.tree['policy'][i, :n], r['policy'], atol=2e-5, rtol=0)
            self.assertLess(float(self.tree['policy'][i, n:].abs().sum()), 1e-5)
        from gpu_model import MOVES_LEFT_SCALE
        for i, (r, target) in enumerate(zip(values, recorded)):
            outcome = torch.tensor([float(r['value'] < 0), float(r['value'] == 0), float(r['value'] > 0)])
            torch.testing.assert_close(self.tree['value'][i], r['wdl_target'] + .5 * (target - outcome), atol=2e-5, rtol=0)
            if self.tree['known'][i]:
                self.assertAlmostEqual(float(self.tree['moves'][i]) * MOVES_LEFT_SCALE, float(r['moves_left']), places=2)


if __name__ == '__main__':
    unittest.main()
