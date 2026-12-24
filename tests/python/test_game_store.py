"""Compact game segments (scripts/game_store.py) and the game-counted window (experiments/by_games/loop.py), on real rows."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'experiments/by_games')]
import corpus_training  # noqa: E402
from carry_replay import source_rows  # noqa: E402
from game_store import GameStore, add, make_dictionary, searched_wdl  # noqa: E402
from gpu_targets import search_wdl  # noqa: E402
from mirror_corpus import mirror_rows  # noqa: E402

SHARD = ROOT / 'runs/rebuild-v7-lines-values-20261221/training/selfplay-0066.rows.pt'
SEED = 20261028


@unittest.skipUnless(SHARD.exists(), 'needs a self-play shard')
class TestGameStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = source_rows(SHARD)[0]
        games = list(dict.fromkeys(r['episode_id'] for r in rows))[:6]
        cls.rows = [r for r in rows if r['episode_id'] in games][:900]
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name)
        make_dictionary(cls.path, cls.rows)
        cls.mirror = {i: (d, o) for i, d, o in mirror_rows(cls.rows, seed=SEED)[0]}
        half = len(cls.rows) // 2
        cls.half = half
        add(cls.path, 'a', cls.rows[:half], SEED, {i: v for i, v in cls.mirror.items() if i < half})
        add(cls.path, 'b', cls.rows[half:], SEED, {i - half: v for i, v in cls.mirror.items() if i >= half})
        cls.store = GameStore(cls.path, ['a', 'b'])

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_rows_come_back(self):
        self.assertEqual(len(self.store), len(self.rows))
        for i, want in enumerate(self.rows):
            got = self.store.row(i)
            self.assertEqual(json.loads(got['position_json']), want['position'])
            self.assertEqual((got['value'], got['ply'], got['action_digest']), (want['value'], want['ply'], want['action_digest'] or ''))
            self.assertEqual(len(got['policy']), len(want['policy']))
            if len(want['policy']):  # a final position has none
                self.assertLess(float((got['policy'] - want['policy']).abs().max()), 1e-3)
                self.assertAlmostEqual(float(got['policy'].sum()), 1., places=5)
            if want.get('children'):
                np.testing.assert_allclose(got['searched'], search_wdl(want, 16), atol=1e-3)

    def test_both_copies_encode_to_their_recorded_moves(self):
        """encode() raises when a row's moves, or their order, are not the recorded ones."""
        rows = [self.store.row(i, reflect) for i in range(0, len(self.store), 9) for reflect in (False, True)]
        self.assertGreater(sum(r['mirrored'] for r in rows), 20)
        corpus_training.encode(rows, True, 2, lines=True)

    def test_every_position_once_a_pass(self):
        n = len(self.store.policy_rows)
        seen = np.concatenate([self.store.policy_batch(k, 100, 3) for k in range(n // 100)])
        self.assertEqual(len(set(seen.tolist())), len(seen))
        again = GameStore(self.path, ['a', 'b']).policy_batch(2, 100, 3)
        np.testing.assert_array_equal(again, seen[200:300])

    def test_game_weights(self):
        rng = np.random.default_rng(0)
        for power in (0., .5, 1.):
            games = self.store.game[self.store.value_batch(40000, rng, power)]
            ids, rows = np.unique(self.store.game, return_counts=True)
            want = rows.astype(float) ** power / (rows.astype(float) ** power).sum()
            np.testing.assert_allclose([np.mean(games == g) for g in ids], want, atol=.012)

    def test_estimated_search_value(self):
        """Older rows have no per-move values; the estimate is a distribution close to the recorded one."""
        gaps = []
        for r in self.rows:
            if r.get('children') and search_wdl(r, 16):
                old = searched_wdl({k: v for k, v in r.items() if k != 'children'})
                self.assertAlmostEqual(sum(old), 1., places=6)
                self.assertGreaterEqual(min(old), 0.)
                want = search_wdl(r, 16)
                gaps.append(abs((old[2] - old[0]) - (want[2] - want[0])))
        self.assertLess(np.mean(gaps), .1)

    def test_window_counts_games(self):
        from loop import choose_window
        found = [(1., 'old', 500, 9), (2., 'mid', 300, 9), (3., 'new', 200, 9), (4., 'fresh', 50, 9)]
        self.assertEqual(choose_window(found, {'fresh'}, 400), ['mid', 'new', 'fresh'])
        self.assertEqual(choose_window(found, {'fresh'}, 10), ['fresh'])
        self.assertEqual(choose_window(found, {'mid', 'fresh'}, 10), ['mid', 'fresh'])  # no new game is skipped


if __name__ == '__main__':
    unittest.main()
