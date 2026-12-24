"""Search values in the teacher's value target."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))


class SearchValueTargetTests(unittest.TestCase):
    """gpu_targets.search_wdl / blended_wdl."""

    def row(self, **extra):
        return dict(value=1., children=dict(index=[3, 7, 9], visits=[40, 400, 400], value=[.9, .2, -.1], draw=[.05, .5, .3]),
                    **extra)

    def test_best_move_is_the_most_visited_then_the_higher_value(self):
        from gpu_targets import search_wdl
        loss, draw, win = search_wdl(self.row())
        self.assertAlmostEqual(draw, .5)
        self.assertAlmostEqual(win - loss, .2)
        self.assertAlmostEqual(loss + draw + win, 1.)
        self.assertIsNone(search_wdl(self.row(), min_visits=401))
        self.assertIsNone(search_wdl(dict(value=1.)))

    def test_blend_keeps_outcomes_and_certificates(self):
        from gpu_targets import blended_wdl
        self.assertEqual(blended_wdl(self.row(), 0.), (0., 0., 1.))
        self.assertEqual(blended_wdl(dict(value=-1.), .5), (1., 0., 0.))
        half = blended_wdl(self.row(), .5)
        self.assertAlmostEqual(half[1], .25)
        self.assertAlmostEqual(half[2] - half[0], .6)
        certified = self.row(oracle=dict(value=1., proof_sha256='0' * 64))
        self.assertEqual(blended_wdl(certified, .5), (0., 0., 1.))


if __name__ == '__main__':
    unittest.main()
