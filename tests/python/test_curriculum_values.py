"""Curriculum value labels come only from certified results or exact terminal verdicts."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from endgame_curriculum import (EndgameBook, load_solver_proofs, position_key, solve_curriculum_positions,
                                withhold_unproved_values)
from gpu_replay import ReplaySampler
from gpu_targets import value_target


def position(x, turn='white'):
    return dict(turn=turn, pieces=[dict(id=0, kind='K', color='black', at=dict(x=0, y=0)),
                                   dict(id=1, kind='R', color='white', at=dict(x=x, y=1)),
                                   dict(id=2, kind='K', color='white', at=dict(x=90, y=90))])


def proof(x, nodes=2):
    """Attacker (white) to move at the root, defender replies below it."""
    return dict(seed=7, attacker='white', root=0,
                nodes=[dict(position=position(x + i, 'white' if i % 2 == 0 else 'black'), plies_bound=nodes - i,
                            edges=[dict(mv=dict(src=i))] if i < nodes - 1 else []) for i in range(nodes)])


def book(proofs=()):
    b = EndgameBook.__new__(EndgameBook)
    b.manifest, b.entries, b.indices = dict(seed=7, oracle_binary='solver'), {}, {}
    b.add_verified(list(proofs))
    return b


class FakeOracle:
    """Proves positions whose rook file is a multiple of 10; records verifications."""
    verified = []

    def __init__(self, binary):
        self.binary = binary

    def request(self, **request):
        if request.get('op') == 'verify':
            FakeOracle.verified.append(request['certificate']['nodes'][0]['position']['pieces'][1]['at']['x'])
            return dict(ok=True)
        x = request['position']['pieces'][1]['at']['x']
        if x % 10:
            return dict(status='unknown', certificate=None)
        certificate = proof(x, 1)
        certificate['nodes'][0]['position'] = request['position']
        return dict(status='proven_win', certificate=certificate)

    def close(self):
        pass


def row(x, ply, value, source='endgame', **extra):
    return dict(dict(position=position(x), ply=ply, value=value, policy=[1.], data_source=source,
                     episode_id=f'{source}#{x}'), **extra)


class CurriculumValuesTest(unittest.TestCase):
    def test_withholding_keeps_certified_terminal_and_ordinary_labels(self):
        rows = [row(1, 3, 0.), row(2, 0, 0., oracle=dict(value=1., proof_sha256='a' * 64)),
                row(3, 9, 0., terminal=True), row(4, 5, 0., source='normal'), row(5, 7, None)]
        self.assertEqual(withhold_unproved_values(rows), 1)
        self.assertIsNone(rows[0]['value'])
        self.assertEqual((rows[0]['observed_value'], rows[0]['value_withheld']), (0., 'unproved_curriculum'))
        self.assertEqual([r['value'] for r in rows[1:]], [0., 0., 0., None])

    def test_certified_rows_form_consistent_value_episodes(self):
        b = book([proof(10, 3), proof(40, 2)])
        rows = b.certified_rows()
        self.assertEqual(len(rows), 5)
        self.assertEqual(sorted(r['value'] for r in rows), [-1., -1., 1., 1., 1.])
        self.assertTrue(all(value_target(r) == r['value'] and not r['policy'] for r in rows))
        sampler = ReplaySampler(rows)
        self.assertEqual(sorted(sampler.outcomes), ['white', 'white'])

    def test_curriculum_value_draws_never_reach_unproved_positions(self):
        b = book([proof(10, 3)])
        normal = [row(100 + i, i, 1., source='normal', episode_id='n#0') for i in range(40)]
        played = [row(200 + i, i, 0.) for i in range(30)]
        withhold_unproved_values(played)
        sampler = ReplaySampler(normal + played + b.certified_rows())
        batch = sampler.value_batch(4000, random.Random(3), 'sqrt', endgame_fraction=.25)
        curriculum = [r for r in batch if r.get('data_source') == 'endgame']
        self.assertGreater(len(curriculum), 800)
        self.assertTrue(all(r.get('certified_only') for r in curriculum))
        self.assertNotIn(0., {value_target(r) for r in curriculum})

    def test_solver_pass_verifies_and_adds_only_early_uncertified_positions(self):
        FakeOracle.verified = []
        b = book([proof(5, 1)])
        rows = [row(5, 0, 0.), row(10, 2, 0.), row(11, 3, 0.), row(20, 12, 0.),
                row(30, 1, 0., terminal=True), row(40, 1, 0., source='normal')]
        certificates, stats = solve_curriculum_positions(b, rows, max_ply=10, workers=2, limits=dict(max_ms=1),
                                                         verifier='verifier', oracle_factory=FakeOracle)
        self.assertEqual((stats['attempted'], stats['proved']), (2, 1))
        self.assertEqual(FakeOracle.verified, [10])
        self.assertIn(position_key(position(10)), b.entries)
        with tempfile.TemporaryDirectory() as out:
            (Path(out) / 'solver-proofs-0001.json').write_text(json.dumps(dict(certificates=certificates)))
            (Path(out) / 'solver-proofs-0002.json').write_text(json.dumps(dict(certificates=[proof(70, 1)])))
            fresh = book()
            self.assertEqual(load_solver_proofs(fresh, out, 1, 'verifier', oracle_factory=FakeOracle), 1)
            self.assertEqual(set(fresh.entries), {position_key(position(10))})


if __name__ == '__main__':
    unittest.main()
