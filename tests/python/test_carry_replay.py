"""Carried replay keeps exact positions/targets and each row's resolver seed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import relative_chess_native as native
from carry_replay import carry
from gpu_replay_store import load_rows, save_rows
from study import Engine, binary_path


def open_rook_position():
    engine = Engine(binary_path())
    try:
        classical = next(p['position'] for p in engine.request('presets')['presets'] if p['id'] == 'classical')
    finally:
        engine.close()
    # Pawnless classical setup: open lines for every slider, ample mating material.
    return dict(classical, pieces=[p for p in classical['pieces'] if p['kind'] != 'P'], history=[], history_squares=[])


class CarryReplayTest(unittest.TestCase):
    def test_encoder_uses_each_rows_recorded_resolver_seed(self):
        from gpu_train import Encoder
        position = open_rook_position()
        request = json.dumps([{'position': position, 'value_only': False}])
        (digest, count, recorded), = native.encode_rows(request, 11, 1)
        (_, _, other), = native.encode_rows(request, 12, 1)
        # Action ids (and so digests) do not depend on the seed, but the chosen
        # representatives and their destination features do: the digest check
        # alone cannot catch a row re-encoded with the wrong seed.
        self.assertFalse(torch.equal(torch.from_numpy(recorded['destinations']), torch.from_numpy(other['destinations'])))
        row = dict(position=position, policy=[1. / count] * count, action_digest=digest, game=0, ply=0)
        carried, own = Encoder(12, 1)([dict(row, resolver_seed=11), row], False)
        self.assertTrue(torch.equal(carried['input']['destinations'], torch.from_numpy(recorded['destinations'])))
        self.assertTrue(torch.equal(own['input']['destinations'], torch.from_numpy(other['destinations'])))

    def test_carry_keeps_ordinary_rows_and_retags_them(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            rows = [dict(position=open_rook_position(), policy=[.5, .5], value=1., ply=i, game=1, admitted_round=4,
                         episode_id='src#game-1', action_digest='x') for i in range(3)]
            rows.append(dict(rows[0], data_source='endgame', episode_id='src#game-2'))
            rows.append(dict(rows[0], ply=9, resolver_seed=3, carried_from='older-run'))  # carried by the source run
            shard = temp / 'selfplay-0004.rows.pt'
            save_rows(shard, rows)
            checkpoint = temp / 'model-0004.pt'
            torch.save(dict(run_configuration=dict(seed=7), replay_files=[str(shard)], iteration=4), checkpoint)
            out = temp / 'carried' / 'replay.rows.pt'
            result = carry(checkpoint, out)
            self.assertEqual((result['rows'], result['resolver_seed']), (4, 7))
            carried = load_rows(out)
            self.assertEqual([r['admitted_round'] for r in carried], [0, 0, 0, 0])
            self.assertEqual({r['source_admitted_round'] for r in carried}, {4})
            self.assertEqual([r['resolver_seed'] for r in carried], [7, 7, 7, 3])
            self.assertEqual(carried[-1]['carried_from'], 'older-run')
            self.assertTrue(all(r.get('data_source') != 'endgame' for r in carried))
            self.assertEqual(carried[0]['policy'].tolist(), [.5, .5])
            with self.assertRaises(FileExistsError):
                carry(checkpoint, out)
            shard.write_bytes(shard.read_bytes() + b'tampered')
            with self.assertRaises(ValueError):
                carry(checkpoint, temp / 'other.rows.pt')


if __name__ == '__main__':
    unittest.main()
