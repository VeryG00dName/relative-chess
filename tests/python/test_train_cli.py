"""End-to-end CPU run of gpu_train.py: rounds, new-process resume, orphan recovery.

Tiny model, few visits, eager CPU inference. Checks commit-point semantics:
the checkpoint carries EMA/optimizer/RNG/in-flight state; a resumed process
continues the same games; an uncommitted round's outputs are preserved under
orphans/ and the round is replayed from the last checkpoint.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
sys.path.insert(0, str(ROOT / 'scripts'))


class TrainCliTest(unittest.TestCase):
    def run_train(self, out, starts, *extra):
        command = [PYTHON, str(ROOT / 'scripts/gpu_train.py'), '--output', str(out), '--starts', str(starts),
                   '--device', 'cpu', '--inference-runtime', 'eager', '--no-compile-trunk', '--seed', '3',
                   '--model-config', json.dumps(dict(width=32, layers=1, heads=2, template_dim=8, policy_dim=16,
                                                     policy_heads=2, policy_head_dim=4, policy_value_dim=4)),
                   '--round-positions', '24', '--slots', '4', '--lanes', '2', '--simulations', '4',
                   '--max-plies', '30', '--batch-size', '16', '--value-batch-size', '16',
                   '--micro-batch-size', '8', '--replay-size', '512', '--search-threads', '1',
                   '--inference-batch-size', '8', '--lr-warmup', '2', *extra]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        result = subprocess.run(command, cwd=ROOT / 'scripts', env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        return result

    def test_training_state_continuation_preserves_learner_and_discards_old_data(self):
        import torch
        from study import Engine,binary_path
        engine=Engine(binary_path())
        try:mate=next(p['position'] for p in engine.request('presets')['presets'] if p['id']=='mate')
        finally:engine.close()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);starts=root/'starts.json';starts.write_text(json.dumps([mate]))
            old,new=root/'old',root/'new'
            self.run_train(old,starts,'--rounds','1')
            checkpoint=old/'model-0001.pt';original=checkpoint.read_bytes()
            source=torch.load(checkpoint,weights_only=True)
            (old/'STOP').write_text('Preserve the stopped run.\n')
            self.run_train(new,starts,'--rounds','1','--init-training-state',str(checkpoint))
            initial=torch.load(new/'model-0000.pt',weights_only=True)
            for group in ('model','ema'):
                torch.testing.assert_close(initial[group],source[group],rtol=0,atol=0)
            torch.testing.assert_close(initial['optimizer']['state'],source['optimizer']['state'],rtol=0,atol=0)
            self.assertEqual(initial['optimizer']['param_groups'],source['optimizer']['param_groups'])
            self.assertEqual(initial['updates_done'],source['updates_done'])
            self.assertEqual(initial['iteration'],0)
            self.assertEqual(initial['replay_files'],[])
            self.assertIsNone(initial['selfplay']['inflight'])
            self.assertEqual(initial['selfplay']['next_game_index'],0)
            self.assertEqual(checkpoint.read_bytes(),original)
            self.assertTrue((old/'STOP').exists())
            self.run_train(new,starts,'--rounds','1','--resume',str(new/'model-0001.pt'),
                           '--init-training-state',str(checkpoint))
            last=torch.load(new/'model-0002.pt',weights_only=True)
            self.assertGreater(last['updates_done'],source['updates_done'])
            self.assertEqual(last['iteration'],2)

    def test_move_token_model_trains_resumes_and_keeps_its_architecture(self):
        import torch
        from study import Engine, binary_path
        from gpu_model_v2 import ARCHITECTURE, MoveModelConfig, MoveTransformer, load_any
        engine = Engine(binary_path())
        try:
            presets = {p['id']: p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        with tempfile.TemporaryDirectory() as directory:
            starts = Path(directory) / 'starts.json'
            starts.write_text(json.dumps([presets['classical'], presets['open'], presets['check']]))
            torch.manual_seed(1)
            source = Path(directory) / 'moves.pt'
            MoveTransformer(MoveModelConfig(width=32, layers=2, heads=2, template_dim=8, move_layer=1, move_dim=16,
                                            move_template_dim=8, move_pool_heads=2, move_pool_head_dim=8,
                                            move_pool_value_dim=8, policy_dim=16, policy_heads=2, policy_head_dim=4,
                                            policy_value_dim=4, policy_destination_dim=8)).save(source, updates_done=5)
            out = Path(directory) / 'run'
            # The harness's tiny --model-config is for the current architecture; '{}' overrides it.
            self.run_train(out, starts, '--rounds', '2', '--init-weights', str(source), '--model-config', '{}')
            self.run_train(out, starts, '--rounds', '1', '--resume', str(out / 'model-0002.pt'), '--model-config', '{}')
            report = json.loads((out / 'report.json').read_text())
            self.assertEqual([r['iteration'] for r in report['rounds']], [1, 2, 3])
            self.assertEqual(report['initial_weights']['architecture'], ARCHITECTURE)
            last = torch.load(out / 'model-0003.pt', weights_only=True)
            self.assertEqual(last['format'], ARCHITECTURE)
            self.assertGreater(last['updates_done'], 0)
            model, _ = load_any(out / 'model-0003.pt', 'cpu')
            self.assertTrue(model.reads_moves)

    def test_warm_start_takes_weights_and_starts_fresh(self):
        import torch
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            presets = {p['id']: p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        tiny = dict(width=32, layers=1, heads=2, template_dim=8, policy_dim=16, policy_heads=2, policy_head_dim=4,
                    policy_value_dim=4)
        with tempfile.TemporaryDirectory() as directory:
            starts = Path(directory) / 'starts.json'
            starts.write_text(json.dumps([presets['mate'], presets['classical'], presets['open'], presets['check']]))
            source = Path(directory) / 'source'
            self.run_train(source, starts, '--rounds', '1', '--model-config',
                           json.dumps(dict(tiny, policy_destination_norm=False)))
            out = Path(directory) / 'warm'
            self.run_train(out, starts, '--rounds', '1', '--search', 'gumbel', '--init-weights',
                           str(source / 'model-0001.pt'), '--model-config', json.dumps(dict(tiny, policy_destination_norm=True)))
            before = torch.load(source / 'model-0001.pt', weights_only=True)
            start = torch.load(out / 'model-0000.pt', weights_only=True)
            self.assertTrue(start['config']['policy_destination_norm'])
            self.assertTrue(start['moves_left_trained'])
            self.assertEqual(start['ema']['updates'],0)
            from gpu_model import RelativeTransformer,initial_weights
            for weights in ('online','ema'):
                loaded,_=RelativeTransformer.load(out/'model-0000.pt','cpu',weights=weights)
                self.assertTrue(loaded.moves_left_trained)
                warm_again,_=initial_weights(out/'model-0000.pt','cpu',weights=weights)
                self.assertTrue(warm_again.moves_left_trained)
            for name, value in before['ema']['model'].items():
                self.assertTrue(torch.equal(value, start['model'][name]), name)
            self.assertEqual(set(start['model']) - set(before['ema']['model']),
                             {'policy.destination_norm.weight', 'policy.destination_norm.bias'})
            report = json.loads((out / 'report.json').read_text())
            self.assertTrue(report['rounds'][0]['moves_left_bonus'])
            init = report['initial_weights']
            self.assertEqual((init['weights'], init['iteration']), ('ema', 1))
            self.assertEqual(report['rounds'][0]['iteration'], 1)
            first = torch.load(out / 'model-0001.pt', weights_only=True)
            self.assertEqual(first['updates_done'], report['rounds'][0]['updates'])  # counted from zero

    def test_rounds_resume_and_orphans(self):
        import torch
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            presets = {p['id']: p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'run'
            starts = Path(directory) / 'starts.json'
            starts.write_text(json.dumps([presets['mate'], presets['classical'], presets['open'], presets['check']]))
            self.run_train(out, starts, '--rounds', '2', '--round-positions-schedule', '2:32',
                           '--max-plies-schedule', '2:34')
            report = json.loads((out / 'report.json').read_text())
            self.assertEqual([r['iteration'] for r in report['rounds']], [1, 2])
            self.assertEqual([(r['target_positions'], r['max_plies']) for r in report['rounds']], [(24, 30), (32, 34)])
            # A crash between a round's checkpoint (the commit) and the report write: the
            # checkpoint carries the round record, and reconciliation restores it exactly.
            committed = report['rounds'][-1]
            (out / 'report.json').write_text(json.dumps(dict(report, rounds=report['rounds'][:-1])))
            subprocess.run([PYTHON, str(ROOT / 'scripts/gpu_train.py'), '--reconcile-only', str(out)], check=True,
                           cwd=ROOT / 'scripts', env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True)
            self.assertEqual(json.loads((out / 'report.json').read_text())['rounds'][-1], committed)
            saved = torch.load(out / 'model-0002.pt', weights_only=True)
            self.assertEqual(saved['ema']['updates'], saved['updates_done'])
            self.assertEqual(saved['updates_done'], sum(r['updates'] for r in report['rounds']))
            inflight = saved['selfplay']['inflight']
            carried = json.loads(Path(inflight['state']).read_text())['games']
            self.assertTrue(carried, 'expected in-flight games to carry into round 3')
            for r in report['rounds']:
                self.assertGreaterEqual(r['admitted_policy_positions'], 24)
                self.assertEqual(r['updates'], r['planned_updates'])
                self.assertEqual(r['policy_sampling'], 'fresh-first')
                self.assertEqual(r['sampler']['plan']['fresh_coverage'], 1.)
                self.assertEqual(r['sampler']['plan']['fresh_policy_rows'], r['admitted_policy_positions'])
            # Uncommitted round 3 outputs (as after a crash) are preserved, not reused.
            (out / 'selfplay-0003.rows.pt').write_text('partial')
            (out / 'inflight-0003.json').write_text('{}')
            self.run_train(out, starts, '--rounds', '1', '--resume', str(out / 'model-0002.pt'),
                           '--round-positions-schedule', '2:32', '--max-plies-schedule', '2:34')
            orphan = out / 'orphans' / 'round-0003-attempt-1'
            self.assertEqual(sorted(p.name for p in orphan.iterdir()), ['inflight-0003.json', 'selfplay-0003.rows.pt'])
            report = json.loads((out / 'report.json').read_text())
            third = report['rounds'][-1]
            self.assertEqual(third['iteration'], 3)
            self.assertEqual(third['resumed_games'], len(carried))
            games = json.loads((out / 'games-0003.json').read_text())['games']
            finished = {g['game']: g for g in games}
            state3 = json.loads(Path(torch.load(out / 'model-0003.pt', weights_only=True)
                                     ['selfplay']['inflight']['state']).read_text())['games']
            still = {g['index']: g for g in state3}
            for game in carried:
                later = finished.get(game['index']) or still.get(game['index'])
                self.assertIsNotNone(later, f'carried game {game["index"]} vanished')
                self.assertEqual(later['moves'][:len(game['moves'])], game['moves'])
            # Every admitted row of round 3 belongs to a finished game, once.
            from gpu_replay_store import load_rows
            rows = load_rows(out / 'selfplay-0003.rows.pt')
            self.assertTrue(all('input' not in r and (r['terminal'] or r['action_digest']) for r in rows))
            self.assertEqual({r['game'] for r in rows}, set(finished))
            self.assertEqual(len({(r['game'], r['ply'], r['terminal']) for r in rows}), len(rows))


if __name__ == '__main__':
    unittest.main()
