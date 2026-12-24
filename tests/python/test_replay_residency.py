"""Disk-resident replay must preserve the actual training and resume stream."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
import weakref

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

import torch
from gpu_replay import ReplaySampler
from gpu_replay_store import load_rows, save_rows
from gpu_train import load_replay, release_host_memory
from tests.python import test_train_cli


def in_class(action, square):
    """Whether `square` is a destination of the action's class (its regions or its square)."""
    mv = action['mv']
    x, y = int(mv['from']['x']), int(mv['from']['y'])
    if not action['regions']:
        return (int(mv['to']['x']), int(mv['to']['y'])) == square
    for r in action['regions']:
        dx, dy = r['direction']
        step = (square[0] - x) // dx if dx else (square[1] - y) // dy
        if ((x + step * dx, y + step * dy) == square and int(r['first_step']) <= step <= int(r['last_step'])
                and step % 2 == r['step_parity']):
            return True
    return False


class ReplayResidencyTest(unittest.TestCase):
    def test_fifo_tail_does_not_pin_discarded_policy_storage(self):
        from gpu_replay_store import compact_policy_views
        column=torch.arange(100,dtype=torch.float32)
        rows=[{'policy':column[i:i+5]} for i in range(80,100,5)]
        expected=[r['policy'].clone() for r in rows]
        compact_policy_views(rows)
        for r,e in zip(rows,expected):
            self.assertTrue(torch.equal(r['policy'],e))
            self.assertEqual(r['policy'].untyped_storage().nbytes(),20*4)

    def test_loading_one_tail_row_copies_one_small_column(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'rows.pt'
            source=[dict(policy=[float(i)]*4,value=None,ply=i) for i in range(100)]
            save_rows(path,source)
            rows=load_rows(path,tail=1)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['ply'],99)
            self.assertEqual(rows[0]['policy'].untyped_storage().nbytes(),16)
    def assert_nested_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_nested_equal(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_nested_equal(x, y)
        else:
            self.assertEqual(a, b)

    def test_reload_keeps_fifo_files_targets_and_sample_streams(self):
        from collections import deque
        with tempfile.TemporaryDirectory() as d:
            files, eager = [], deque(maxlen=7)
            rng1, rng2 = random.Random(9), random.Random(9)
            for iteration in range(1, 5):
                rows = [dict(game=iteration, episode_id=f'run#game-{iteration}', ply=i,
                             position={'turn': 'white'}, generated_round=iteration, admitted_round=iteration,
                             terminal=False, value=1., moves_left=6-i, policy=[.25, .75]) for i in range(5)]
                p = str(Path(d) / f'{iteration}.pt')
                save_rows(p, rows)
                # The old FIFO extends the already-full window with the new rows.
                eager.extend(dict(r, policy=torch.tensor(r['policy'])) for r in rows)
                files.append(p)
                reloaded, _ = load_replay(files, 7)
                self.assert_nested_equal(list(eager), list(reloaded))
                a, b = ReplaySampler(list(eager)), ReplaySampler(list(reloaded))
                pa = a.policy_batches(2, 4, rng1, iteration, 'fresh-first')
                pb = b.policy_batches(2, 4, rng2, iteration, 'fresh-first')
                self.assert_nested_equal(pa, pb)
                self.assertEqual(rng1.getstate(), rng2.getstate())

    def test_unreachable_lane_cycles_are_released(self):
        class Lane:
            pass
        lane = Lane()
        lane.loop = lane
        ref = weakref.ref(lane)
        del lane
        release_host_memory()
        self.assertIsNone(ref())

    def test_one_round_workers_preserve_weights_optimizer_rng_and_games(self):
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            presets = {p['id']:p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        runner = test_train_cli.TrainCliTest()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            starts = root/'starts.json'
            starts.write_text(json.dumps([presets['mate'],presets['classical'],presets['check']]))
            common = ('--defer-replay','--slots','3','--lanes','1','--search','gumbel',
                      '--gumbel-leaves','2','--replay-size','64','--value-replay-ratio','1')
            full, split = root/'full',root/'split'
            runner.run_train(full,starts,'--rounds','2',*common)
            runner.run_train(split,starts,'--rounds','1',*common)
            runner.run_train(split,starts,'--rounds','1','--resume',str(split/'model-0001.pt'),*common)
            a = torch.load(full/'model-0002.pt',weights_only=True)
            b = torch.load(split/'model-0002.pt',weights_only=True)
            for key in ('model','ema','optimizer','python_rng','value_rng','torch_rng','updates_done','iteration'):
                self.assert_nested_equal(a[key],b[key])
            states = [json.loads(Path(s['selfplay']['inflight']['state']).read_text())['games'] for s in (a,b)]
            self.assert_nested_equal(*states)
            rows = [list(load_replay(s['replay_files'],64)[0]) for s in (a,b)]
            for group in rows:
                for row in group:
                    row.pop('episode_id',None)
            self.assert_nested_equal(*rows)

    def test_two_round_training_and_process_resume_are_exact(self):
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            presets = {p['id']: p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        runner = test_train_cli.TrainCliTest()
        with tempfile.TemporaryDirectory() as d:
            starts = Path(d) / 'starts.json'
            starts.write_text(json.dumps([presets['mate'], presets['classical'], presets['check']]))
            eager, deferred = Path(d) / 'eager', Path(d) / 'deferred'
            options = ('--slots', '3', '--lanes', '1', '--search', 'gumbel', '--gumbel-leaves', '2',
                       '--replay-size', '64', '--value-replay-ratio', '1')
            runner.run_train(eager, starts, '--rounds', '2', *options)
            runner.run_train(deferred, starts, '--rounds', '2', '--defer-replay', *options)
            for directory, extra in [(eager, ()), (deferred, ('--defer-replay',))]:
                runner.run_train(directory, starts, '--rounds', '1', '--resume',
                                 str(directory / 'model-0002.pt'), *options, *extra)
            for iteration in (1, 2, 3):
                a = torch.load(eager / f'model-{iteration:04}.pt', weights_only=True)
                b = torch.load(deferred / f'model-{iteration:04}.pt', weights_only=True)
                for key in ('model', 'ema', 'optimizer', 'python_rng', 'value_rng', 'torch_rng',
                            'updates_done', 'iteration'):
                    self.assert_nested_equal(a[key], b[key])
                self.assertEqual([Path(p).name for p in a['replay_files']],
                                 [Path(p).name for p in b['replay_files']])
                for record in (a, b):
                    record['selfplay']['inflight'] = json.loads(
                        Path(record['selfplay']['inflight']['state']).read_text())['games']
                self.assert_nested_equal(a['selfplay'], b['selfplay'])
                ar, br = load_rows(eager / f'selfplay-{iteration:04}.rows.pt'), load_rows(
                    deferred / f'selfplay-{iteration:04}.rows.pt')
                for rows in (ar, br):
                    for row in rows:
                        row.pop('episode_id', None)
                self.assert_nested_equal(ar, br)

    def test_mirrored_training_resumes_exactly_and_keeps_targets(self):
        import relative_chess_native as native
        from replay_mirror import annotate_file, reflected
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            presets = {p['id']: p['position'] for p in engine.request('presets')['presets']}
        finally:
            engine.close()
        runner = test_train_cli.TrainCliTest()
        with tempfile.TemporaryDirectory() as d:
            starts = Path(d) / 'starts.json'
            starts.write_text(json.dumps([presets['mate'], presets['classical'], presets['check']]))
            eager, deferred = Path(d) / 'eager', Path(d) / 'deferred'
            options = ('--slots', '3', '--lanes', '1', '--search', 'gumbel', '--gumbel-leaves', '2',
                       '--replay-size', '64', '--value-replay-ratio', '1', '--mirror-probability', '.5',
                       '--mirror-workers', '2')
            runner.run_train(eager, starts, '--rounds', '2', *options)
            runner.run_train(deferred, starts, '--rounds', '2', '--defer-replay', *options)
            for directory, extra in [(eager, ()), (deferred, ('--defer-replay',))]:
                runner.run_train(directory, starts, '--rounds', '1', '--resume',
                                 str(directory / 'model-0002.pt'), *options, *extra)
            for iteration in (1, 2, 3):
                a = torch.load(eager / f'model-{iteration:04}.pt', weights_only=True)
                b = torch.load(deferred / f'model-{iteration:04}.pt', weights_only=True)
                for key in ('model', 'ema', 'optimizer', 'python_rng', 'value_rng', 'torch_rng', 'updates_done'):
                    self.assert_nested_equal(a[key], b[key])
            rounds = json.loads((eager / 'report.json').read_text())['rounds']
            self.assertGreater(sum(r['mirror']['mirrored_policy_rows'] for r in rounds), 0)
            self.assertEqual(len(list((eager / 'mirror').glob('selfplay-*.mirror.pt'))), 3)
            # Never stored in the replay shards themselves.
            self.assertFalse(any('mirror' in row for row in load_rows(eager / 'selfplay-0001.rows.pt')))
            rows = load_rows(eager / 'selfplay-0001.rows.pt')
            stats = annotate_file(eager / 'mirror', eager / 'selfplay-0001.rows.pt', rows, 3, 1)
            self.assertEqual(stats['unmatched'], 0)
            self.assertGreater(stats['annotated'], 0)
            for row in rows:
                if 'mirror' not in row or not len(row['policy']):
                    continue
                mirrored = reflected(row)
                (m1, _), (m2, _) = native.encode(json.dumps([dict(position=row['position']),
                                                             dict(position=mirrored['position'])]),
                                                 row.get('resolver_seed', 3))
                first, second = json.loads(m1)['actions'], json.loads(m2)['actions']
                self.assertEqual(native.action_digest([a['id'] for a in second]), mirrored['action_digest'])
                for j, action in enumerate(second):
                    to = action['mv']['to']
                    holders = [k for k, x in enumerate(first) if x['piece_id'] == action['piece_id']
                               and x['mv'].get('promotion') == action['mv'].get('promotion')
                               and in_class(x, (-int(to['x']), int(to['y'])))]
                    self.assertEqual(len(holders), 1)
                    self.assertEqual(mirrored['policy'][j].item(), row['policy'][holders[0]].item())


if __name__ == '__main__':
    unittest.main()
