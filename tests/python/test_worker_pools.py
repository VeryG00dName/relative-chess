"""Native workers survive round-sized sessions without retaining game trees."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import relative_chess_native as native

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))


class Uniform:
    use_cuda_graphs = compact_policy = True

    def __init__(self):
        self.digest = hashlib.sha256()

    def evaluate_bucketed(self, event):
        self.digest.update(json.dumps(event['counts']).encode())
        for kind in ('trunk_groups', 'policy_groups'):
            for group in event[kind]:
                for name, array in sorted(group['arrays'].items()):
                    self.digest.update(name.encode() + str(array.shape).encode() + array.tobytes())
        counts = event['counts']
        priors = np.zeros((len(counts), max(counts, default=0)), np.float32)
        for i, n in enumerate(counts):
            if n: priors[i, :n] = 1. / n
        z = np.zeros(len(counts), np.float32)
        return priors, z, z.copy(), z.copy()


@unittest.skipUnless(hasattr(native, 'WorkerPool'), 'requires native worker-pool ownership')
class WorkerPoolTest(unittest.TestCase):
    def test_owned_workers_keep_exact_waves_and_fresh_sessions(self):
        from eval_native import NativePool
        from study import Engine, binary_path
        engine = Engine(binary_path())
        try:
            positions = [p['position'] for p in engine.request('presets')['presets']][:3]
        finally:
            engine.close()

        def run(owner=None):
            evaluator = Uniform()
            pool = NativePool(positions, 7, evaluator, mate_preflight=False, search_threads=2,
                              private_pool=True, worker_pool=owner)
            try:
                pool.search([True] * len(positions), 32)
                records = json.loads(pool.session.root_records(None))
                return evaluator.digest.hexdigest(), records, json.loads(pool.session.stats())['new_simulations']
            finally:
                pool.close()

        expected = run()
        owner = native.WorkerPool(2, private_pool=True)
        self.assertEqual(owner.threads, 2)
        for _ in range(4):
            self.assertEqual(run(owner), expected)
        with self.assertRaisesRegex(ValueError, 'thread count'):
            native.SearchSession(json.dumps(positions), search_threads=1, worker_pool=owner)

    def test_shared_owner_keeps_encoding_threads_and_releases_them(self):
        import time

        def workers():
            found = set()
            for p in Path('/proc/self/task').iterdir():
                try:
                    if p.joinpath('comm').read_text().startswith('chess-search-'):
                        found.add(p.name)
                except FileNotFoundError:
                    pass  # A worker may exit between listing and reading it.
            return found

        gc.collect()
        before = workers()
        owner = native.WorkerPool(2)
        first = workers() - before
        self.assertEqual(len(first), 2)
        # The weak shared-pool registry upgrades the explicitly held owner.
        for _ in range(5):
            native.encode_rows('[]', 7, 2)
            self.assertEqual(workers() - before, first)
        del owner
        gc.collect()
        deadline = time.monotonic() + 2
        while workers() - before and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(workers() - before)


if __name__ == '__main__':
    unittest.main()
