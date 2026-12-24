"""Memory guard decisions and the allocator cap do not require a CUDA context."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from guarded_gpu import GIB, configure_cuda_limit, violation, windows_totals


class MemoryGuardTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(max_rss_gib=4., min_host_free_gib=16., max_dedicated_gib=8.,
                                    max_shared_gib=2.5)
        self.base = dict(dedicated=GIB, shared=GIB // 2, available=32 * GIB)

    def test_limits_catch_host_gpu_shared_and_tree_memory(self):
        self.assertIsNone(violation(self.base, self.base, GIB, self.args))
        for changed, rss, expected in ((dict(dedicated=9 * GIB), GIB, 'dedicated'),
                                       (dict(shared=3 * GIB), GIB, 'shared'),
                                       (dict(available=15 * GIB), GIB, 'RAM'),
                                       ({}, 5 * GIB, 'RSS')):
            self.assertIn(expected, violation(self.base | changed, self.base, rss, self.args))
        self.assertIsNone(violation(self.base | dict(shared=2 * GIB), self.base, GIB, self.args))

    def test_routine_jobs_ignore_host_rss_and_dedicated_caps_but_keep_spill_limit(self):
        self.args.mode = 'routine'
        current = self.base | dict(available=4*GIB, dedicated=23*GIB)
        self.assertIsNone(violation(current, self.base, 20*GIB, self.args))
        self.assertIn('shared',violation(current | dict(shared=3*GIB),self.base,20*GIB,self.args))

    def test_routine_allocator_uses_device_capacity(self):
        import torch
        with patch.dict(os.environ,RELATIVE_CHESS_MEMORY_GUARD_MODE='routine',
                        RELATIVE_CHESS_CUDA_LIMIT_BYTES='0',RELATIVE_CHESS_MEMORY_GUARD_PID=str(os.getppid())), \
                patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(total_memory=24*GIB)), \
                patch.object(torch.cuda,'set_per_process_memory_fraction') as set_limit:
            result=configure_cuda_limit()
            set_limit.assert_not_called()
            self.assertIsNone(result['limit_bytes'])

    def test_counters_fail_closed_and_sum_adapters(self):
        snapshot = dict(adapters=[dict(DedicatedUsage=100, SharedUsage=30),
                                  dict(DedicatedUsage=200, SharedUsage=20)],
                        available_ram_bytes=1000, total_ram_bytes=2000)
        self.assertEqual(windows_totals(snapshot), dict(dedicated=300, shared=50, available=1000))
        for malformed in (dict(adapters=[]), dict(available_ram_bytes=-1), dict(available_ram_bytes=3000)):
            with self.assertRaises(ValueError):
                windows_totals(snapshot | malformed)
        # The probe scopes adapters to the CUDA device; unrelated iGPU shared
        # memory remains in telemetry but must not trip the RTX memory cutoff.
        snapshot['all_adapters'] = [dict(DedicatedUsage=10, SharedUsage=3 * GIB)]
        self.assertEqual(windows_totals(snapshot)['shared'], 50)

    def test_unguarded_cuda_experiment_is_refused_without_cuda_calls(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(RuntimeError):
            configure_cuda_limit()

    def test_allocator_ceiling_is_set_before_work(self):
        import torch
        with patch.dict(os.environ, RELATIVE_CHESS_CUDA_LIMIT_BYTES=str(20 * GIB),
                        RELATIVE_CHESS_MEMORY_GUARD_PID=str(os.getppid())):
            with patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(total_memory=24 * GIB)), \
                    patch.object(torch.cuda, 'set_per_process_memory_fraction') as set_limit:
                result = configure_cuda_limit()
                set_limit.assert_called_once_with(20 / 24, 0)
                self.assertEqual(result['limit_bytes'], 20 * GIB)


if __name__ == '__main__':
    unittest.main()
