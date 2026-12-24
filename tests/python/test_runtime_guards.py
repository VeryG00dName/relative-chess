"""Standalone benchmark/native consumers must block installs and idle-GPU use."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from engine_server import project_gpu_jobs


class RuntimeGuardsTest(unittest.TestCase):
    def test_standalone_diagnostics_are_detected_without_a_controller(self):
        source = (ROOT / 'scripts/build_native.sh').read_text()
        guard = source.split("<<'PY'\n", 1)[1].split('\nPY', 1)[0]
        names = ('bench_search.py', 'bench_search_lanes.py', 'bench_tactics.py', 'tune_search.py',
                 'target_scale_offline.py', 'model_bench.py', 'engine_server.py','paper_muon_worker.py',
                 'learner_sweep.py','guarded_gpu.py','overnight_python.py','finish_review_only.py')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in names:
                with self.subTest(script=name):
                    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)',
                                              name, '--device', 'cuda'], cwd=root)
                    try:
                        deadline = time.monotonic() + 5
                        while name.encode() not in Path('/proc', str(child.pid), 'cmdline').read_bytes():
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(.01)
                        self.assertTrue(any(f'pid {child.pid}' in p for p in project_gpu_jobs(root)))
                        result = subprocess.run([sys.executable, '-', str(root)], input=guard, text=True,
                                                capture_output=True, timeout=10)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn('native install refused', result.stderr)
                    finally:
                        child.terminate()
                        child.wait(timeout=5)
