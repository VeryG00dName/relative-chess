#!/usr/bin/env python3
"""Run the CPU-only Python test suite (tests/python) with resource guards.

A test that leaks or loops must fail fast instead of exhausting the machine:
the run aborts, with every thread's stack, if resident memory exceeds
--max-rss-gib or wall time exceeds --timeout. CUDA is hidden unless
RELATIVE_CHESS_GPU_TESTS=1 (tests/python/test_gpu.py; run serially).
"""
import argparse
import faulthandler
import os
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-rss-gib', type=float, default=4.)
    p.add_argument('--timeout', type=int, default=600)
    p.add_argument('tests', nargs='*', help='unittest names (default: discover tests/python)')
    args = p.parse_args()
    if os.environ.get('RELATIVE_CHESS_GPU_TESTS') != '1':
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')  # CPU-only unless GPU tests are requested
    sys.path.insert(0, str(ROOT))
    peak = [0]

    def guard():
        while True:
            rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
            peak[0] = max(peak[0], rss)
            if rss > args.max_rss_gib * 2**30:
                print(f'\nRSS {rss / 2**30:.1f} GiB exceeds {args.max_rss_gib} GiB; aborting', flush=True)
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)
            time.sleep(.25)
    threading.Thread(target=guard, daemon=True).start()
    faulthandler.dump_traceback_later(args.timeout, exit=True)
    loader = unittest.defaultTestLoader
    suite = (loader.loadTestsFromNames(args.tests) if args.tests
             else loader.discover(str(ROOT / 'tests/python'), top_level_dir=str(ROOT)))
    start = time.time()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(f'wall {time.time() - start:.1f}s, peak RSS {peak[0] / 2**30:.2f} GiB')
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
