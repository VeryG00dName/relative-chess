"""Watchdog progress comes from real guarded log bytes, never a heartbeat."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.overnight_log_relay import relay_once


class LogRelayTest(unittest.TestCase):
    def fixture(self, root, pid=123):
        run = root / 'run'
        run.mkdir(exist_ok=True)
        guards = root / 'guards'
        guard = guards / f'gpu_train-stamp-{pid}'
        guard.mkdir(parents=True)
        (guard / 'state.json').write_text(json.dumps(dict(guard_pid=pid)))
        target = run / f'train-{pid}.log'
        (run / 'state.json').write_text(json.dumps(dict(child_pid=pid, log=str(target))))
        return run, guards, guard / 'worker.log', target

    def test_exact_bytes_preserve_both_logs_and_silence_does_not_touch_target(self):
        with tempfile.TemporaryDirectory() as d:
            run, guards, source, target = self.fixture(Path(d))
            source.write_bytes(b'actual progress\npartial')
            target.write_bytes(b'existing wrapper output\n')
            offsets = {}
            self.assertEqual(relay_once(run, guards, offsets)['bytes_copied'], source.stat().st_size)
            self.assertEqual(target.read_bytes(), b'existing wrapper output\nactual progress\npartial')
            before = target.stat().st_mtime_ns
            self.assertEqual(relay_once(run, guards, offsets)['bytes_copied'], 0)
            self.assertEqual(target.stat().st_mtime_ns, before)
            with source.open('ab') as stream:
                stream.write(b' line\n')
            relay_once(run, guards, offsets)
            self.assertEqual(target.read_bytes(), b'existing wrapper output\n' + source.read_bytes())

    def test_controller_transition_maps_the_next_guard_without_duplicate_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, guards, first, target1 = self.fixture(root)
            first.write_text('training\n')
            offsets = {}
            relay_once(run, guards, offsets)
            _, _, second, target2 = self.fixture(root, 456)
            second.write_text('evaluation\n')
            relay_once(run, guards, offsets)
            relay_once(run, guards, offsets)
            self.assertEqual(target1.read_text(), 'training\n')
            self.assertEqual(target2.read_text(), 'evaluation\n')
            self.assertEqual(len(offsets), 2)

    def test_unsafe_target_and_truncated_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, guards, source, target = self.fixture(root)
            source.write_text('progress\n')
            offsets = {}
            relay_once(run, guards, offsets)
            source.write_text('')
            with self.assertRaisesRegex(ValueError, 'truncated'):
                relay_once(run, guards, offsets)
            (run / 'state.json').write_text(json.dumps(dict(child_pid=123, log=str(root / 'outside.log'))))
            with self.assertRaisesRegex(ValueError, 'inside'):
                relay_once(run, guards, offsets)


if __name__ == '__main__':
    unittest.main()
