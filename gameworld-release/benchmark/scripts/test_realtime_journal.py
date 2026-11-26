"""Filesystem stalls cannot delay guarded input; all records must survive cleanup."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime.realtime_common import Journal
from runtime.realtime_env import LockedInput


class JournalTests(unittest.IsolatedAsyncioTestCase):
    async def test_stalled_file_writer_does_not_delay_guarded_input(self):
        blocked, release = threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory() as tmp:
            original = Journal._write_line
            def stalled(journal, name, line):
                blocked.set()
                release.wait(3)
                original(journal, name, line)
            with patch.object(Journal, '_write_line', stalled):
                journal = Journal(tmp, asynchronous=True)
                journal.append('test', index=0)
                self.assertTrue(await asyncio.to_thread(blocked.wait, 1))
                submitted = []
                async def down(key):
                    submitted.append(key)
                env = SimpleNamespace(_browser_lock=asyncio.Lock(), input_guard=lambda: None,
                    input_callback=lambda *args: journal.append('input_events', key='ArrowLeft'))
                keyboard = LockedInput(SimpleNamespace(down=down), env, 'keyboard')
                try:
                    started = time.perf_counter()
                    await keyboard.down('ArrowLeft')
                    self.assertLess(time.perf_counter() - started, .1)
                    self.assertEqual(submitted, ['ArrowLeft'])
                    self.assertFalse(release.is_set())
                finally:
                    release.set()
                    journal.close()
            self.assertEqual(len((Path(tmp) / 'input_events.jsonl').read_text().splitlines()), 1)

    async def test_logging_failure_never_prevents_key_release(self):
        released = []
        async def up(key):
            released.append(key)
        def failed(*args):
            raise OSError('simulated storage failure')
        env = SimpleNamespace(_browser_lock=asyncio.Lock(), input_guard=lambda: None, input_callback=failed)
        with self.assertRaises(OSError):
            await LockedInput(SimpleNamespace(up=up), env, 'keyboard').up('ArrowLeft')
        self.assertEqual(released, ['ArrowLeft'])

    def test_close_preserves_record_order_and_rejects_late_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = Journal(tmp, asynchronous=True)
            for index in range(200):
                journal.append('events', index=index)
            journal.close()
            rows = [json.loads(line) for line in (Path(tmp) / 'events.jsonl').read_text().splitlines()]
            self.assertEqual([row['index'] for row in rows], list(range(200)))
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                journal.append('events', index=201)

    def test_storage_failure_cannot_be_accepted_as_flushed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(Journal, '_write_line', side_effect=OSError('disk unavailable')):
                journal = Journal(tmp, asynchronous=True)
                journal.append('events', index=0)
                with self.assertRaisesRegex(RuntimeError, 'writer failed'):
                    journal.close()


if __name__ == '__main__':
    unittest.main()
