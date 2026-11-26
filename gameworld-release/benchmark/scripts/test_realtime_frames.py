"""Image durability must not block deadlines, inputs or honest evidence ages."""
import asyncio
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image

from catalog import build_runtime_config
from env.browser_manager import CDPScreenshotter
from run_harness_rt import parser
from runtime import realtime_frames
from runtime.realtime_frames import ScreenshotWriter, write_png
from runtime.realtime_supervisor import RealtimeSupervisor


class ScreenshotTests(unittest.IsolatedAsyncioTestCase):
    def image(self):
        image=Image.new('RGB',(8,8),'white');image.putpixel((3,4),(12,70,240))
        output=BytesIO();image.save(output,format='PNG');return output.getvalue()

    def supervisor(self, out):
        args=parser().parse_args(['--config','17_mario-game+17_01+qwen3-vl-8b-instruct',
            '--harness','livestar-stream-action','--seed','1','--out-dir',out])
        return RealtimeSupervisor(build_runtime_config(args.config),args)

    def test_normalized_bytes_match_native_and_already_sized_png_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            data=self.image();target=Path(directory)/'frame.png'
            digest=write_png(data,target,(8,8))
            self.assertEqual(target.read_bytes(),data)
            self.assertEqual(digest,hashlib.sha256(data).hexdigest())
            expected=CDPScreenshotter(width=16,height=4)._normalize_size(data)
            self.assertEqual(write_png(data,target,(16,4)),hashlib.sha256(expected).hexdigest())
            self.assertEqual(target.read_bytes(),expected)

    async def test_cancelled_capture_keeps_write_alive_and_flushes_after_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            writer=ScreenshotWriter();blocked,release=threading.Event(),threading.Event()
            original=write_png
            def stalled(*args):
                blocked.set();release.wait(3);return original(*args)
            try:
                with patch.object(realtime_frames,'write_png',stalled):
                    capture=asyncio.create_task(writer.write(self.image(),Path(directory)/'f.png',(8,8)))
                    self.assertTrue(await asyncio.to_thread(blocked.wait,1))
                    await asyncio.sleep(.02)  # The event loop remains responsive.
                    capture.cancel()
                    with self.assertRaises(asyncio.CancelledError):await capture
                    self.assertEqual(len(writer.pending),1)
                    flush=asyncio.create_task(writer.flush());await asyncio.sleep(.02)
                    self.assertFalse(flush.done());release.set();await flush
                    self.assertEqual(len(writer.pending),0)
                    self.assertTrue((Path(directory)/'f.png').exists())
            finally:
                release.set();await writer.flush()

    async def test_write_failure_is_not_lost_when_caller_was_cancelled(self):
        writer=ScreenshotWriter();blocked,release=threading.Event(),threading.Event()
        def failed(*args):
            blocked.set();release.wait(3);raise OSError('injected artifact error')
        try:
            with patch.object(realtime_frames,'write_png',failed):
                task=asyncio.create_task(writer.write(b'png',Path('/unused.png'),(8,8)))
                self.assertTrue(await asyncio.to_thread(blocked.wait,1));task.cancel()
                with self.assertRaises(asyncio.CancelledError):await task
                release.set()
                with self.assertRaisesRegex(RuntimeError,'Screenshot artifact'):await writer.flush()
        finally:
            release.set()

    async def test_disk_wait_does_not_make_an_old_frame_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            s=self.supervisor(directory)
            try:
                s.log.origin-=3.2
                frame=dict(episode_id=0,capture_end_mono=3.1,evidence_source_time=0)
                self.assertFalse(s.fresh(frame))
                del frame['evidence_source_time']
                self.assertTrue(s.fresh(frame))
            finally:s.log.close()

    async def test_late_deadline_is_an_infrastructure_error_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            s=self.supervisor(directory)
            try:
                s.log.origin-=61.7;s.finish('deadline')
                self.assertEqual(s.reason,'infrastructure_error')
                self.assertIn('Deadline dispatch exceeded',s.error)
            finally:s.log.close()

    async def test_state_returning_after_deadline_is_not_evaluated(self):
        with tempfile.TemporaryDirectory() as directory:
            s=self.supervisor(directory);s.eval_lock=asyncio.Lock()
            async def late():
                s.log.origin-=61;return SimpleNamespace(state={})
            s.env.capture_state=late;s.evaluator.evaluate=AsyncMock()
            try:
                self.assertFalse(await s.evaluate_once())
                s.evaluator.evaluate.assert_not_called();self.assertIsNone(s.last_result)
            finally:s.log.close()

    async def test_late_evaluator_does_not_mutate_accepted_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            s=self.supervisor(directory);s.eval_lock=asyncio.Lock();s.agent.eval_metrics={'progress':0}
            s.env.capture_state=AsyncMock(return_value=SimpleNamespace(state={}))
            async def late(agent,state):
                agent.eval_metrics['progress']=1;s.log.origin-=61
                return SimpleNamespace(status='success',should_stop=True)
            s.evaluator.evaluate=late
            try:
                self.assertFalse(await s.evaluate_once());self.assertEqual(s.agent.eval_metrics['progress'],0)
                self.assertIsNone(s.last_result)
            finally:s.log.close()

    async def test_late_speed_read_does_not_commit_success(self):
        with tempfile.TemporaryDirectory() as directory:
            s=self.supervisor(directory);s.eval_lock=asyncio.Lock();s.agent.eval_metrics={'progress':0}
            s.env.capture_state=AsyncMock(return_value=SimpleNamespace(state={}))
            async def evaluation(agent,state):
                agent.eval_metrics['progress']=1;return SimpleNamespace(status='success',should_stop=True)
            async def late(*args):
                s.log.origin-=61;return {'speedMultiplier':1,'isPaused':False}
            s.evaluator.evaluate=evaluation
            s.env.game_manager=SimpleNamespace(page=SimpleNamespace(evaluate=late))
            try:
                self.assertFalse(await s.evaluate_once());self.assertEqual(s.agent.eval_metrics['progress'],0)
                self.assertIsNone(s.last_result)
            finally:s.log.close()


if __name__=='__main__':unittest.main()
