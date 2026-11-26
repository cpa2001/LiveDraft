"""CPU regression checks for cancellation, priority and stale-episode isolation."""
import asyncio
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image
from agents.mm_agents.qwen_common.local import QwenLocalAgent, QwenLocalConfig
from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.harnesses.livestar_rt import LiveStarPolicy
from runtime.realtime_actor import RealtimeQwenAgent
from runtime.realtime_common import Journal, ModelQueue, ExpiredEvidence
from runtime.realtime_env import RealtimeExecutor
from runtime.realtime_supervisor import RealtimeSupervisor
from utils import setup_logging

setup_logging()


class RealtimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_actor_parity_and_one_shot_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            screenshot = Path(tmp) / "screen.png"
            Image.new("RGB", (16, 16)).save(screenshot)
            cfg = QwenLocalConfig(system_prompt="Task rules", model="test-qwen")
            native, realtime = QwenLocalAgent(cfg), RealtimeQwenAgent(cfg)
            payloads = []
            def respond(payload):
                payloads.append(payload)
                return {"choices": [{"message": {"content":
                    '<tool_call>{"name":"move_left","arguments":{}}</tool_call>'}}]}
            native.send_request = realtime.send_request = respond
            self.assertEqual(native.get_action(screenshot), realtime.get_action(screenshot))
            self.assertEqual(payloads[0], payloads[1])
            observation = "[0.10 -> 0.20] A platform is to the left."
            realtime.queue_control_signal(observation)
            realtime.get_action(screenshot)
            self.assertIn(observation, str(payloads[-1]))
            trace = realtime.pop_logged_interaction()
            self.assertTrue(any(entry.text == observation for entry in trace["memory_entries"]))
            realtime.get_action(screenshot)
            self.assertNotIn(observation, str(payloads[-1]))

    async def test_livestar_uses_official_catalog_task_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = build_runtime_config("10_doodle-jump+10_01+qwen3-vl-8b-instruct")
            args = parser().parse_args(["--config", "10_doodle-jump+10_01+qwen3-vl-8b-instruct",
                "--harness", "livestar-gated", "--seed", "7", "--out-dir", tmp])
            supervisor = RealtimeSupervisor(cfg, args)
            with patch("runtime.harnesses.livestar_rt.make_session") as make_session:
                LiveStarPolicy(supervisor, supervisor.make_client(0), 0)
            self.assertIn("200", make_session.call_args.args[4])
            self.assertEqual(make_session.call_args.args[4], supervisor.task_prompt)

    async def test_cancel_releases_held_key(self):
        calls = []
        class Keyboard:
            async def down(self, key): calls.append(("down", key))
            async def up(self, key): calls.append(("up", key))
        executor = RealtimeExecutor(SimpleNamespace(keyboard=Keyboard()), None)
        task = asyncio.create_task(executor.execute({"action":"press_key", "key":"ArrowLeft", "duration":1}))
        await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(calls, [("down", "ArrowLeft"), ("up", "ArrowLeft")])

    async def test_cancellation_during_normal_release_waits_for_all_keys(self):
        calls=[]
        started,allow=asyncio.Event(),asyncio.Event()
        class Keyboard:
            async def down(self,key):calls.append(('down',key))
            async def up(self,key):
                started.set()
                await allow.wait()
                calls.append(('up',key))
        executor=RealtimeExecutor(SimpleNamespace(keyboard=Keyboard()),None)
        task=asyncio.create_task(executor.execute({'action':'press_keys','keys':['ArrowLeft','Space'],'duration':.001}))
        await asyncio.wait_for(started.wait(),1)
        task.cancel()
        await asyncio.sleep(.01)
        task.cancel()
        await asyncio.sleep(.01)
        self.assertFalse(task.done(), 'Cancellation must not bypass release')
        allow.set()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertEqual(calls,[('down','ArrowLeft'),('down','Space'),('up','Space'),('up','ArrowLeft')])

    async def test_service_priority_and_cancelled_inflight_keep_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = ModelQueue(Journal(tmp))
            queue.start()
            calls = []
            def job(name, delay=0):
                calls.append(name + "_start")
                time.sleep(delay)
                calls.append(name + "_end")
            slow = asyncio.create_task(queue.submit("observer", 0, 0, lambda:job("old", .08), lambda:True))
            await asyncio.sleep(.02)
            slow.cancel()
            observer = asyncio.create_task(queue.submit("observer", 1, 1, lambda:job("gate"), lambda:True))
            actor = asyncio.create_task(queue.submit("actor", 1, 2, lambda:job("actor"), lambda:True))
            await asyncio.gather(slow, observer, actor, return_exceptions=True)
            await queue.close()
            self.assertEqual(calls, ["old_start", "old_end", "actor_start", "actor_end", "gate_start", "gate_end"])

    async def test_expired_queued_job_never_reaches_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            queue = ModelQueue(Journal(tmp))
            queue.start()
            with self.assertRaises(ExpiredEvidence):
                await queue.submit("actor", 0, 0, lambda:self.fail("stale model job executed"), lambda:False)
            await queue.close()


if __name__ == "__main__":
    unittest.main()
