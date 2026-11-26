"""Direct-action stream invariants, using the actual frozen LiveStar STM runtime."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SNAPSHOT = Path(os.environ.get("LIVESTAR_ROOT", ROOT.parent /
    "gameworld-harness-rt-official/results/harness_rt_parallel_preparation/livestar_snapshot"))
sys.path.insert(0, str(SNAPSHOT))

from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.harnesses.stream_action import action_context, action_prompt, action_thought, make_action_session, parse_action, StreamActionPolicy
from runtime.realtime_supervisor import RealtimeSupervisor


class StreamActionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # These tests isolate STM/scheduling. The real processor and wire token
        # path are exercised in test_harness_rt_native_contract.py.
        prepare = patch('runtime.harnesses.stream_action.prepare_native_action',
            side_effect=lambda engine, system, history, question, frames:
                engine.prepare(history, question, frames))
        prepare.start()
        self.addCleanup(prepare.stop)

    def supervisor(self, out):
        cfg = build_runtime_config("08_core-ball+08_01+qwen3-vl-8b-instruct")
        args = parser().parse_args(["--config", "08_core-ball+08_01+qwen3-vl-8b-instruct",
            "--harness", "livestar-stream-action", "--seed", "7", "--out-dir", out])
        return RealtimeSupervisor(cfg, args, observer_args=SimpleNamespace())

    def test_one_generation_per_frame_persistent_bounded_stm_no_scores(self):
        from evaluate.sentinel.agent import parser as stream_parser
        from streaming_config import streaming_config_from_args
        from streaming_arrival import ReleasedFrame
        args = stream_parser().parse_args(["--url", "http://unused", "--prompt", "test",
            "--l-max", "600"])
        config = streaming_config_from_args(args)
        class Tokenizer:
            word_start_ids = special_ids = set()
            def __call__(self, text): return SimpleNamespace(input_ids=list(range(len(text)//4+1)))
        requests = []
        def prepare(history, question, frames):
            text = "".join(user for user, _ in history) + question
            self.assertEqual(text.count("<image>"), len(frames))
            self.assertIn("CONTROL TASK", text)
            requests.append((list(history), question, tuple(frames)))
            return SimpleNamespace(expected_ids=[1,2])
        engine = SimpleNamespace(tokenizer=Tokenizer(), prepare=prepare)
        generate = Mock(return_value=dict(text='{"name":"shoot","arguments":{}}',
            token_ids=[1,2], finish_reason="stop"))
        session = make_action_session(engine, args, config, SimpleNamespace(now=lambda:0),
            "NATIVE SYSTEM", generate, context_prompt="CONTROL TASK\n")
        session._score_call = Mock(side_effect=AssertionError("Unexpected gate/rearm call"))
        for i in range(12):
            a = SimpleNamespace(video_id="screen", frame_id=str(i), sample_time=i*.5,
                evidence_source_time=i*.5)
            session.current_trace = {}
            self.assertTrue(session.step_arrival(ReleasedFrame(a,0), SimpleNamespace(grid=(32,32)), 0))
            self.assertLessEqual(session.stm.token_count(), 600)
            self.assertLessEqual(len(session.frames_px), 2)
        self.assertEqual(generate.call_count, 12)
        self.assertEqual(len(session.fires), 12)
        self.assertEqual(requests[1][0][0][1], '{"name":"shoot","arguments":{}}')
        self.assertGreater(len(requests[-1][0]), 0)
        session._score_call.assert_not_called()

    async def test_generated_action_executes_without_actor_or_extra_capture(self):
        with tempfile.TemporaryDirectory() as out:
            s = self.supervisor(out)
            s.capture = AsyncMock(side_effect=AssertionError("Second screenshot"))
            s.model.submit = AsyncMock(side_effect=AssertionError("Second inference"))
            executor = SimpleNamespace(inspect_action=lambda a:{"is_valid":True})
            async def execute(agent, action):
                s.env.input_guard()
                s.env.wait_callback()
            s.env = SimpleNamespace(_get_executor=lambda agent:executor, execute_action=execute)
            frame = dict(frame_index=1, episode_id=0, capture_end_mono=s.log.now())
            response = '<think>Shoot now.</think><tool_call>{"name":"shoot","arguments":{}}</tool_call>'
            packet = dict(id="0:1", frame=frame, action=parse_action(response),
                text=response, ready=s.log.now())
            result = await s.act(None, 0, "stream_action", generated=packet)
            self.assertEqual(result["key"], "Space")
            self.assertEqual(s.executed, 1)
            s.capture.assert_not_called()
            s.model.submit.assert_not_called()
            s.episode = 1
            self.assertIsNone(await s.act(None, 1, "stream_action", generated=packet))
            self.assertEqual(s.executed, 1)
            s.log.close()

    async def test_generation_continues_during_action_and_pending_action_is_replaced(self):
        with tempfile.TemporaryDirectory() as out:
            s = self.supervisor(out)
            with patch("runtime.harnesses.stream_action.make_action_session"):
                policy = StreamActionPolicy(s, 0)
            executed = []
            holding = asyncio.Event()
            release = asyncio.Event()
            async def act(*args, generated, **kwargs):
                executed.append(generated["frame"]["frame_index"])
                holding.set()
                await release.wait()
                return {"action":"press_key"}
            s.act = act
            policy.process = lambda item:'<think>Shoot now.</think><tool_call>{"name":"shoot","arguments":{}}</tool_call>'
            s.model.start()
            jobs = [asyncio.create_task(policy.generate()), asyncio.create_task(policy.execute())]
            def put(i):
                s.frames.put_nowait(dict(frame_index=i, episode_id=0, capture_end_mono=s.log.now()))
            try:
                put(0)
                await asyncio.wait_for(holding.wait(), 1)
                put(1)
                while s.generated_actions < 2: await asyncio.sleep(.001)
                put(2)
                while s.generated_actions < 3: await asyncio.sleep(.001)
                self.assertEqual(executed, [0])
                self.assertEqual(s.dropped_actions, 1)
                release.set()
                while len(executed) < 2: await asyncio.sleep(.001)
                self.assertEqual(executed, [0,2])
            finally:
                s.stop.set()
                for job in jobs: job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                await s.model.close()
                s.log.close()

    def test_output_contract_and_official_task(self):
        with tempfile.TemporaryDirectory() as out:
            s = self.supervisor(out)
            for mode in ('history', 'feedback', 'predictive', 'stateful', 'grounded'):
                prompt = action_prompt(s.config, mode)
                self.assertIn(s.task_prompt, prompt)
                self.assertEqual(prompt, s.config.system_prompts[0])
                context = action_context(s.config, mode)
                self.assertIn('"duration": 0.1', context)
                self.assertNotIn('# Output Format', context)
                self.assertNotIn(s.task_prompt, context)
                self.assertNotIn('Return exactly one JSON object', prompt)
                self.assertNotIn('thinking blocks, tool tags', prompt)
        for text in ('wait', '{}', '[]', '<think>Wait.</think>', '{"name":null}'):
            self.assertIsNone(parse_action(text))
        self.assertEqual(parse_action('<think>Shoot.</think><tool_call>{"name":"shoot","arguments":{}}</tool_call>'),
            {"tool_name":"shoot", "arguments":{}})

    def test_recent_context_keeps_current_frame_and_excludes_proposal_history(self):
        from evaluate.sentinel.agent import parser as stream_parser
        from streaming_config import streaming_config_from_args
        from streaming_arrival import ReleasedFrame
        class Tokenizer:
            word_start_ids = special_ids = set()
            def __call__(self,text):return SimpleNamespace(input_ids=list(range(len(text)//4+1)))
        for mode,limit in [('history',2),('feedback',3)]:
            args=stream_parser().parse_args(['--url','http://unused','--prompt','test','--l-max','4096'])
            args.stream_context=mode;args.stream_history_frames=limit
            observed=[]
            def prepare(history,question,frames):
                text=''.join(h[0] for h in history)+question
                self.assertEqual(text.count('<image>'),len(frames))
                self.assertLessEqual(len(frames),limit)
                self.assertIn('CONTROL TASK',text)
                if mode=='feedback':
                    self.assertEqual(history,[])
                    self.assertIn('CURRENT SCREEN',question)
                    self.assertIn('executed',question)
                self.assertNotIn('Return only the next action JSON', question)
                self.assertNotIn('one JSON object', question)
                observed.append((history,question,frames))
                return SimpleNamespace(expected_ids=[1])
            engine=SimpleNamespace(tokenizer=Tokenizer(),prepare=prepare)
            generate=lambda *a:dict(text='{"name":"wait","arguments":{}}',token_ids=[1],finish_reason='stop')
            session=make_action_session(engine,args,streaming_config_from_args(args),SimpleNamespace(now=lambda:0),
                'NATIVE SYSTEM',generate,context_prompt='CONTROL TASK\n')
            session.feedback='[{"status":"executed"}]'
            for i in range(20):
                session.current_trace={}
                a=SimpleNamespace(video_id='screen',frame_id=str(i),sample_time=i*.5,evidence_source_time=i*.5)
                session.step_arrival(ReleasedFrame(a,0),SimpleNamespace(grid=(32,32)),0)
                self.assertEqual(session.current_trace['context_frames'][-1],str(i))
            self.assertEqual(len(observed),20)
            self.assertEqual(len(observed[-1][2]),limit)

    def test_visual_memory_is_validated_and_does_not_cross_sessions(self):
        from evaluate.sentinel.agent import parser as stream_parser
        from streaming_config import streaming_config_from_args
        from streaming_arrival import ReleasedFrame
        args = stream_parser().parse_args(['--url', 'http://unused', '--prompt', 'test', '--l-max', '4096'])
        args.stream_context = 'stateful'
        args.stream_history_frames = 3
        args.stream_history_stride = 2
        class Tokenizer:
            word_start_ids = special_ids = set()
            def __call__(self, text):
                return SimpleNamespace(input_ids=list(range(len(text)//4+1)))
        observed = []
        def prepare(history, question, frames):
            self.assertEqual(history, [])
            self.assertEqual(question.count('<image>'), len(frames))
            observed.append(question)
            return SimpleNamespace(expected_ids=[1])
        engine = SimpleNamespace(tokenizer=Tokenizer(), prepare=prepare)
        valid = '<think>ball moving left; align paddle left</think><tool_call>{"name":"move_left","arguments":{}}</tool_call>'
        invalid = '<think>hidden_state</think><tool_call>{"name":null}</tool_call>'
        responses = iter([valid, invalid, valid, valid, valid])
        generate = lambda *unused: dict(text=next(responses), token_ids=[1], finish_reason='stop')
        session = make_action_session(engine, args, streaming_config_from_args(args),
            SimpleNamespace(now=lambda: 0), 'NATIVE SYSTEM', generate, context_prompt='CONTROL TASK\n')
        for index in range(5):
            session.current_trace = {}
            arrival = SimpleNamespace(video_id='screen', frame_id=str(index),
                sample_time=index*.25, evidence_source_time=index*.25)
            session.step_arrival(ReleasedFrame(arrival, 0), SimpleNamespace(grid=(32, 32)), 0)
        self.assertIn('No estimate yet.', observed[0])
        self.assertIn('ball moving left; align paddle left', observed[2])
        self.assertNotIn('hidden_state', observed[2])
        self.assertEqual(session.current_trace['context_frames'], ['0', '2', '4'])
        self.assertIsNone(parse_action(invalid))
        self.assertIsNone(action_thought(invalid))
        self.assertEqual(parse_action(valid)['tool_name'], 'move_left')
        fresh = make_action_session(engine, args, streaming_config_from_args(args),
            SimpleNamespace(now=lambda: 0), 'NATIVE SYSTEM', generate, context_prompt='CONTROL TASK\n')
        self.assertEqual(fresh.action_memory, '')


if __name__ == "__main__":
    unittest.main()
