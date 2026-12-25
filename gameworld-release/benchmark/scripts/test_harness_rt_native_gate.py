"""Native payload parity, silent-gate behavior, and actual top-1 score context."""
import asyncio
import copy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CHECKPOINT = Path(os.environ.get('LIVEDRAFT_TEST_QWEN3VL_MODEL', '/nonexistent-livedraft-model'))

from PIL import Image
from agents.mm_agents.qwen_common.local import QwenLocalConfig
from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.harnesses.native_gated import NativeGatedPolicy, prepare_response_score
from runtime.realtime_actor import RealtimeQwenAgent
from runtime.realtime_common import Journal
from runtime.realtime_supervisor import RealtimeSupervisor
from streaming_config import GateConfig
from streaming_gate import ScoreResult


def top1_config():
    return GateConfig(alpha=1.03,k=1,theta=2.0,exclude_special=True,num_runs=1,recall_in_context=False)


class NativeGateLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_pass_through_keeps_exact_native_payload_and_silent_checks_do_not_act(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.png'
            Image.new('RGB', (32, 32), 'white').save(path)
            cfg = build_runtime_config('29_tetris+29_01+qwen3-vl-8b-instruct')
            args = parser().parse_args(['--config','29_tetris+29_01+qwen3-vl-8b-instruct',
                '--harness','gameworld-gated','--seed','0','--out-dir',tmp])
            s = RealtimeSupervisor(cfg, args)
            s.log = Journal(tmp)
            self.addCleanup(s.log.close)
            captured, inputs, payloads = [], [], []
            async def capture(role):
                captured.append(role)
                t = s.log.now()
                return dict(frame_index=len(captured), episode_id=0, path=str(path), sha256='unused',
                    capture_start_mono=t, capture_end_mono=t, evidence_source_time=t, release_time=t)
            async def submit(role, episode, index, function, valid):
                self.assertTrue(valid())
                return function()
            async def execute(agent, action):
                inputs.append(action)
                s.env.wait_callback()
                await asyncio.sleep(0)
            s.capture = capture
            s.model = SimpleNamespace(submit=submit)
            s.env = SimpleNamespace(execute_action=execute,
                _get_executor=lambda agent:SimpleNamespace(inspect_action=lambda action:{'is_valid':True}))
            client_cfg = QwenLocalConfig(system_prompt=cfg.system_prompts[0], enable_memory=True,
                memory_rounds=2, max_tokens=160, temperature=0)
            native, candidate = RealtimeQwenAgent(client_cfg), RealtimeQwenAgent(client_cfg)
            text = '<think>Observe.</think><tool_call>{"name":"wait","arguments":{}}</tool_call>'
            def send(payload):
                payloads.append(copy.deepcopy(payload))
                return {'choices':[{'message':{'content':text}}]}
            native.send_request = candidate.send_request = send
            gate = SimpleNamespace(check=AsyncMock(side_effect=[True,False,True]), remember=Mock())
            native.get_action(path)
            expected_first = payloads.pop()
            await s.act(candidate, 0, 'native_gated_step', gate=gate)
            self.assertEqual(payloads.pop(), expected_first)
            self.assertEqual((s.decisions, s.executed, len(inputs)), (1,1,1))
            before = candidate.memory_store.get_recent_memory_rounds()
            await s.act(candidate, 0, 'native_gated_step', gate=gate)
            self.assertEqual(payloads, [])
            self.assertEqual(candidate.memory_store.get_recent_memory_rounds(), before)
            self.assertEqual((s.decisions, s.executed, len(inputs)), (1,1,1))
            native.get_action(path)
            expected_second = payloads.pop()
            await s.act(candidate, 0, 'native_gated_step', gate=gate)
            self.assertEqual(payloads.pop(), expected_second)
            self.assertEqual((s.decisions, s.executed, len(inputs)), (2,2,2))
            self.assertEqual(captured, ['actor']*3)
            self.assertEqual(gate.remember.call_count, 2)

    async def test_actual_top1_gate_filters_then_fires_and_invalidates_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Journal(tmp)
            self.addCleanup(log.close)
            async def submit(role, episode, index, function, valid):
                return function()
            s = SimpleNamespace(observer_config=SimpleNamespace(gate=top1_config()),
                engine=SimpleNamespace(tokenizer=SimpleNamespace(word_start_ids={42},special_ids=set())),
                log=log, model=SimpleNamespace(submit=submit), fresh=lambda frame:True,
                valid=lambda episode:True, drop_frame=Mock())
            policy = NativeGatedPolicy(s, None, 0)
            frame = dict(frame_index=1,episode_id=0)
            self.assertTrue(await policy.check(frame))
            policy.gate.arm(0, ScoreResult(1.0,(42,),(0.0,)))
            policy.reference = {'frame':{'frame_index':0}}
            policy.score = Mock(side_effect=[ScoreResult(1.0,(42,),(0.0,)),ScoreResult(20.0,(42,),(3.0,))])
            self.assertFalse(await policy.check(frame))
            self.assertTrue(await policy.check(frame))
            self.assertIsNone(policy.reference)
            self.assertTrue(await policy.check(frame), 'Invalid native outputs must be allowed to retry')
            self.assertEqual(policy.score.call_count, 2)

    async def test_rearm_after_execution_and_no_wait_sleep_mode(self):
        events = []
        s = SimpleNamespace(observer_config=SimpleNamespace(gate=top1_config()),
            engine=SimpleNamespace(tokenizer=SimpleNamespace(word_start_ids=set(),special_ids=set())))
        policy = NativeGatedPolicy(s, None, 0)
        remaining = iter([True,True,False])
        s.valid = lambda episode:next(remaining)
        async def act(*args, **kwargs):
            self.assertIs(kwargs['gate'], policy)
            events.append('action_start')
            await asyncio.sleep(0)
            events.append('action_end')
            return {'action':'wait'}
        async def rearm(): events.append('rearm')
        s.act, policy.rearm = act, rearm
        await policy.run()
        self.assertEqual(events, ['action_start','action_end','rearm']*2)


@unittest.skipUnless((CHECKPOINT / 'config.json').is_file(), 'local Qwen3-VL checkpoint unavailable')
class NativeScoreContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        from backends.qwen3vl_prompt import TokenizerShim
        cls.processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
        cls.tokenizer = TokenizerShim(cls.processor)

    def test_score_preserves_native_text_history_and_changes_only_current_pixels(self):
        from backends.qwen3vl_vllm import QwenVLLMEngine
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/f'{i}.png' for i in range(3)]
            for path,color in zip(paths,['white','black','red']):Image.new('RGB',(320,192),color).save(path)
            engine = object.__new__(QwenVLLMEngine)
            engine.processor, engine.tokenizer = self.processor, self.tokenizer
            engine.max_pixels, engine.max_model_len = 262144, 16384
            client = RealtimeQwenAgent(QwenLocalConfig(system_prompt='NATIVE_RULES',enable_memory=True,memory_rounds=2))
            response = '<think>Left.</think><tool_call>{"name":"move_left","arguments":{}}</tool_call>'
            client.send_request = lambda payload:{'choices':[{'message':{'content':response}}]}
            client.get_action(paths[0]);client.get_action(paths[1])
            trace = client.pop_logged_interaction()
            ids = tuple(self.tokenizer(response).input_ids)
            policy = NativeGatedPolicy(SimpleNamespace(engine=engine,
                observer_config=SimpleNamespace(gate=top1_config())),client,0)
            policy.remember(dict(path=str(paths[1]),frame_index=1),trace)
            self.assertEqual(policy.pending['image_paths'],list(map(str,paths[:2])))
            self.assertEqual(policy.pending['response_ids'],ids)
            old = engine.load_frame(paths[1]);new = engine.load_frame(paths[2])
            armed = prepare_response_score(engine,policy.pending['request'],policy.pending['image_paths'],old,ids)
            checked = prepare_response_score(engine,trace['structured_request'],paths[:2],new,ids)
            native_text = self.processor.apply_chat_template(trace['structured_request']['messages'],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)
            self.assertEqual(armed.token_ids[:armed.raw_label_span[0]],tuple(self.tokenizer(native_text).input_ids))
            with Image.open(paths[0]) as first, Image.open(paths[1]) as second:
                processed = self.processor(text=[native_text],images=[first.convert('RGB'),second.convert('RGB')],
                    size={'shortest_edge':65536,'longest_edge':262144},return_tensors='pt')
            self.assertEqual(armed.expected_ids[:armed.answer_span[0]],tuple(processed.input_ids[0].tolist()))
            self.assertEqual(armed.token_ids,checked.token_ids)
            self.assertEqual(armed.expected_ids,checked.expected_ids)
            self.assertEqual(armed.frames[0].key,checked.frames[0].key)
            self.assertNotEqual(armed.frames[-1].key,checked.frames[-1].key)
            a,b=armed.answer_span
            self.assertEqual(armed.expected_ids[a:b],ids)
            self.assertIn('NATIVE_RULES',native_text)
            self.assertNotIn('Visible screen observations',native_text)


if __name__ == '__main__':
    unittest.main()
