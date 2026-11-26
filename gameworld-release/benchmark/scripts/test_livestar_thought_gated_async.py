"""Concurrency, native history isolation, no-revise and thought-span contracts."""
import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
LS = ROOT.parent
sys.path[:0] = [str(ROOT), str(LS), str(LS/'inference')]
from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.harnesses.livestar_thought_gated_async import LiveStarThoughtGatedAsyncPolicy, thinking_indices
from runtime.realtime_common import Journal, ModelQueue
from runtime.realtime_supervisor import RealtimeSupervisor
from streaming_config import GateConfig


class Tokenizer:
    parts = {1:'<think>', 2:'Move', 3:' right.', 4:'</think>', 5:'<tool_call>',
        6:'<function=wait>\n</function>', 7:'</tool_call>', 8:' ', 9:'<|im_end|>'}
    special_ids = {1,4,9}
    word_start_ids = {2,3,6}
    def decode(self, ids, **kwargs):
        return ''.join(self.parts[i] for i in ids)


class SpanTests(unittest.TestCase):
    def test_only_completed_native_thinking_and_no_action_markup(self):
        t = Tokenizer()
        self.assertEqual(thinking_indices(t,[1,8,2,3,4,5,6,7,9]),[2,3])
        self.assertEqual(thinking_indices(t,[2,3,4,5,6,7]),[0,1])
        self.assertEqual(thinking_indices(t,[2,3,5,6]),[])
        self.assertEqual(thinking_indices(t,[1,2,5,6,4]),[1])
        self.assertEqual(thinking_indices(t,[4,5,6]),[])

    def test_fresh_scored_never_verifies_or_retains_previous_prefix(self):
        from benchmark.scripts.test_livestar_native import decoder, Prompt
        d = decoder('fresh_scored')
        d.score = Mock(side_effect=AssertionError('revise is disabled'))
        with patch('runtime.harnesses.livestar_native.prepare_request',return_value=Prompt()), patch(
                'runtime.harnesses.livestar_native.generate_native_action',return_value=dict(
                    token_ids=[10,20,30,40,70,60,99],token_nll=[.1]*7,finish_reason='stop')) as generate:
            result = d.decide({},['frame'])
        self.assertEqual(generate.call_args.args[2],2048)
        self.assertEqual(generate.call_args.args[1].token_ids,(1,2))
        self.assertEqual(generate.call_args.kwargs['logprobs'],0)
        self.assertEqual(result['trace']['retained_tokens'],0)
        self.assertIsNone(result['trace']['gate_fire'])


class AsyncPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        from PIL import Image
        self.path = self.root/'000001.png'
        Image.new('RGB',(16,16)).save(self.path)
        args = parser().parse_args(['--config','29_tetris+29_01+qwen3.5-9b',
            '--harness','livestar-thought-gated-async','--seed','7','--out-dir',str(self.root),
            '--wall-budget-sec','0','--action-budget','3','--action-gate-poll-sec','.005'])
        cfg = build_runtime_config(args.config)
        gate = GateConfig(alpha=1.03,k=1,theta=1,exclude_special=True,num_runs=1,recall_in_context=False)
        engine = NS(tokenizer=Tokenizer(),answer_policy=NS(eos_token_ids=[9]))
        s = RealtimeSupervisor(cfg,args,engine=engine,observer_config=NS(gate=gate))
        s.log.close()
        s.log = Journal(self.root)
        s.model = ModelQueue(s.log)
        s.model.start()
        self.input_times=[]
        self.duration=.04
        self.generation_delay=.002
        self.score_delay=.001
        self.frames=0
        async def capture(role):
            self.frames+=1
            now=s.log.now()
            return dict(frame_index=self.frames,episode_id=s.episode,path=str(self.path),
                capture_start_mono=now,capture_end_mono=now,evidence_source_time=now)
        async def execute(agent,action):
            self.input_times.append(s.log.now())
            s.env.wait_callback()
            await asyncio.sleep(self.duration)
        s.capture=capture
        s.evaluate_once=AsyncMock(return_value=False)
        s.env=NS(execute_action=execute,
            _get_executor=lambda agent:NS(inspect_action=lambda action:dict(is_valid=True)))
        client=s.make_client(0)
        p=LiveStarThoughtGatedAsyncPolicy(s,client,0)
        self.payloads=[]
        def decide(payload,paths):
            time.sleep(self.generation_delay)
            self.payloads.append(copy.deepcopy(payload))
            ids=(2,3,4,5,6,7,9)
            p.decoder.target=dict(ids=ids,nll=(.1,)*len(ids))
            return dict(text=Tokenizer().decode(ids[:-1]),finish_reason='stop',trace=dict(
                mode='fresh_scored',gate_fire=None,retained_tokens=0,generated_tokens=len(ids),route='fresh'))
        def score(*args,**kwargs):
            time.sleep(self.score_delay)
            return dict(nll=self.losses)
        self.losses=[.1,.1]
        p.decoder.decide=decide
        p.decoder.score=Mock(side_effect=score)
        self.s,self.client,self.policy=s,client,p

    async def asyncTearDown(self):
        self.s.stop.set()
        await self.s.model.close()
        self.s.log.close()
        self.tmp.cleanup()

    def rows(self,name):
        path=self.root/(name+'.jsonl')
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    async def run_policy(self):
        await asyncio.wait_for(self.policy.run(),2)

    async def test_silence_still_advances_immediately_on_action_completion(self):
        await self.run_policy()
        self.assertEqual((self.s.decisions,self.s.executed),(3,3))
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')],['bootstrap','action_end','action_end'])
        self.assertLess(self.s.log.now(),.8)
        self.assertTrue(all(p['chat_template_kwargs']['enable_thinking'] for p in self.payloads))
        self.assertEqual([len(p['messages']) for p in self.payloads],[2,4,6])

    async def test_fire_precomputes_exactly_one_next_action_and_merges_end_trigger(self):
        self.losses=[1.2,.1]
        await self.run_policy()
        gen=self.rows('async_generations')
        actions=self.rows('async_actions')
        self.assertEqual(len(gen),3)
        self.assertEqual([g['trigger'] for g in gen],['bootstrap','gate','gate'])
        self.assertLess(gen[1]['start'],actions[0]['action_end'])
        self.assertGreaterEqual(actions[1]['action_submit'],actions[0]['action_end'])
        self.assertEqual(len(self.rows('async_commits')),3)
        self.assertEqual(self.s.executed,3)  # reserving final generation must not stop previous execution

    async def test_candidate_history_is_private_until_input_is_submitted(self):
        before=copy.deepcopy(self.client.memory_store.get_recent_memory_rounds())
        packet=await self.policy.generate('bootstrap')
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),before)
        self.assertFalse(packet['committed'])
        await self.s.act(self.client,0,'bootstrap',generated=packet)
        self.assertTrue(packet['committed'])
        self.assertNotEqual(self.client.memory_store.get_recent_memory_rounds(),before)

    async def test_expired_outputs_consume_budget_but_never_commit_history(self):
        self.s.args.max_evidence_age_sec=.005
        self.generation_delay=.02
        await self.run_policy()
        self.assertEqual((self.s.decisions,self.s.executed),(3,0))
        self.assertEqual(len(self.payloads),3)
        self.assertEqual(self.rows('async_commits'),[])
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_action_end_cancels_gate_wait_but_not_its_model_transaction(self):
        self.score_delay=.07
        self.duration=.02
        await self.run_policy()
        self.assertEqual((self.s.decisions,self.s.executed),(3,3))
        queue=self.rows('model_queue')
        self.assertTrue(any(q['abandoned'] and q['role']=='action_gate' for q in queue))
        self.assertTrue(all(a['ready']<=b['start'] for a,b in zip(queue,queue[1:])))

    async def test_reset_cancellation_never_submits_pending_candidate(self):
        self.losses=[1.2,.1]
        self.generation_delay=.03
        self.duration=.2
        job=asyncio.create_task(self.policy.run())
        while len(self.rows('async_generations'))<2:
            await asyncio.sleep(.005)
        self.s.episode+=1
        job.cancel()
        await asyncio.gather(job,return_exceptions=True)
        self.assertEqual(self.s.executed,1)
        self.assertEqual(len(self.rows('async_commits')),1)

    async def test_final_reserved_generation_cancelled_by_reset_still_terminates_budget(self):
        self.s.decisions=self.s.args.action_budget
        self.s.episode=self.policy.episode=1
        await self.run_policy()
        self.assertTrue(self.s.stop.is_set())
        self.assertEqual(self.s.reason,'action_budget')
        self.s.evaluate_once.assert_awaited_once_with(allow_reset=False)
        self.assertEqual(self.payloads,[])


if __name__=='__main__':
    unittest.main()
