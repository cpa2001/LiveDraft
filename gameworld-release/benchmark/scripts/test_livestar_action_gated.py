"""Action admission, frozen scoring context, memory isolation and idle wakeup."""
import asyncio
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
LS = ROOT.parent
sys.path[:0] = [str(ROOT), str(LS), str(LS/'inference')]
from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.harnesses.livestar_action_gated import LiveStarActionGatedPolicy
from runtime.realtime_common import Journal
from runtime.realtime_supervisor import RealtimeSupervisor
from streaming_config import GateConfig


class ActionGateTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        from PIL import Image
        self.path = self.root/'000001.png'
        Image.new('RGB',(32,32),'white').save(self.path)
        args = parser().parse_args(['--config','29_tetris+29_01+qwen3.5-9b',
            '--harness','livestar-action-gated','--seed','0','--out-dir',str(self.root),
            '--wall-budget-sec','0','--gate-theta','1'])
        cfg = build_runtime_config(args.config)
        config = GateConfig(alpha=1.03,k=1,theta=1,exclude_special=True,num_runs=1,recall_in_context=False)
        engine = NS(tokenizer=NS(word_start_ids={42},special_ids={99}), answer_policy=NS(eos_token_ids=[99]))
        s = RealtimeSupervisor(cfg,args,engine=engine,observer_config=NS(gate=config))
        s.log = Journal(self.root)
        self.addCleanup(s.log.close)
        self.t = 0.0
        s.log.now = lambda:self.t
        self.payloads, self.inputs, self.frames = [], [], []
        async def capture(role):
            f = dict(frame_index=len(self.frames),episode_id=0,path=str(self.path),
                capture_start_mono=self.t,capture_end_mono=self.t,evidence_source_time=self.t)
            self.frames.append(f)
            return f
        async def submit(role,episode,index,function,valid):
            self.assertTrue(valid())
            return function()
        async def execute(agent,action):
            self.inputs.append(action)
            s.env.wait_callback()
            await asyncio.sleep(0)
        s.capture = capture
        s.model = NS(submit=submit)
        s.env = NS(execute_action=execute,
            _get_executor=lambda agent:NS(inspect_action=lambda action:{'is_valid':True}))
        client = s.make_client(0)
        policy = LiveStarActionGatedPolicy(s,client,0)
        def decide(payload,paths):
            self.payloads.append(copy.deepcopy(payload))
            policy.decoder.target = dict(ids=(42,99),nll=(.1,.1))
            return dict(text='<tool_call>\n<function=wait>\n</function>\n</tool_call>',
                finish_reason='stop',trace={})
        policy.decoder.decide = decide
        policy.decoder.score = Mock(return_value=dict(nll=[.1,.1]))
        self.s, self.client, self.policy = s, client, policy

    async def act(self):
        return await self.s.act(self.client,0,'test',gate=self.policy)

    async def test_silent_checks_neither_generate_act_update_memory_nor_rearm(self):
        await self.act()
        memory = copy.deepcopy(self.client.memory_store.get_recent_memory_rounds())
        reference = self.policy.reference
        target = self.policy.decoder.target
        for t in (.2,.4):
            self.t = t
            self.assertIsNone(await self.act())
        self.assertEqual((self.s.decisions,self.s.executed,len(self.payloads),len(self.inputs)),(1,1,1,1))
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),memory)
        self.assertIs(self.policy.reference,reference)
        self.assertIs(self.policy.decoder.target,target)
        for call in self.policy.decoder.score.call_args_list:
            self.assertEqual(call.args[0],reference['request'])
            self.assertEqual(call.args[2],(42,99))

    async def test_natural_gate_fires_and_allows_a_new_native_action(self):
        await self.act()
        old = self.policy.reference
        self.t = .2
        self.policy.decoder.score.return_value = dict(nll=[1.2,.1])
        self.assertIsNotNone(await self.act())
        self.assertEqual((self.s.decisions,self.s.executed,len(self.payloads)),(2,2,2))
        self.assertIsNot(self.policy.reference,old)
        rows=[json.loads(x) for x in (self.root/'action_gate_decisions.jsonl').read_text().splitlines()]
        self.assertEqual(rows[-1]['reason'],'gate')
        self.assertTrue(rows[-1]['gate_fire'])

    async def test_idle_wakeup_is_separate_from_natural_gate_and_skips_expired_check(self):
        await self.act()
        self.t = 1.01
        await self.act()
        self.assertEqual((self.s.decisions,self.s.executed),(2,2))
        self.policy.decoder.score.assert_not_called()
        rows=[json.loads(x) for x in (self.root/'action_gate_decisions.jsonl').read_text().splitlines()]
        self.assertEqual(rows[-1]['reason'],'max_idle')
        self.assertIsNone(rows[-1]['gate_fire'])

    async def test_scoring_changes_only_latest_image_path(self):
        await self.act()
        reference = copy.deepcopy(self.policy.reference)
        reference['paths'] = ['history0.png','history1.png','old.png']
        self.policy.score_frame(dict(frame_index=7,path='new.png'),reference)
        call = self.policy.decoder.score.call_args
        self.assertEqual(call.args[0],reference['request'])
        self.assertEqual(call.args[1],['history0.png','history1.png','new.png'])
        self.assertEqual(reference['paths'],['history0.png','history1.png','old.png'])

    async def test_loop_clears_failed_actor_but_keeps_reference_on_silence(self):
        p = self.policy
        calls=[]
        p.reference=object()
        p.decoder.target=object()
        async def act(*args,**kwargs):
            self.assertIs(kwargs['gate'],p)
            calls.append(1)
            p.allowed=len(calls)==2
            if len(calls)==2:
                self.assertIsNotNone(p.reference)
                self.assertIsNotNone(p.decoder.target)
            return None
        self.s.valid=lambda episode:len(calls)<2
        self.s.act=act
        await p.run()
        self.assertIsNone(p.reference)
        self.assertIsNone(p.decoder.target)


if __name__ == '__main__':
    unittest.main()
