"""One-context gate/action continuation, native memory and no-thinking contracts."""
import asyncio
import copy
import math
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmark.scripts import test_livestar_thought_gated_async as existing
from benchmark.scripts.test_livestar_native import Prompt
from runtime.harnesses.livestar_intent_shared_async import LiveStarIntentSharedAsyncPolicy
from benchmark.scripts.analyze_harness_rt import shared_context_violations, intent_gate_violations, analyze_record


class Tokenizer(existing.Tokenizer):
    parts = {**existing.Tokenizer.parts, 10:'0', 11:'1'}
    def __call__(self, text):
        return NS(input_ids=[10 if text=='0' else 11])


class SharedIntentTests(unittest.IsolatedAsyncioTestCase):
    rows = existing.AsyncPolicyTests.rows

    async def asyncSetUp(self):
        await existing.AsyncPolicyTests.asyncSetUp(self)
        self.s.args.harness='livestar-intent-shared-async'
        e=self.s.engine
        e.tokenizer=Tokenizer();e.prefix_cache=True;e.calls=[];e.max_model_len=16384
        e.SamplingParams=lambda **kw:NS(**kw)
        self.p_need=.9
        def score(prompt,params,kind):
            p=self.p_need
            return NS(outputs=[NS(token_ids=[11 if p>.5 else 10], logprobs=[
                {10:NS(logprob=math.log(1-p)),11:NS(logprob=math.log(p))}])])
        e._run=Mock(side_effect=score)
        self.client=self.s.make_client(0)
        self.policy=LiveStarIntentSharedAsyncPolicy(self.s,self.client,0)
        self.prepared=[];self.generated=[]
        def prepare(engine,payload,paths):
            self.prepared.append(copy.deepcopy(payload))
            return Prompt(token_ids=(100,len(payload['messages'])),
                expected_ids=(100,len(payload['messages']),200))
        def generate(engine,prompt,budget,**kwargs):
            self.generated.append((prompt,budget))
            time.sleep(self.generation_delay)
            return dict(token_ids=[5,6,7,9],token_nll=[.1]*4,finish_reason='stop')
        self.patches=[patch('runtime.harnesses.livestar_intent_shared_async.prepare_request',side_effect=prepare),
            patch('runtime.harnesses.livestar_intent_shared_async.generate_native_action',side_effect=generate)]
        for p in self.patches:p.start()

    async def asyncTearDown(self):
        await existing.AsyncPolicyTests.asyncTearDown(self)
        for p in reversed(self.patches):p.stop()

    async def stop_after_checks(self,n):
        job=asyncio.create_task(self.policy.run())
        try:
            async with asyncio.timeout(2):
                while len(self.rows('intent_gate_checks'))<n:await asyncio.sleep(.005)
            self.s.stop.set()
        finally:
            job.cancel();await asyncio.gather(job,return_exceptions=True)

    async def test_same_prompt_prefix_and_history_used_for_gate_and_action(self):
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed),(3,3))
        self.assertFalse(self.client.config.enable_thinking)
        self.assertEqual([len(p['messages']) for p in self.prepared],[2,4,6])
        self.assertTrue(all(p['chat_template_kwargs']=={'enable_thinking':False} for p in self.prepared))
        self.assertEqual(len({p['messages'][0]['content'] for p in self.prepared}),1)
        self.assertNotIn('Decision prefix',self.s.config.system_prompts[0])
        for request,(prompt,budget) in zip(self.prepared,self.generated):
            self.assertEqual(prompt.token_ids,(100,len(request['messages']),11))
            self.assertEqual(prompt.expected_ids,(100,len(request['messages']),200,11))
            self.assertEqual(budget,2047)
        assistant=self.prepared[1]['messages'][2]['content'][0]['text']
        self.assertTrue(assistant.startswith('1<tool_call>'))
        self.assertEqual(intent_gate_violations(self.rows('async_generations'),self.rows('intent_gate_checks'),
            self.rows('intent_gate_admissions'),.5),[])
        self.assertEqual(shared_context_violations(self.rows('shared_context_continuations'),
            self.rows('intent_gate_checks'),self.rows('intent_gate_admissions'),2048),[])

    async def test_silence_discards_context_without_action_or_history_changes(self):
        self.p_need=.1;self.duration=.005
        await self.stop_after_checks(8)
        self.assertEqual((self.s.decisions,self.s.executed),(1,1))
        self.assertEqual(len(self.generated),1)
        self.assertEqual(sum(e.role=='assistant' for e in self.client.memory_store.get_recent_memory_rounds()),1)
        self.assertEqual(self.rows('intent_gate_admissions'),[])
        self.assertIsNone(self.policy.shared_context)

    async def test_stall_timeout_ends_silent_task_without_forcing_an_action(self):
        self.p_need=.1;self.duration=.005
        self.s.args.gate_stall_timeout_sec=.15
        self.s.last_decision_ready_at=self.s.log.now()
        jobs=[asyncio.create_task(self.policy.run()),
            asyncio.create_task(self.s.gate_stall_deadline())]
        try:
            await asyncio.wait_for(self.s.stop.wait(),2)
            self.assertEqual(self.s.reason,'gate_stall')
            self.assertIsNone(self.s.error)
            self.assertEqual((self.s.decisions,self.s.executed),(1,1))
            self.assertEqual(len(self.generated),1)
            self.assertGreaterEqual(self.s.elapsed-self.s.last_decision_ready_at,.15)
            self.assertEqual(self.rows('intent_gate_admissions'),[])
            self.assertEqual(sum(e.role=='assistant' for e in self.client.memory_store.get_recent_memory_rounds()),1)
        finally:
            for j in jobs:j.cancel()
            await asyncio.gather(*jobs,return_exceptions=True)

    async def test_new_decision_refreshes_stall_timer_but_observation_does_not(self):
        self.s.args.gate_stall_timeout_sec=.15
        self.s.last_decision_ready_at=self.s.log.now()
        job=asyncio.create_task(self.s.gate_stall_deadline())
        try:
            await self.policy.generate('bootstrap')
            first=self.s.last_decision_ready_at
            await asyncio.sleep(.09)
            frame=await self.s.capture('observer')
            self.assertTrue(await self.policy.check_intent(frame))
            await self.policy.generate('intent_gate',frame)
            second=self.s.last_decision_ready_at
            self.assertGreater(second,first)
            await asyncio.sleep(.08)
            self.assertFalse(self.s.stop.is_set())
            self.p_need=.1
            frame=await self.s.capture('observer')
            self.assertFalse(await self.policy.check_intent(frame))
            self.assertEqual(self.s.last_decision_ready_at,second)
            await asyncio.wait_for(job,1)
            self.assertEqual(self.s.reason,'gate_stall')
            self.assertGreaterEqual(self.s.elapsed-second,.15)
        finally:
            job.cancel();await asyncio.gather(job,return_exceptions=True)

    async def test_disabled_stall_timeout_preserves_unlimited_silence(self):
        self.s.args.gate_stall_timeout_sec=0
        self.s.last_decision_ready_at=-10000
        job=asyncio.create_task(self.s.gate_stall_deadline())
        try:
            await asyncio.sleep(.02)
            self.assertFalse(self.s.stop.is_set())
            self.s.stop.set()
            await asyncio.wait_for(job,1)
            self.assertIsNone(self.s.reason)
        finally:
            job.cancel();await asyncio.gather(job,return_exceptions=True)

    async def test_only_submission_commits_full_shared_reply(self):
        packet=await self.policy.generate('bootstrap')
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])
        await self.s.act(self.client,0,'bootstrap',generated=packet)
        accepted=copy.deepcopy(self.client.memory_store.get_recent_memory_rounds())
        self.assertEqual(sum(e.role=='assistant' for e in accepted),1)
        frame=await self.s.capture('observer')
        self.assertTrue(await self.policy.check_intent(frame))
        packet=await self.policy.generate('intent_gate',frame)
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),accepted)
        self.assertEqual(packet['interaction']['structured_request']['chat_template_kwargs'],{'enable_thinking':False})

    async def test_mutating_gate_payload_cannot_silently_create_another_actor_context(self):
        frame=await self.s.capture('observer')
        self.assertTrue(await self.policy.check_intent(frame))
        self.policy.shared_context['payload']['messages'][0]['content']='changed'
        with self.assertRaisesRegex(RuntimeError,'mutated'):
            await self.policy.generate('intent_gate',frame)
        self.assertEqual(self.generated,[])

    async def test_processor_image_normalization_cannot_mutate_frozen_context(self):
        def normalize(engine,payload,paths):
            # Match ProcessorMixin.apply_chat_template's in-place normalization.
            for message in payload['messages']:
                if isinstance(message.get('content'),list):
                    message['content']=[dict(type='image',url=c['image_url']['url'])
                        if c.get('type')=='image_url' else c for c in message['content']]
            return Prompt(token_ids=(100,),expected_ids=(100,200))
        with patch('runtime.harnesses.livestar_intent_shared_async.prepare_request',side_effect=normalize):
            initial=await self.policy.generate('bootstrap')
            await self.s.act(self.client,0,'bootstrap',generated=initial)
            frame=await self.s.capture('observer')
            self.assertTrue(await self.policy.check_intent(frame))
            frozen=copy.deepcopy(self.policy.shared_context['payload'])
            self.assertTrue(any(c['type']=='image_url' for m in frozen['messages']
                if isinstance(m.get('content'),list) for c in m['content']))
            packet=await self.policy.generate('intent_gate',frame)
            self.assertEqual(packet['interaction']['structured_request'],frozen)
        self.assertEqual(shared_context_violations(self.rows('shared_context_continuations'),
            self.rows('intent_gate_checks'),self.rows('intent_gate_admissions'),2048),[])

    async def test_partial_campaign_audit_handles_unstarted_tasks_and_missing_metadata(self):
        record=dict(run_id='unstarted',game='29_tetris',task='29_01',seed=7,
            harness='livestar-intent-shared-async',status='pending')
        self.assertEqual(analyze_record(record,self.root)['violations'],[])
        record['status']='error'
        issues=analyze_record(record,self.root)['violations']
        self.assertIn('missing_intent_gate_metadata',issues)
        self.assertIn('missing_shared_context_budget_metadata',issues)

    async def test_stale_generation_does_not_commit_and_gets_no_ungated_retry(self):
        self.s.args.max_evidence_age_sec=.005;self.generation_delay=.02;self.p_need=.1
        await self.stop_after_checks(5)
        self.assertEqual((self.s.decisions,self.s.executed),(1,0))
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_no_check_limit_and_no_timeout_fallback(self):
        self.p_need=.1;self.policy.check_serial=4000
        await self.stop_after_checks(4)
        self.assertGreater(self.rows('intent_gate_checks')[-1]['check_id'],4000)
        self.assertEqual(self.s.decisions,1)

    async def test_exhausted_budget_after_reset_terminates_without_bootstrap(self):
        self.s.decisions=self.s.args.action_budget
        await self.policy.run()
        self.assertEqual(self.s.reason,'action_budget')
        self.assertEqual(self.generated,[])

    async def test_missing_label_uses_same_prepared_context_for_exact_scoring(self):
        e=self.s.engine
        e._run=Mock(return_value=NS(outputs=[NS(token_ids=[10],logprobs=[{10:NS(logprob=-.3)}])]))
        self.policy.decoder.score=Mock(return_value=dict(nll=[1.3]))
        frame=await self.s.capture('observer')
        self.assertFalse(await self.policy.check_intent(frame))
        self.assertEqual(self.policy.decoder.score.call_args.kwargs['base'],e._run.call_args.args[0])
        self.assertEqual(self.policy.decoder.score.call_args.args[2],[11])

    async def test_audit_detects_context_switch_thinking_and_budget_bypass(self):
        await self.policy.run()
        cs=self.rows('shared_context_continuations');checks=self.rows('intent_gate_checks');permits=self.rows('intent_gate_admissions')
        c=copy.deepcopy(cs[1]);c['context_sha256']='another context';c['thinking']=True;c['action_token_budget']=2048
        issues=shared_context_violations([c],checks,permits,2048)
        self.assertIn('shared_actor_context_differs_from_gate',issues)
        self.assertIn('shared_actor_thinking_enabled',issues)
        self.assertIn('shared_decision_token_outside_budget',issues)


if __name__=='__main__':unittest.main()
