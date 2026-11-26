"""Thinking/label/action boundaries, budgets, history and age-disabled execution."""
import asyncio
import copy
import json
import math
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmark.scripts import test_livestar_thought_gated_async as existing
from benchmark.scripts.test_livestar_native import Prompt
from benchmark.scripts.analyze_harness_rt import analyze_record, intent_gate_violations, think_then_gate_violations
from runtime.harnesses.livestar_think_then_gate_async import LiveStarThinkThenGateAsyncPolicy


MODULE='runtime.harnesses.livestar_think_then_gate_async.'
ROOT=Path(__file__).resolve().parents[2]


class Tokenizer(existing.Tokenizer):
    parts={**existing.Tokenizer.parts,10:'0',11:'1',12:'\n\n'}

    def __call__(self,text):
        return NS(input_ids=[{'0':10,'1':11,'</think>':4,'\n\n':12}[text]])


class ThinkThenGateTests(unittest.IsolatedAsyncioTestCase):
    rows=existing.AsyncPolicyTests.rows

    async def asyncSetUp(self):
        await existing.AsyncPolicyTests.asyncSetUp(self)
        self.s.args.harness='livestar-think-then-gate-async'
        self.s.args.max_evidence_age_sec=0
        e=self.s.engine
        e.tokenizer=Tokenizer();e.prefix_cache=True;e.calls=[];e.max_model_len=16384
        e.SamplingParams=lambda **kw:NS(**kw)
        self.p_need=.9;self.thought_ids=[2,3,4];self.think_delay=.002
        self.thinking_prompts=[];self.gate_prompts=[];self.generated=[];self.prepared=[]

        def run(prompt,params,kind):
            if kind=='answer':
                self.thinking_prompts.append((prompt,params))
                time.sleep(self.think_delay)
                return NS(outputs=[NS(token_ids=list(self.thought_ids),finish_reason='stop')])
            self.gate_prompts.append(prompt)
            p=self.p_need
            return NS(outputs=[NS(token_ids=[11 if p>.5 else 10],logprobs=[
                {10:NS(logprob=math.log(1-p)),11:NS(logprob=math.log(p))}])])

        e._run=Mock(side_effect=run)
        self.client=self.s.make_client(0)
        self.policy=LiveStarThinkThenGateAsyncPolicy(self.s,self.client,0)

        def prepare(engine,payload,paths):
            self.prepared.append(copy.deepcopy(payload))
            return Prompt(token_ids=(100,len(payload['messages'])),
                expected_ids=(100,len(payload['messages']),200))

        def generate(engine,prompt,budget,**kw):
            self.generated.append((prompt,budget))
            time.sleep(self.generation_delay)
            return dict(token_ids=[5,6,7,9],finish_reason='stop')

        self.patches=[patch(MODULE+'prepare_request',side_effect=prepare),
            patch(MODULE+'generate_native_action',side_effect=generate)]
        for p in self.patches:p.start()

    async def asyncTearDown(self):
        await existing.AsyncPolicyTests.asyncTearDown(self)
        for p in reversed(self.patches):p.stop()

    async def until_checks(self,n):
        job=asyncio.create_task(self.policy.run())
        try:
            async with asyncio.timeout(2):
                while len(self.rows('intent_gate_checks'))<n:await asyncio.sleep(.005)
            self.s.stop.set()
        finally:
            job.cancel();await asyncio.gather(job,return_exceptions=True)

    def audit(self):
        self.assertEqual(intent_gate_violations(self.rows('async_generations'),
            self.rows('intent_gate_checks'),self.rows('intent_gate_admissions'),.5),[])
        self.assertEqual(think_then_gate_violations(self.rows('shared_context_continuations'),
            self.rows('intent_gate_checks'),self.rows('intent_gate_admissions'),
            self.rows('thinking_traces'),self.rows('thinking_failures'),
            self.rows('decisions'),self.s.args.actor_max_tokens),[])

    async def test_thinking_gate_action_use_exact_same_prefix_and_two_round_history(self):
        self.s.args.action_budget=4
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed),(4,4))
        self.assertEqual([len(p['messages']) for p in self.prepared],[2,4,6,6])
        self.assertTrue(all(p['chat_template_kwargs']=={'enable_thinking':True} for p in self.prepared))
        self.assertTrue(self.client.config.enable_thinking)
        self.assertNotIn('Never emit a think',self.client.config.system_prompt)
        for i,(prompt,budget) in enumerate(self.generated):
            n=len(self.prepared[i]['messages'])
            self.assertEqual(prompt.expected_ids,(100,n,200,2,3,4,12,11))
            self.assertEqual(budget,2043)
            if i:
                self.assertEqual(self.gate_prompts[i-1].expected_ids,prompt.expected_ids[:-1])
        history=self.prepared[1]['messages'][2]['content'][0]['text']
        self.assertIn('Move right.</think>\n\n1',history)
        self.assertNotIn('Decision and action',self.s.config.system_prompts[0])
        self.audit()

    async def test_zero_label_discards_thinking_without_action_or_history_commit(self):
        self.p_need=.1
        await self.until_checks(5)
        self.assertEqual((self.s.decisions,self.s.executed),(1,1))
        self.assertEqual(len(self.generated),1)
        self.assertGreater(len(self.thinking_prompts),1)
        self.assertEqual(self.rows('intent_gate_admissions'),[])
        self.assertEqual(sum(e.role=='assistant' for e in self.client.memory_store.get_recent_memory_rounds()),1)
        self.assertIsNone(self.policy.shared_context)
        self.audit()

    async def test_truncated_thinking_consumes_budget_without_gate_or_action(self):
        self.s.args.actor_max_tokens=8
        self.thought_ids=[2]*8
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed,self.s.invalid),(3,0,3))
        self.assertEqual(self.generated,[])
        self.assertEqual(self.gate_prompts,[])
        self.assertEqual(len(self.rows('thinking_failures')),3)
        self.assertEqual(self.rows('intent_gate_admissions'),[])
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])
        self.assertEqual(self.s.reason,'action_budget')
        self.audit()

    async def test_eos_without_think_end_is_failed_decision(self):
        self.thought_ids=[2,9]
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed),(3,0))
        self.assertTrue(all(f['reason']=='thinking_ended_without_close' for f in self.rows('thinking_failures')))
        self.audit()

    async def test_closed_thinking_leaves_no_room_for_action(self):
        self.s.args.actor_max_tokens=5
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed),(3,0))
        self.assertEqual(self.generated,[])
        self.audit()

    async def test_native_parser_only_sees_action_suffix_not_tool_calls_in_thinking(self):
        self.thought_ids=[5,6,7,2,4]
        packet=await self.policy.generate('bootstrap')
        self.assertEqual(packet['action']['tool_name'],'wait')
        # The thought contains a valid call; an empty answer must not execute it.
        frame=await self.s.capture('observer')
        self.assertTrue(await self.policy.check_intent(frame))
        with patch(MODULE+'generate_native_action',return_value=dict(token_ids=[9],finish_reason='stop')):
            packet=await self.policy.generate('intent_gate',frame)
        self.assertIsNone(packet['action'])
        await self.s.act(self.client,0,'intent_gate',generated=packet)
        self.assertEqual(self.s.executed,0)
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_history_commits_only_after_submission_and_no_thought_reuse(self):
        packet=await self.policy.generate('bootstrap')
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])
        await self.s.act(self.client,0,'bootstrap',generated=packet)
        accepted=copy.deepcopy(self.client.memory_store.get_recent_memory_rounds())
        frame=await self.s.capture('observer')
        self.assertTrue(await self.policy.check_intent(frame))
        packet=await self.policy.generate('intent_gate',frame)
        self.assertEqual(len(self.thinking_prompts),2)
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),accepted)
        self.assertFalse(packet['committed'])
        self.policy.current_packet=packet
        self.assertLess(packet['turn_start'],packet['start'])
        self.assertEqual(self.policy.execution_state()['last_generation_seconds'],
            packet['ready']-packet['turn_start'])

    async def test_missing_label_fallback_scores_after_exact_thinking_prefix(self):
        run=self.s.engine._run.side_effect
        def missing(prompt,params,kind):
            if kind=='answer':return run(prompt,params,kind)
            return NS(outputs=[NS(token_ids=[10],logprobs=[{10:NS(logprob=-.3)}])])
        self.s.engine._run.side_effect=missing
        self.policy.decoder.score=Mock(return_value=dict(nll=[1.3]))
        frame=await self.s.capture('observer')
        self.assertFalse(await self.policy.check_intent(frame))
        base=self.policy.decoder.score.call_args.kwargs['base']
        self.assertEqual(base.expected_ids,(100,2,200,2,3,4,12))
        self.assertIsNone(base.answer_span)
        self.assertEqual(self.policy.decoder.score.call_args.args[2],[11])

    async def test_age_disabled_accepts_old_pixels_but_rejects_old_episode(self):
        capture=self.s.capture
        async def old_capture(role):
            frame=await capture(role);frame['evidence_source_time']-=10;return frame
        self.s.capture=old_capture
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual(self.s.executed,3)
        self.assertTrue(all(a['evidence_age_seconds']>=10 for a in self.rows('action_submissions')))
        frame=await old_capture('observer')
        self.s.stop.clear()
        self.assertTrue(self.s.fresh(frame))
        self.s.episode+=1
        self.assertFalse(self.s.fresh(frame))
        self.audit()

    async def test_positive_age_limit_still_rejects_stale_action(self):
        self.s.args.max_evidence_age_sec=.005;self.think_delay=.02;self.p_need=.1
        await self.until_checks(3)
        self.assertEqual((self.s.decisions,self.s.executed),(1,0))
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_episode_or_action_version_change_during_thinking_rejects_gate(self):
        run=self.s.engine._run.side_effect
        def invalidate(prompt,params,kind):
            value=run(prompt,params,kind)
            if kind=='intent_gate':self.s.action_seq+=1
            return value
        self.s.engine._run.side_effect=invalidate
        frame=await self.s.capture('observer')
        self.assertFalse(await self.policy.check_intent(frame))
        self.assertIsNone(self.policy.shared_context)
        self.assertEqual(self.rows('intent_gate_checks')[-1]['reason'],'expired')

    async def test_frozen_prompt_mutation_rejected(self):
        frame=await self.s.capture('observer')
        self.assertTrue(await self.policy.check_intent(frame))
        self.policy.shared_context['payload']['messages'][0]['content']='changed'
        with self.assertRaisesRegex(RuntimeError,'mutated'):
            await self.policy.generate('intent_gate',frame)
        self.assertEqual(self.generated,[])

    async def test_reset_cancellation_never_submits_thinking_candidate(self):
        self.think_delay=.04
        job=asyncio.create_task(self.policy.run())
        while not self.thinking_prompts:await asyncio.sleep(.001)
        self.s.episode+=1;job.cancel()
        await asyncio.gather(job,return_exceptions=True)
        self.assertEqual(self.s.executed,0)
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_stall_timeout_stops_repeated_silent_thinking_without_new_action(self):
        self.p_need=.1;self.s.args.gate_stall_timeout_sec=.15
        jobs=[asyncio.create_task(self.policy.run()),asyncio.create_task(self.s.gate_stall_deadline())]
        try:
            await asyncio.wait_for(self.s.stop.wait(),2)
            self.assertEqual(self.s.reason,'gate_stall')
            self.assertEqual((self.s.decisions,self.s.executed),(1,1))
            self.assertGreater(len(self.thinking_prompts),1)
        finally:
            for j in jobs:j.cancel()
            await asyncio.gather(*jobs,return_exceptions=True)

    async def test_audit_detects_changed_thought_and_shared_budget(self):
        await asyncio.wait_for(self.policy.run(),2)
        cs=self.rows('shared_context_continuations');cs[1]['thinking_token_ids']=[2,4]
        cs[1]['action_token_budget']=2048
        issues=think_then_gate_violations(cs,self.rows('intent_gate_checks'),
            self.rows('intent_gate_admissions'),self.rows('thinking_traces'),[],self.rows('decisions'),2048)
        self.assertIn('thinking_prefix_differs_from_generated_thought',issues)
        self.assertIn('thinking_action_prefix_mismatch',issues)
        self.assertIn('thinking_action_budget_bypass',issues)

    async def test_complete_record_audit_accepts_thinking_and_disabled_age_limit(self):
        capture=self.s.capture
        async def old_capture(role):
            frame=await capture(role);frame['evidence_source_time']-=10;return frame
        self.s.capture=old_capture
        await asyncio.wait_for(self.policy.run(),2)
        meta=dict(args=dict(actor_max_tokens=2048,max_evidence_age_sec=0,wall_budget_sec=0),
            action_gate=dict(threshold=.5),native_draft=dict(full_response_reuse=False))
        (self.root/'run_config.json').write_text(json.dumps(meta))
        a=self.rows('action_submissions')[0]
        self.s.log.append('input_events',device='keyboard',method='press',args=['x'],kwargs={},
            **{k:a[k] for k in ('episode_id','frame_index','time','evidence_age_seconds')})
        record=dict(run_id='test',output=str(self.root),game='29_tetris',task='29_01',seed=7,
            harness='livestar-think-then-gate-async',status='completed')
        result=analyze_record(record,self.root)
        self.assertEqual(result['violations'],[])
        self.assertGreater(result['thinking_model_seconds'],0)
        self.assertEqual(result['thinking_output_tokens'],9)
        meta['args']['max_evidence_age_sec']=3
        (self.root/'run_config.json').write_text(json.dumps(meta))
        self.assertIn('stale_input',analyze_record(record,self.root)['violations'])

    async def test_unstarted_record_does_not_require_completed_metadata(self):
        record=dict(run_id='unstarted',game='29_tetris',task='29_01',seed=7,
            harness='livestar-think-then-gate-async',status='pending')
        self.assertEqual(analyze_record(record,self.root)['violations'],[])
        record['status']='error'
        issues=analyze_record(record,self.root)['violations']
        self.assertIn('missing_intent_gate_metadata',issues)
        self.assertIn('missing_think_then_gate_metadata',issues)


class ConfigurationTests(unittest.TestCase):
    def test_suites_resolve_thinking_policy_and_record_correct_metadata(self):
        import yaml
        import run_harness_rt as runner
        for scope,count in [('representative8',8),('full168',168)]:
            with self.subTest(scope=scope),tempfile.TemporaryDirectory() as out:
                suite=yaml.safe_load((ROOT/'benchmark/suites'/
                    f'harness_rt_qwen35_9b_think_then_gate_{scope}_noage_stall180_step400_seed7.yaml').read_text())
                self.assertEqual(len(suite['cases']),count)
                self.assertEqual(suite['harnesses'],['livestar-think-then-gate-async'])
                case=suite['cases'][0]
                argv=['--config',f'{case["game"]}+{case["task"]}+{suite["model"]}',
                    '--seed','7','--out-dir',out]
                for key,value in suite['parameters'].items():
                    flag='--'+key.replace('_','-')
                    argv+=([flag] if value else []) if isinstance(value,bool) else [flag,str(value)]
                args=runner.parser().parse_args(argv)
                with patch.object(runner,'source_identity',return_value={}),patch.object(
                        runner,'game_library_identity',return_value={}),patch.object(
                        runner,'setup_logging'),patch.object(runner.subprocess,'check_output',return_value='test'),patch.object(
                        runner.requests,'get',side_effect=RuntimeError('metadata-only')):
                    with self.assertRaisesRegex(RuntimeError,'metadata-only'):
                        runner.run_once(args)
                meta=json.loads((Path(out)/'run_config.json').read_text())
                self.assertEqual(meta['action_gate']['policy_version'],'shared_think_then_gate_v1')
                self.assertTrue(meta['action_enable_thinking'])
                self.assertFalse(meta['evidence_age_expiry_enabled'])
                self.assertTrue(meta['action_gate']['output_budget_includes_thinking'])
                self.assertEqual(meta['args']['gate_stall_timeout_sec'],180)
                self.assertNotIn('status', meta['policy_profile'])

    def test_age_default_and_invalid_values_are_explicit(self):
        import run_harness_rt as runner
        with tempfile.TemporaryDirectory() as out:
            args=runner.parser().parse_args(['--config','29_tetris+29_01+qwen3.5-9b',
                '--harness','livestar-think-then-gate-async','--seed','7','--out-dir',out])
            self.assertEqual(args.max_evidence_age_sec,3)
            for value in [-1,float('nan'),float('inf')]:
                args.max_evidence_age_sec=value
                with self.assertRaisesRegex(ValueError,'max_evidence_age_sec'):
                    runner.run_once(args)


if __name__=='__main__':unittest.main()
