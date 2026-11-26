"""Strict binary admission, no completion/idle bypass, and exact label scoring."""
import asyncio
import copy
import math
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmark.scripts import test_livestar_thought_gated_async as existing
from runtime.harnesses.livestar_intent_gated_async import LiveStarIntentGatedAsyncPolicy, binary_probability
from benchmark.scripts.analyze_harness_rt import intent_gate_violations


class BinaryTokenizer(existing.Tokenizer):
    def __call__(self,text):
        return NS(input_ids=[10 if text=='0' else 11])


class IntentTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown=existing.AsyncPolicyTests.asyncTearDown
    rows=existing.AsyncPolicyTests.rows

    async def asyncSetUp(self):
        await existing.AsyncPolicyTests.asyncSetUp(self)
        old=self.policy
        self.s.args.harness='livestar-intent-gated-async'
        self.s.engine.tokenizer=BinaryTokenizer()
        self.policy=LiveStarIntentGatedAsyncPolicy(self.s,self.client,0)
        self.policy.decoder=old.decoder
        self.p_need=.1
        self.requests=[]
        def score(payload,paths,frame):
            self.requests.append((copy.deepcopy(payload),list(paths)))
            p=self.p_need() if callable(self.p_need) else self.p_need
            return dict(label_token_ids=[10,11],label_logprobs=[math.log(1-p),math.log(p)],
                p_need_action=p,label_probability_mass=1,greedy_token_id=11 if p>.5 else 10,fallback_token_ids=[])
        self.policy.score_intent=Mock(side_effect=score)

    async def stop_after_checks(self,n):
        job=asyncio.create_task(self.policy.run())
        try:
            async with asyncio.timeout(2):
                while len(self.rows('intent_gate_checks'))<n:
                    await asyncio.sleep(.005)
            self.s.stop.set()
        finally:
            job.cancel()
            await asyncio.gather(job,return_exceptions=True)

    async def test_silent_gate_never_generates_on_action_end_or_idle(self):
        self.duration=.01
        await self.stop_after_checks(10)
        self.assertEqual((self.s.decisions,self.s.executed),(1,1))
        self.assertEqual(len(self.payloads),1)
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')],['bootstrap'])
        self.assertTrue(any(not c['executor_status']['action_in_progress'] for c in self.rows('intent_gate_checks')))
        self.assertEqual(self.rows('intent_gate_admissions'),[])

    async def test_continuously_positive_gate_admits_multiple_fresh_actions(self):
        self.p_need=.9
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual((self.s.decisions,self.s.executed),(3,3))
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')],['bootstrap','intent_gate','intent_gate'])
        self.assertEqual(intent_gate_violations(self.rows('async_generations'),self.rows('intent_gate_checks'),
            self.rows('intent_gate_admissions'),.5),[])
        self.assertEqual([len(p['messages']) for p in self.payloads],[2,4,6])
        self.assertTrue(all(p['chat_template_kwargs']['enable_thinking'] for p in self.payloads))
        self.assertTrue(all(not r[0]['chat_template_kwargs']['enable_thinking'] for r in self.requests))

    async def test_new_action_after_silence_requires_a_fresh_positive_check(self):
        self.p_need=lambda:.1 if len(self.requests)<4 else .9
        await asyncio.wait_for(self.policy.run(),2)
        checks=self.rows('intent_gate_checks')
        self.assertFalse(checks[0]['allowed'])
        first=self.rows('intent_gate_admissions')[0]
        self.assertGreaterEqual(first['check_id'],4)
        self.assertEqual(self.s.executed,3)

    async def test_equal_threshold_remains_silent(self):
        self.p_need=.5
        await self.stop_after_checks(5)
        self.assertEqual(self.s.decisions,1)

    async def test_expired_actor_output_does_not_receive_ungated_retry(self):
        self.s.args.max_evidence_age_sec=.005
        self.generation_delay=.02
        await self.stop_after_checks(5)
        self.assertEqual((self.s.decisions,self.s.executed),(1,0))
        self.assertEqual(self.client.memory_store.get_recent_memory_rounds(),[])

    async def test_no_check_count_limit_or_synthetic_wakeup(self):
        self.policy.check_serial=4000
        await self.stop_after_checks(4)
        self.assertGreater(self.rows('intent_gate_checks')[-1]['check_id'],4000)
        self.assertEqual(self.s.decisions,1)
        self.assertIsNone(self.s.reason)

    async def test_only_bootstrap_and_single_use_gate_permits_are_accepted(self):
        await self.policy.generate('bootstrap')
        with self.assertRaises(RuntimeError):
            await self.policy.generate('bootstrap')
        with self.assertRaises(RuntimeError):
            await self.policy.generate('intent_gate',await self.s.capture('actor'))
        for reason in ['action_end','max_idle','invalid_output']:
            with self.assertRaises(ValueError):
                await self.policy.generate(reason)

    async def test_judge_scores_labels_with_exact_missing_label_fallback(self):
        p=self.policy
        e=self.s.engine
        e.prefix_cache=True
        e.SamplingParams=lambda **kw:NS(**kw)
        e._run=Mock(return_value=NS(outputs=[NS(token_ids=[10],logprobs=[{10:NS(logprob=-.3)}])]))
        p.call=lambda stage,fn:fn()
        p.decoder.score=Mock(return_value=dict(nll=[1.3]))
        with patch('runtime.harnesses.livestar_intent_gated_async.prepare_request',return_value='prompt'):
            result=LiveStarIntentGatedAsyncPolicy.score_intent(p,{'messages':[]},['screen'],{'frame_index':7})
        self.assertAlmostEqual(result['p_need_action'],1/(1+math.e))
        self.assertEqual(result['fallback_token_ids'],[11])
        self.assertEqual(p.decoder.score.call_args.args[2],[11])
        self.assertEqual(p.decoder.score.call_args.kwargs['base'],'prompt')

    async def test_exhausted_action_budget_after_reset_terminates(self):
        self.s.decisions=self.s.args.action_budget
        await asyncio.wait_for(self.policy.run(),2)
        self.assertEqual(self.s.reason,'action_budget')
        self.assertEqual(self.payloads,[])


class ScoreAuditTests(unittest.TestCase):
    def test_binary_probability_is_stable_and_conditional(self):
        self.assertEqual(binary_probability(-1000,-1000),.5)
        self.assertAlmostEqual(binary_probability(-1001,-1000),1/(1+math.exp(-1)))
        with self.assertRaises(ValueError):binary_probability(float('nan'),0)

    def test_completion_bypass_reused_permit_and_wrong_probability_are_rejected(self):
        check=dict(episode_id=0,check_id=1,frame_index=3,start=1,ready=2,threshold=.5,
            allowed=True,reason='need_action',label_logprobs=[math.log(.1),math.log(.9)],p_need_action=.9)
        gen=dict(episode_id=0,proposal=2,frame_index=3,start=3,trigger='intent_gate')
        permit=dict(episode_id=0,proposal=2,frame_index=3,check_id=1,time=2.5)
        self.assertEqual(intent_gate_violations([gen],[check],[permit],.5),[])
        self.assertIn('generation_bypassed_intent_gate',intent_gate_violations([{**gen,'trigger':'action_end'}],[check],[],.5))
        self.assertIn('generation_without_positive_intent_gate',intent_gate_violations([gen],[check],[],.5))
        self.assertIn('intent_gate_probability_mismatch',intent_gate_violations([gen],[{**check,'p_need_action':.1}],[permit],.5))
        self.assertIn('intent_gate_permission_reused',intent_gate_violations([gen],[check],[permit,{**permit,'proposal':3}],.5))


if __name__=='__main__':unittest.main()
