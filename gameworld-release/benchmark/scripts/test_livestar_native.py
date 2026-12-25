"""Decision liveness, current native context, finite budget and draft acceptance contracts."""
import asyncio
import copy
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CHECKPOINT = Path(os.environ.get('LIVEDRAFT_TEST_QWEN3VL_MODEL', '/nonexistent-livedraft-model'))
from streaming_config import GateConfig
from runtime.harnesses.livestar_native import NativeDraftDecoder, LiveStarNativePolicy, first_changed_prefix, read_verification, thought_prefix_tokens


class Tokenizer:
    word_start_ids = set(range(100))
    special_ids = {99}
    def decode(self, ids, **kwargs):
        return ''.join({10:'<think>',20:'Move',30:'</think>',40:'<tool_call>',50:'shoot',60:'</tool_call>',70:'wait',99:''}[i] for i in ids)


@dataclass(frozen=True)
class Prompt:
    token_ids:tuple=(1,2)
    expected_ids:tuple=(1,2,2,2)
    frames:tuple=()
    answer_span:object=None
    raw_label_span:object=None


def decoder(mode='revise'):
    engine = NS(tokenizer=Tokenizer(), answer_policy=NS(eos_token_ids=[99]))
    config = GateConfig(alpha=1.03, k=1, theta=2, exclude_special=True, num_runs=1, recall_in_context=False)
    result = NativeDraftDecoder(engine, config, mode, 2048)
    ids = (10,20,30,40,50,60,99)
    result.target = dict(ids=ids, nll=(.1,)*len(ids), text=engine.tokenizer.decode(ids))
    result.gate.arm(0, result._gate_score(ids[:-1], (.1,)*(len(ids)-1)))
    return result


class DraftTests(unittest.TestCase):
    def setUp(self):
        patcher=patch('runtime.harnesses.livestar_native.prepare_request', return_value=Prompt())
        self.prepare=patcher.start();self.addCleanup(patcher.stop)

    def test_native_untagged_prose_stops_before_tool_or_bare_json(self):
        tokenizer=NS(decode=lambda ids,**kw:''.join({1:'Look.',2:'\n',3:'<tool_call>',4:'{',5:'"name"'}[i] for i in ids))
        self.assertEqual(thought_prefix_tokens(tokenizer,[1,2,3,4,5]),2)
        self.assertEqual(thought_prefix_tokens(tokenizer,[1,2,4,5]),2)
        self.assertEqual(thought_prefix_tokens(tokenizer,[4,5]),0)

    def test_silent_gate_generates_from_each_current_context_and_rearms_reference(self):
        for mode in ('revise', 'think'):
            with self.subTest(mode=mode):
                d = decoder(mode)
                original = d.target
                d.score = Mock(return_value=dict(nll=[.2]*7, accepted=1))
                fresh_ids = [10,20,30,40,70,60,99]
                with patch('runtime.harnesses.livestar_native.generate_native_action', side_effect=[
                        dict(token_ids=fresh_ids, token_nll=[.3]*7, finish_reason='stop'),
                        dict(token_ids=list(original['ids']), token_nll=[.4]*7, finish_reason='stop')]) as generate:
                    a = d.decide({'messages':['history after action 1']}, ['new-frame'])
                    b = d.decide({'messages':['history after action 2']}, ['next-frame'])
                self.assertIn('wait', a['text'])
                self.assertIn('shoot', b['text'])
                for result in (a, b):
                    self.assertFalse(result['trace']['gate_fire'])
                    self.assertEqual(result['trace']['route'], 'fresh_after_verify')
                    self.assertEqual(result['trace']['retained_tokens'], 0)
                    self.assertEqual(result['trace']['generated_tokens'], 7)
                self.assertEqual(generate.call_count, 2)
                self.assertTrue(all(call.args[1].token_ids == (1,2) and call.args[2] == 2048
                    for call in generate.call_args_list))
                self.assertEqual([call.args[1] for call in d.score.call_args_list], [['new-frame'], ['next-frame']])
                self.assertEqual(d.score.call_args_list[1].args[2], tuple(fresh_ids))
                self.assertEqual(b['trace']['reference_turn'], 1)
                self.assertEqual(d.target['nll'], (.4,)*7)
                self.assertIsNot(d.target, original)

    def test_full_response_reuse_mode_is_retired(self):
        with self.assertRaisesRegex(ValueError, 'reuse is retired'):
            decoder('reuse')

    def test_action_boundary_precedes_misplaced_thought_end_and_alternate_tags(self):
        for marker in ('<tool_call>', '<TOOL CALL>', '{'):
            tokenizer = NS(decode=lambda ids, **kw: ''.join(
                {1:'<think>Move.', 2:marker, 3:'old action', 4:'</think>'}[i] for i in ids))
            with self.subTest(marker=marker):
                self.assertEqual(thought_prefix_tokens(tokenizer, [1,2,3,4]), 1)
        tokenizer = NS(decode=lambda ids, **kw: ''.join(
            {1:'<think>Move.</think><tool_call>', 2:'old action'}[i] for i in ids))
        self.assertEqual(thought_prefix_tokens(tokenizer, [1,2]), 0)

    def test_revision_starts_at_first_crossing_and_counts_prefix_in_budget(self):
        d = decoder()
        d.score = lambda *args:dict(nll=[.1,3.1,.1,.1,8.1,.1,.1], accepted=1)
        payload = {'messages':['new native context']}
        with patch('runtime.harnesses.livestar_native.generate_native_action', return_value=dict(
                 token_ids=[20,30,40,50,60,99], token_nll=[.2]*6, finish_reason='stop')) as generate:
            result = d.decide(payload, ['latest'])
        self.assertEqual(result['trace']['retained_tokens'], 1)
        self.prepare.assert_called_once_with(d.engine, payload, ['latest'])
        self.assertEqual(generate.call_args.args[1].token_ids,(1,2,10))
        self.assertEqual(generate.call_args.args[2], 2047)
        self.assertEqual(d.target['nll'], (.1,.2,.2,.2,.2,.2,.2))

    def test_action_change_regenerates_entire_tool_call_not_just_changed_suffix(self):
        d = decoder()
        d.score = lambda *args:dict(nll=[.1,.1,.1,.1,3.1,.1,.1], accepted=4)
        with patch('runtime.harnesses.livestar_native.generate_native_action', return_value=dict(
                 token_ids=[40,50,60,99], token_nll=[.2]*4, finish_reason='stop')) as generate:
            result = d.decide({}, ['latest'])
        self.assertTrue(result['trace']['gate_fire'])
        self.assertEqual(result['trace']['retained_tokens'], 3)
        self.assertEqual(generate.call_args.args[1].token_ids, (1,2,10,20,30))
        self.assertEqual(generate.call_args.args[2], 2045)

    def test_verified_route_regenerates_action_even_with_full_greedy_agreement(self):
        for accepted in (6,7):
            with self.subTest(accepted=accepted):
                d = decoder('verified')
                d.score = lambda *args:dict(nll=[.1]*7, accepted=accepted)
                with patch('runtime.harnesses.livestar_native.generate_native_action', return_value=dict(
                         token_ids=[40,70,60,99], token_nll=[.2]*4, finish_reason='stop')) as generate:
                    result = d.decide({}, ['latest'])
                self.assertEqual(result['trace']['retained_tokens'], 3)
                self.assertIn('wait', result['text'])
                self.assertNotIn('shoot', result['text'])
                generate.assert_called_once()

    def test_full_control_does_not_collect_unused_generation_scores(self):
        d=decoder('full')
        with patch('runtime.harnesses.livestar_native.generate_native_action', return_value=dict(
                token_ids=[40,50,60,99],token_nll=None,finish_reason='stop')) as generate:
            result=d.decide({},['latest'])
        self.assertIsNone(generate.call_args.kwargs['logprobs'])
        self.assertEqual(result['trace']['generated_tokens'],4)
        self.assertIsNone(d.target)

    def test_cached_or_incomplete_logprob_rows_require_fallback(self):
        prompt = NS(answer_span=(2,4), expected_ids=(1,2,10,20))
        p = lambda value:NS(logprob=value)
        output = NS(num_cached_tokens=0, prompt_logprobs=[None,{}, {10:p(-.1)}, {20:p(-1),30:p(-.2)}])
        self.assertEqual(read_verification(output,prompt), dict(nll=[.1,1],accepted=1))
        output.num_cached_tokens=3
        self.assertIsNone(read_verification(output,prompt))


class ScoreRangeTests(unittest.TestCase):
    def make_decoder(self, *, capable=True, verified=False, outputs=None):
        from backends.vllm_http import SamplingParams
        d = NativeDraftDecoder.__new__(NativeDraftDecoder)
        d.verify_argmax = verified
        d.call = lambda stage, fn: fn()
        d.engine = NS(max_model_len=100, prefix_cache=True, SamplingParams=SamplingParams,
            transport=NS(info=dict(capabilities=dict(local_prompt_logprobs_v1=capable))), calls=[])
        self.requests = []
        def run(prompt, params, kind):
            self.requests.append((prompt, copy.deepcopy(params), kind))
            d.engine.calls.append(dict(kind=kind))
            return outputs.pop(0) if outputs is not None else self.output()
        d.engine._run = run
        return d

    @staticmethod
    def output(cached=0, missing=False):
        rows = [None]*4 + [{10:NS(logprob=-.1)}, {20:NS(logprob=-.7)}]
        if missing:
            rows[-1] = None
        return NS(num_cached_tokens=cached, prompt_logprobs=rows)

    def score(self, d):
        return d.score({}, [], (10,20), base=Prompt(), stage='self_check')

    def test_expanded_complete_span_matches_legacy_scores_and_records_mode(self):
        local = self.make_decoder()
        actual = self.score(local)
        prompt, params, _ = self.requests[0]
        self.assertEqual(prompt.token_ids, (1,2,10,20))
        self.assertEqual(prompt.expected_ids, (1,2,2,2,10,20))
        self.assertEqual((params.prompt_logprobs_start, params.prompt_logprobs_end), (4,6))
        self.assertFalse(params.skip_reading_prefix_cache)
        self.assertEqual(local.engine.calls[0]['score_mode'], 'reference_span')
        self.assertEqual(local.engine.calls[0]['prompt_logprobs_start'], 4)
        legacy = self.make_decoder(capable=False)
        self.assertEqual(actual, self.score(legacy))
        self.assertEqual(actual, dict(nll=[.1,.7], accepted=None))
        self.assertEqual(legacy.engine.calls[0]['score_mode'], 'full_prompt')
        self.assertIsNone(self.requests[0][1].prompt_logprobs_start)

    def test_missing_or_cache_hidden_targets_retry_full_fresh(self):
        for first in [self.output(missing=True), self.output(cached=4)]:
            with self.subTest(first=first):
                d = self.make_decoder(outputs=[first, self.output()])
                self.assertEqual(self.score(d)['nll'], [.1,.7])
                self.assertEqual(len(self.requests), 2)
                retry = self.requests[1][1]
                self.assertTrue(retry.skip_reading_prefix_cache)
                self.assertIsNone(retry.prompt_logprobs_start)
                self.assertIsNone(retry.prompt_logprobs_end)
                self.assertEqual([x['score_mode'] for x in d.engine.calls], ['reference_span','full_prompt'])

    def test_failed_retry_is_not_a_partial_reference(self):
        d = self.make_decoder(outputs=[self.output(missing=True), self.output(missing=True)])
        with self.assertRaisesRegex(RuntimeError, 'lacks complete token scores'):
            self.score(d)
        self.assertEqual(len(self.requests), 2)

    def test_verified_argmax_still_requests_top1_full_scores(self):
        d = self.make_decoder(verified=True)
        self.assertEqual(self.score(d)['accepted'], 2)
        params = self.requests[0][1]
        self.assertEqual(params.prompt_logprobs, 1)
        self.assertIsNone(params.prompt_logprobs_start)
        self.assertEqual(d.engine.calls[0]['score_mode'], 'full_prompt')

    def test_cache_disabled_still_limits_scoring_span(self):
        d = self.make_decoder()
        d.engine.prefix_cache = False
        self.score(d)
        params = self.requests[0][1]
        self.assertTrue(params.skip_reading_prefix_cache)
        self.assertEqual((params.prompt_logprobs_start, params.prompt_logprobs_end), (4,6))


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_qwen35_preserves_native_xml_parser_and_chat_history(self):
        from PIL import Image
        from agents.mm_agents.qwen_common.local import QwenLocalConfig
        from agents.mm_agents.qwen_common.chat import QwenFunctionChatAgent
        from runtime.realtime_actor import RealtimeQwen35Agent
        config = QwenLocalConfig(system_prompt='Native system prompt', enable_memory=True,
            memory_rounds=2, enable_thinking=False)
        native, candidate = QwenFunctionChatAgent(config), RealtimeQwen35Agent(config)
        text = 'Action: Move right.\n<tool_call>\n<function=move_right>\n</function>\n</tool_call>'
        native.send_request = lambda payload: dict(choices=[dict(message=dict(content=text))])
        s = NS(engine=NS(tokenizer=Tokenizer(), answer_policy=NS(eos_token_ids=[99])),
            observer_config=NS(gate=decoder().gate.config),
            args=NS(harness='livestar-top1-revise', actor_max_tokens=2048),
            log=NS(now=lambda:0, append=lambda *a, **kw:None))
        policy = LiveStarNativePolicy(s, candidate, 0)
        policy.decoder.decide = lambda payload, paths: dict(text=text, finish_reason='stop', trace={})
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(2):
                path = Path(tmp)/f'{i:06d}.png'
                Image.new('RGB', (32,32), (i,0,0)).save(path)
                self.assertEqual(native.get_action(path), {'tool_name':'move_right', 'arguments':{}})
                self.assertEqual(candidate.get_action(path), {'tool_name':'move_right', 'arguments':{}})
                a, b = native.pop_logged_interaction(), candidate.pop_logged_interaction()
                self.assertEqual(a['structured_request'], b['structured_request'])
        self.assertIsNone(candidate.extract_tool_call({'choices':[{'message':{'content':'move_right'}}]}))

    async def test_path_transport_preserves_native_messages_images_and_two_turn_memory(self):
        from PIL import Image
        from agents.mm_agents.qwen_common.local import QwenLocalConfig
        from runtime.realtime_actor import RealtimeQwenAgent
        config=QwenLocalConfig(system_prompt='Native system prompt',enable_memory=True,memory_rounds=2)
        native,candidate=RealtimeQwenAgent(config),RealtimeQwenAgent(config)
        text='<think>Observe.</think><tool_call>{"name":"wait","arguments":{}}</tool_call>'
        native.send_request=lambda payload:dict(choices=[dict(message=dict(content=text))])
        s=NS(engine=NS(tokenizer=Tokenizer(),answer_policy=NS(eos_token_ids=[99])),
            observer_config=NS(gate=decoder().gate.config),args=NS(harness='livestar-native',actor_max_tokens=160),
            log=NS(now=lambda:0,append=lambda *a,**kw:None))
        policy=LiveStarNativePolicy(s,candidate,0)
        candidate._encode_image_to_base64=Mock(side_effect=AssertionError('unused image encoding'))
        supplied=[]
        def decide(payload,paths):
            supplied.append(list(paths));return dict(text=text,finish_reason='stop',trace={})
        policy.decoder.decide=decide
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(2):
                path=Path(tmp)/f'{i:06d}.png';Image.new('RGB',(32,32),(i,0,0)).save(path)
                self.assertEqual(native.get_action(path),candidate.get_action(path))
                a,b=native.pop_logged_interaction(),candidate.pop_logged_interaction()
                self.assertEqual(a['structured_request'],b['structured_request'])
                expected=[str(e.image_file()) for e in a['memory_entries'] if e.type=='image']+[str(path)]
                self.assertEqual(supplied[-1],expected)
        candidate._encode_image_to_base64.assert_not_called()

    async def test_wait_completion_continues_and_invalid_action_drops_draft(self):
        policy = object.__new__(LiveStarNativePolicy)
        policy.client = object(); policy.episode = 0
        policy.decoder = NS(target='draft')
        calls=[]
        async def act(*args):
            calls.append(len(calls))
            return None if len(calls)==1 else {'action':'wait'}
        policy.s = NS(valid=lambda episode:len(calls)<3, act=act)
        await policy.run()
        self.assertEqual(len(calls),3)
        self.assertIsNone(policy.decoder.target)


class NoReuseAuditTests(unittest.TestCase):
    def test_fresh_and_thought_only_revision_pass_but_old_actions_fail(self):
        from benchmark.scripts.analyze_harness_rt import native_draft_reuse_violations
        policy = dict(full_response_reuse=False)
        fresh = dict(route='fresh_after_verify', generated_tokens=7, retained_tokens=0)
        revised = dict(route='revise', generated_tokens=4, retained_tokens=3, thought_prefix_tokens=3)
        self.assertEqual(native_draft_reuse_violations(policy, [fresh, revised]), [])
        for route in ('top1_reuse', 'verified_reuse'):
            replay = dict(route=route, generated_tokens=0, retained_tokens=7)
            with self.subTest(route=route):
                self.assertIn('native_response_reused_despite_disabled_policy',
                    native_draft_reuse_violations(policy, [replay]))
                self.assertEqual(native_draft_reuse_violations({}, [replay]), [])
        self.assertEqual(native_draft_reuse_violations(policy, [dict(revised, retained_tokens=6)]),
                         ['native_action_tokens_retained'])

    def test_cli_disallows_retired_mode_but_historical_analyzer_recognizes_it(self):
        from run_harness_rt import parser
        from runtime.harnesses.livestar_native import HARNESS_MODES
        choices = next(action.choices for action in parser()._actions if action.dest == 'harness')
        self.assertNotIn('livestar-top1-reuse', choices)
        self.assertIn('livestar-top1-reuse', HARNESS_MODES)
        self.assertIn('livestar-top1-revise', choices)


@unittest.skipUnless((CHECKPOINT / 'config.json').is_file(), 'local Qwen3-VL checkpoint unavailable')
class NativeTokenizerBoundaryTests(unittest.TestCase):
    def test_retained_real_tokens_cannot_parse_as_an_old_action(self):
        from transformers import AutoProcessor
        from backends.qwen3vl_prompt import TokenizerShim
        from agents.mm_agents.qwen_common.general import QwenGeneralAgent
        processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
        tokenizer = TokenizerShim(processor)
        action = '{"name":"wait","arguments":{}}'
        for text in (
                '<think>Wait.</think><tool_call>'+action+'</tool_call>',
                'Wait.\n<TOOL CALL>'+action+'</TOOL CALL>',
                '<think>Wait.<tool_call>'+action+'</tool_call></think>',
                '<think>'+action+'</think>',
                'Move left. '+action,
                action):
            with self.subTest(text=text):
                ids = tokenizer(text).input_ids
                keep = thought_prefix_tokens(tokenizer, ids)
                prefix = tokenizer.decode(ids[:keep], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                self.assertIsNone(QwenGeneralAgent._parse_tool_call_text(prefix))
                self.assertNotIn('{', prefix)
                self.assertNotIn('<tool', prefix.lower())
                self.assertLess(keep, len(ids))


if __name__ == '__main__':
    unittest.main()
