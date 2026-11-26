"""Native response parsing and real backend sampling stay aligned across arms."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Reuse the actual frozen HTTP sampling schema; no model service is started.
SNAPSHOT = ROOT.parent / 'gameworld-harness-rt-official/results/harness_rt_parallel_preparation/livestar_snapshot'
sys.path.insert(0, str(SNAPSHOT / 'inference'))
sys.path.insert(0, str(SNAPSHOT))

from agents.mm_agents.qwen_common.local import QwenLocalAgent, QwenLocalConfig
from backends.vllm_http import SamplingParams, sampling_to_dict
from runtime.harnesses.stream_action import action_context, action_prompt, make_action_session, parse_action
from runtime.realtime_actor import generate_native_action, prepare_native_action


class NativeContractTests(unittest.TestCase):
    def test_native_and_streaming_parse_the_same_response_corpus(self):
        native = QwenLocalAgent(QwenLocalConfig(enable_memory=False))
        cases = [
            ('<think>{"name":"wait"} is premature.</think>'
             '<tool_call>{"name":"move_left","arguments":{}}</tool_call>',
             {'tool_name': 'move_left', 'arguments': {}}),
            ('<think>Move left.</think><tool call>{"name":"move_left","arguments":{}}</tool call>',
             {'tool_name': 'move_left', 'arguments': {}}),
            (json.dumps({'name': 'move_left', 'arguments': '{"duration":0.1}'}),
             {'tool_name': 'move_left', 'arguments': {'duration': .1}}),
            ('{"name":"wait","arguments":{}} {}', {'tool_name': 'wait', 'arguments': {}}),
            ('{"name":"wait"}', {'tool_name': 'wait', 'arguments': {}}),
            ('{"name":"wait","arguments":[]}', {'tool_name': 'wait', 'arguments': {}}),
            ('<think>Move left.</think>', None),
            ('{"name":null,"arguments":{}}', None),
            ('{"name":"wait","arguments":', None),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                response = {'choices': [{'message': {'content': text}}]}
                self.assertEqual(native.extract_tool_call(response), expected)
                self.assertEqual(parse_action(text), expected)

    def engine(self, finish='stop', body=None):
        text = '<think>Move left.</think><tool_call>{"name":"move_left","arguments":{}}</tool_call>'
        tokenizer = SimpleNamespace(decode=Mock(return_value=text))
        result = SimpleNamespace(token_ids=body or [101, 102, 103, 9], finish_reason=finish)
        return SimpleNamespace(max_model_len=200, prefix_cache=True,
            answer_policy=SimpleNamespace(eos_token_ids=(9,), suppressed_token_ids=(101, 102)),
            tokenizer=tokenizer, SamplingParams=SamplingParams,
            _run=Mock(return_value=SimpleNamespace(outputs=[result])))

    def test_caption_token_bans_do_not_block_native_tags_or_change_the_engine(self):
        engine = self.engine()
        prompt = SimpleNamespace(expected_ids=(1, 2))
        result = generate_native_action(engine, prompt, 160)
        _, params, kind = engine._run.call_args.args
        payload = sampling_to_dict(params)
        self.assertEqual(kind, 'answer')
        self.assertEqual(payload['max_tokens'], 160)
        self.assertEqual(payload['bad_words'], [])
        self.assertEqual(payload['seed'], 0)
        self.assertEqual(payload['temperature'], 0)
        self.assertEqual(payload['repetition_penalty'], 1)
        self.assertEqual(payload['presence_penalty'], 0)
        self.assertTrue(payload['skip_special_tokens'])
        self.assertEqual(engine.answer_policy.suppressed_token_ids, (101, 102))
        engine.tokenizer.decode.assert_called_once_with(
            [101, 102, 103], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.assertEqual(parse_action(result['text'])['tool_name'], 'move_left')
        self.assertEqual(result['token_ids'], [101, 102, 103, 9])

    def test_length_limited_output_is_not_retried_or_given_extra_tokens(self):
        engine = self.engine(finish='length', body=[101, 102])
        engine.tokenizer.decode.return_value = '<think>Still considering'
        result = generate_native_action(engine, SimpleNamespace(expected_ids=()), 2)
        self.assertEqual(result['finish_reason'], 'length')
        self.assertIsNone(parse_action(result['text']))
        engine._run.assert_called_once()
        self.assertEqual(engine._run.call_args.args[1].max_tokens, 2)

    def test_context_budget_rejects_before_model_call(self):
        engine = self.engine()
        for budget in (0, 201):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                generate_native_action(engine, SimpleNamespace(expected_ids=()), budget)
        engine._run.assert_not_called()


class NativePromptTests(unittest.TestCase):
    """CPU integration: official processor, native payload and real wire builder."""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        from backends.qwen3vl_prompt import TokenizerShim
        from PIL import Image
        cls.processor = AutoProcessor.from_pretrained(
            ROOT.parent / 'models/qwen3-vl-8b-instruct', local_files_only=True)
        cls.tokenizer = TokenizerShim(cls.processor)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.image_path = Path(cls.tmp.name) / 'screen.png'
        Image.new('RGB', (320, 192), 'white').save(cls.image_path)

    def engine(self):
        from backends.qwen3vl_vllm import QwenVLLMEngine
        # Initialize CPU protocol state only; no HTTP connection or model.
        engine = object.__new__(QwenVLLMEngine)
        engine.processor = self.processor
        engine.tokenizer = self.tokenizer
        engine.answer_policy = self.tokenizer.answer_policy
        engine.model_kind = 'instruct'
        engine.max_model_len = 16384
        engine.max_pixels = 262144
        engine.prefix_cache = True
        engine.SamplingParams = SamplingParams
        engine.served_model = 'gameworld-qwen3vl-8b'
        engine.server_info = {}
        engine.calls = []
        engine.transport = SimpleNamespace(generate=Mock())
        return engine

    def native_request(self, config):
        native = QwenLocalAgent(QwenLocalConfig(enable_memory=False,
            system_prompt=config.system_prompts[0], temperature=0, max_tokens=160))
        return native.build_request_payload(system_prompt=native.config.system_prompt,
            user_prompt='Game screen:\n', memory_entries=[], tools=[], screenshot_path=self.image_path)

    def test_single_frame_prompt_matches_native_tokens_and_transport(self):
        from catalog import build_runtime_config
        from PIL import Image
        cfg = build_runtime_config('05_breakout+05_01+qwen3-vl-8b-instruct')
        native = self.native_request(cfg)
        engine = self.engine()
        frame = engine.load_frame(self.image_path)
        prompt = prepare_native_action(engine, action_prompt(cfg), [], 'Game screen:\n<image>', [frame])
        native_text = self.processor.apply_chat_template(native['messages'],
            tokenize=False, add_generation_prompt=True)
        self.assertEqual(prompt.token_ids, tuple(self.tokenizer(native_text).input_ids))
        # Independently expand images through the actual HF processor, rather
        # than comparing against another call to our expansion helper.
        with Image.open(self.image_path) as image:
            processed = self.processor(text=[native_text], images=[image.convert('RGB')],
                size={'shortest_edge': 65536, 'longest_edge': 262144}, return_tensors='pt')
        self.assertEqual(prompt.expected_ids, tuple(processed.input_ids[0].tolist()))
        response_text = '<think>Move left.</think><tool_call>{"name":"move_left","arguments":{}}</tool_call>'
        response_ids = self.tokenizer(response_text).input_ids + [engine.answer_policy.eos_token_ids[0]]
        engine.transport.generate.return_value = SimpleNamespace(
            prompt_token_ids=prompt.expected_ids, num_cached_tokens=0,
            outputs=[SimpleNamespace(token_ids=response_ids, finish_reason='stop')])
        result = generate_native_action(engine, prompt, native['max_tokens'])
        body = engine.transport.generate.call_args.args[0]
        self.assertEqual(body['token_ids'], list(prompt.token_ids))
        self.assertEqual(body['images'], [{'uuid': frame.key, 'path': str(self.image_path)}])
        self.assertEqual(body['sampling']['temperature'], native['temperature'])
        self.assertEqual(body['sampling']['max_tokens'], native['max_tokens'])
        self.assertEqual(body['sampling']['bad_words'], [])
        self.assertEqual(result['text'], response_text)
        self.assertEqual(parse_action(result['text']), {'tool_name': 'move_left', 'arguments': {}})
        engine.transport.generate.assert_called_once()

    def test_all_official_tasks_share_the_exact_native_system_message(self):
        import yaml
        from catalog import build_runtime_config
        suite = yaml.safe_load((ROOT / 'benchmark/suites/harness_rt_stream_action_tuned_dev20_allvariants_60s.yaml').read_text())
        self.assertEqual(len(suite['cases']), 100)
        for case in suite['cases']:
            cfg = build_runtime_config(f'{case["game"]}+{case["task"]}+{suite["model"]}')
            system = self.native_request(cfg)['messages'][0]
            for mode in ('history', 'feedback', 'predictive', 'stateful', 'grounded'):
                with self.subTest(task=case['task'], mode=mode):
                    self.assertEqual({'role': 'system', 'content': action_prompt(cfg, mode)}, system)
                    self.assertNotIn('# Output Format', action_context(cfg, mode))

    def test_history_and_task_rules_do_not_leak_into_other_requests(self):
        engine = self.engine()
        frame = engine.load_frame(self.image_path)
        baseline = engine.prepare([], 'Describe.', [])
        history = [('Earlier screen: <image>', '<think>Jump.</think><tool_call>{"name":"jump"}</tool_call>')]
        with patch.object(self.processor, 'apply_chat_template', wraps=self.processor.apply_chat_template) as render:
            prompt = prepare_native_action(engine, 'TASK_A_RULES', history, 'Current: <image>', [frame, frame])
            messages = render.call_args.args[0]
            self.assertEqual([m['role'] for m in messages], ['system', 'user', 'assistant', 'user'])
            self.assertEqual(messages[0], {'role': 'system', 'content': 'TASK_A_RULES'})
            self.assertEqual(messages[2]['content'], history[0][1])
            self.assertEqual(prompt.frames, (frame, frame))
            prepare_native_action(engine, 'TASK_B_RULES', [], 'Current: <image>', [frame])
            messages = render.call_args.args[0]
            self.assertEqual(messages[0], {'role': 'system', 'content': 'TASK_B_RULES'})
            self.assertNotIn('TASK_A_RULES', json.dumps(messages))
        self.assertEqual(engine.prepare([], 'Describe.', []), baseline)
        self.assertEqual(engine.calls, [])

    def test_actual_stream_sessions_keep_rules_out_of_user_turns_in_every_mode(self):
        from catalog import build_runtime_config
        from evaluate.sentinel.agent import parser
        from streaming_config import streaming_config_from_args
        from streaming_arrival import ReleasedFrame
        cfg = build_runtime_config('08_core-ball+08_01+qwen3-vl-8b-instruct')
        native_system = self.native_request(cfg)['messages'][0]
        engine = self.engine()
        frame = engine.load_frame(self.image_path)
        for mode in ('history', 'feedback', 'predictive', 'stateful', 'grounded'):
            args = parser().parse_args(['--url', 'http://unused', '--prompt', 'unused', '--l-max', '4096'])
            args.stream_context = mode
            args.stream_history_frames = 3
            logs = Mock()
            clock = SimpleNamespace(now=lambda: 0, append=logs)
            answer = '<think>Shoot.</think><tool_call>{"name":"shoot","arguments":{}}</tool_call>'
            generate = Mock(return_value=dict(text=answer,
                token_ids=self.tokenizer(answer).input_ids, finish_reason='stop'))
            with self.subTest(mode=mode), \
                    patch.object(engine, 'prepare', side_effect=AssertionError('Caption prompt path used')), \
                    patch.object(self.processor, 'apply_chat_template', wraps=self.processor.apply_chat_template) as render:
                session = make_action_session(engine, args, streaming_config_from_args(args), clock,
                    action_prompt(cfg), generate, context_prompt=action_context(cfg, mode))
                session.feedback = '[{"status":"executed"}]'
                for i in range(2):
                    session.current_trace = {}
                    arrival = SimpleNamespace(video_id='screen', frame_id=str(i), sample_time=i*.5,
                        evidence_source_time=i*.5)
                    session.step_arrival(ReleasedFrame(arrival, 0), frame, 0)
                    messages = render.call_args.args[0]
                    self.assertEqual(messages[0], native_system)
                    self.assertEqual(sum(m['role'] == 'system' for m in messages), 1)
                    user_text = json.dumps([m for m in messages if m['role'] == 'user'])
                    self.assertNotIn('# Output Format', user_text)
                    self.assertNotIn('# Task Instruction', user_text)
                    self.assertIn('Screenshot captured at', user_text)
                    self.assertIn('executed', user_text)
                    self.assertEqual(logs.call_args.kwargs['system_prompt'], native_system['content'])
                self.assertEqual(generate.call_count, 2)

    def test_bad_image_count_and_context_overflow_fail_before_transport(self):
        engine = self.engine()
        with self.assertRaisesRegex(ValueError, 'image markers'):
            prepare_native_action(engine, 'Rules.', [], '<image>', [])
        engine.max_model_len = 1
        with self.assertRaisesRegex(ValueError, 'context limit'):
            prepare_native_action(engine, 'Rules.', [], 'Screen.', [])
        engine.transport.generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
