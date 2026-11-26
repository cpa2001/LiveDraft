"""Grounded decisions stay causal and never recycle their own visual claims."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(os.environ.get('LIVESTAR_ROOT', ROOT.parent /
    'gameworld-harness-rt-official/results/harness_rt_parallel_preparation/livestar_snapshot'))))

from runtime.harnesses.stream_action import make_action_session, parse_action


class GroundedTests(unittest.TestCase):
    def test_native_think_and_tool_call_preserve_registered_action(self):
        good = ('<think>Move left toward the landing target.</think>'
                '<tool_call>{"name":"move_left","arguments":{}}</tool_call>')
        self.assertEqual(parse_action(good),
            dict(tool_name='move_left', arguments={}))
        self.assertIsNone(parse_action('<think>Move left.</think>'))

    @patch('runtime.harnesses.stream_action.prepare_native_action',
        side_effect=lambda engine, system, history, question, frames: engine.prepare(history, question, frames))
    def test_next_request_has_images_and_receipts_but_no_previous_basis(self, prepare_action):
        from evaluate.sentinel.agent import parser
        from streaming_config import streaming_config_from_args
        from streaming_arrival import ReleasedFrame
        args = parser().parse_args(['--url', 'http://unused', '--prompt', 'test', '--l-max', '4096'])
        args.stream_context = 'grounded'
        args.stream_history_frames = 3
        class Tokenizer:
            word_start_ids = special_ids = set()
            def __call__(self, text):
                return SimpleNamespace(input_ids=list(range(len(text)//4+1)))
        requests = []
        def prepare(history, question, frames):
            self.assertEqual(history, [])
            self.assertEqual(question.count('<image>'), len(frames))
            self.assertNotIn('UNVERIFIED_PRIOR_CLAIM', question)
            self.assertIn('executed', question)
            requests.append(question)
            return SimpleNamespace(expected_ids=[1])
        engine = SimpleNamespace(tokenizer=Tokenizer(), prepare=prepare)
        answer = '<think>UNVERIFIED_PRIOR_CLAIM</think><tool_call>{"name":"wait","arguments":{}}</tool_call>'
        generate = lambda *unused: dict(text=answer, token_ids=[1], finish_reason='stop')
        session = make_action_session(engine, args, streaming_config_from_args(args),
            SimpleNamespace(now=lambda: 0), 'NATIVE SYSTEM', generate, context_prompt='CONTROL TASK\n')
        session.feedback = '[{"status":"executed","action":{"tool_name":"wait","arguments":{}}}]'
        for i in range(4):
            session.current_trace = {}
            arrival = SimpleNamespace(video_id='screen', frame_id=str(i), sample_time=i*.5,
                evidence_source_time=i*.5)
            session.step_arrival(ReleasedFrame(arrival, 0), SimpleNamespace(grid=(32, 32)), 0)
        self.assertEqual(len(requests), 4)
        self.assertEqual(session.current_trace['context_frames'], ['1', '2', '3'])


if __name__ == '__main__':
    unittest.main()
