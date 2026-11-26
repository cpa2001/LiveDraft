"""Resident vocabulary metadata must not be rescanned on an episode reset."""
import asyncio
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent/'gameworld-harness-rt-official/results/harness_rt_parallel_preparation/livestar_snapshot'))
from run_harness_rt import TokenizerMetadataCache, parser
from catalog import build_runtime_config
from runtime.realtime_supervisor import RealtimeSupervisor


class FakeTokenizer:
    def __init__(self, delay=0):
        self.scans = 0
        self.delay = delay
        self.answer_policy = object()

    @property
    def word_start_ids(self):
        self.scans += 1
        time.sleep(self.delay)
        return {1, 7, 13}

    @property
    def special_ids(self):
        return {100, 101}

    def __call__(self, text, **kwargs):
        return text, kwargs

    def decode(self, values, **kwargs):
        return values, kwargs


class TokenizerMetadataTests(unittest.IsolatedAsyncioTestCase):
    def test_one_metadata_scan_and_defensive_sets(self):
        raw = FakeTokenizer()
        cached = TokenizerMetadataCache(raw)
        for _ in range(20):
            self.assertEqual(cached.word_start_ids, {1, 7, 13})
            self.assertEqual(cached.special_ids, {100, 101})
            cached.word_start_ids.clear()
            cached.special_ids.add(999)
        self.assertEqual(raw.scans, 1)

    def test_tokenization_decoding_and_policy_are_delegated_unchanged(self):
        raw = FakeTokenizer()
        cached = TokenizerMetadataCache(raw)
        self.assertEqual(cached('a <image>', add_special_tokens=False), raw('a <image>', add_special_tokens=False))
        self.assertEqual(cached.decode([5, 8], skip_special_tokens=True), raw.decode([5, 8], skip_special_tokens=True))
        self.assertIs(cached.answer_policy, raw.answer_policy)

    async def test_real_stream_policy_creation_near_deadline_does_not_rescan(self):
        from evaluate.sentinel.agent import parser as stream_parser
        from streaming_config import streaming_config_from_args
        # Cache construction belongs to the resident client's initialization.
        raw = FakeTokenizer(delay=.25)
        cached = await asyncio.to_thread(TokenizerMetadataCache, raw)
        engine = SimpleNamespace(tokenizer=cached, caption_sampling={})
        obs = stream_parser().parse_args(['--url', 'http://unused', '--prompt', 'pixels only'])
        with tempfile.TemporaryDirectory() as directory:
            args = parser().parse_args(['--config', '13_flappy-bird+13_02+qwen3-vl-8b-instruct',
                '--harness', 'livestar-stream-action', '--seed', '1001', '--out-dir', directory,
                '--wall-budget-sec', '.1', '--stream-context', 'feedback', '--stream-history-frames', '3'])
            s = RealtimeSupervisor(build_runtime_config(args.config), args, engine, obs, streaming_config_from_args(obs))
            try:
                # Warm imports before the synthetic clock; use the actual policy constructor.
                s.start_policy()
                await asyncio.sleep(0)
                for task in s.policy_jobs: task.cancel()
                await asyncio.gather(*s.policy_jobs, return_exceptions=True)
                s.log.origin = time.perf_counter()
                deadline = asyncio.create_task(s.deadline())
                await asyncio.sleep(.095)
                s.start_policy()
                await deadline
                self.assertEqual(s.reason, 'deadline')
                self.assertLess(s.elapsed, .12)
                self.assertEqual(raw.scans, 1)
            finally:
                for task in s.policy_jobs: task.cancel()
                await asyncio.gather(*s.policy_jobs, return_exceptions=True)
                s.log.close()


if __name__ == '__main__':
    unittest.main()
