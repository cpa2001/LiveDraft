"""Post-action observations with native memory, real executor locks and no GPU."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from test_livestar_native_recent import NativeRecentTests as _Fixture
from test_livestar_full_wait_gate import ACTION, FULL_WAIT, INITIAL_IDS, WAIT_OUTPUT
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy
from runtime.livestar_game_audit import audit_ours_game
from runtime.native_recent_history import native_history_layout, native_history_update
from runtime.realtime_common import ModelQueue
from runtime.realtime_env import RealtimeEnv
from runtime.realtime_supervisor import RealtimeSupervisor


class PostActionTests(unittest.IsolatedAsyncioTestCase):
    memory_mode = 'native_recent'
    rows = _Fixture.rows
    asyncTearDown = _Fixture.asyncTearDown
    _base_setup = _Fixture._base_setup
    _full_setup = _Fixture._full_setup
    _native_setup = _Fixture.asyncSetUp

    async def asyncSetUp(self):
        await self._native_setup()
        self.s.args.wait_observation_mode = 'action_complete'
        self.s.args.action_budget = 3
        self.policy.observation_mode = 'action_complete'

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=INITIAL_IDS, wait_output=WAIT_OUTPUT,
            native_history_layout=native_history_layout(getattr(self, 'model_key', 'qwen3.5-9b')),
            native_history_update=native_history_update(getattr(self, 'model_key', 'qwen3.5-9b')),
            reference_mode='full_wait_self_check', excluded_token_ids={22, 99},
            memory_mode='native_recent', observation_mode='action_complete')

    def install_browser(self, capture_delay=.15, release_started=None, allow_release=None):
        """Exercise production capture, executor and input locks with a fake CDP."""
        self.browser_events = []
        s = self.s
        env = RealtimeEnv(s.config)
        held = set()
        async def down(key):
            held.add(key)
            self.browser_events.append(('down', s.log.now()))
        async def up(key):
            if release_started is not None:
                release_started.set()
                await allow_release.wait()
            held.remove(key)
            self.browser_events.append(('up', s.log.now()))
        async def screenshot():
            self.assertFalse(held, 'Screenshot must never start with an input still held')
            self.browser_events.append(('capture_start', s.log.now()))
            await asyncio.sleep(capture_delay)
            self.assertFalse(held, 'Input must not start during capture')
            self.browser_events.append(('capture_end', s.log.now()))
            return self.path.read_bytes()
        env.game_manager = NS(page=NS(keyboard=NS(down=down, up=up), mouse=NS()),
            capture_screenshot_bytes=screenshot)
        env.start, env.close_game = AsyncMock(), AsyncMock()
        s.env = env
        s.capture = RealtimeSupervisor.capture.__get__(s)

    async def test_supervisor_has_no_background_capture_and_waits_for_real_keyup(self):
        self.action_text = ACTION
        self.install_browser()
        # Run the actual supervisor, including its policy/sampler selection.
        await self.s.model.close()
        self.s.model = ModelQueue(self.s.log)
        result = await asyncio.wait_for(self.s.run(), 5)
        self.assertIsNone(result['error'])
        self.assertEqual(result['executed_actions'], 3)
        self.assertEqual(result['captured_frames'], 3)
        self.assertEqual([event for event, _ in self.browser_events],
            ['capture_start', 'capture_end', 'down', 'up'] * 3)
        actions = self.rows('async_actions')
        captures = self.rows('captures')
        checks = self.rows('action_gate_decisions')
        for previous, capture, check in zip(actions, captures[1:], checks[1:]):
            self.assertGreaterEqual(capture['capture_start_mono'], previous['action_end'])
            self.assertGreaterEqual(check['start'], capture['capture_end_mono'])
        self.assertEqual(self.audit(), [])

    async def test_wait_completion_keeps_polling_gate_without_history_or_budget_changes(self):
        self.action_text = FULL_WAIT
        task = asyncio.create_task(self.policy.run())
        try:
            async def enough_checks():
                while len(self.rows('action_gate_decisions')) < 6:
                    await asyncio.sleep(.005)
            await asyncio.wait_for(enough_checks(), 3)
        finally:
            self.s.stop.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(self.s.decisions, 1)
        self.assertEqual(self.s.executed, 1)
        self.assertEqual(len(self.policy.context.rounds), 1)
        self.assertEqual(self.policy.reference['reference_kind'], 'full_wait_self_check')
        self.assertTrue(all(not c['gate_fire'] for c in self.rows('action_gate_decisions')[1:]))
        self.assertEqual(self.audit(), [])

    async def test_invalid_actions_return_to_fresh_gate_with_model_history_policy(self):
        self.action_text = 'invalid'
        await asyncio.wait_for(self.policy.run(), 3)
        self.assertEqual(self.s.decisions, 3)
        self.assertEqual(self.s.executed, 0)
        self.assertEqual(len(self.rows('captures')), 3)
        self.assertEqual([r['proposal'] for r in self.policy.context.rounds],
            [2, 3] if self.policy.keep_invalid_native_rounds else [])
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')], ['nll_gate']*3)
        self.assertEqual(self.audit(), [])

    async def test_reset_cancellation_waits_for_release_without_another_capture(self):
        self.action_text = ACTION
        started, allowed = asyncio.Event(), asyncio.Event()
        self.install_browser(.001, started, allowed)
        task = asyncio.create_task(self.policy.run())
        try:
            await asyncio.wait_for(started.wait(), 3)
            self.s.resetting = True
            self.s.episode += 1
            task.cancel()
            await asyncio.sleep(.01)
            task.cancel()
            await asyncio.sleep(.01)
            self.assertFalse(task.done(), 'Reset must await input release')
        finally:
            allowed.set()
            await asyncio.gather(task, return_exceptions=True)
        self.assertEqual([event for event, _ in self.browser_events],
            ['capture_start', 'capture_end', 'down', 'up'])
        reset = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(reset.context.rounds, [])
        self.assertEqual(reset.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.audit(), [])

    async def test_exhausted_budget_after_reset_does_not_capture_or_generate(self):
        self.s.decisions = self.s.args.action_budget
        await self.policy.run()
        self.assertEqual(self.rows('captures'), [])
        self.assertEqual(self.rows('async_generations'), [])
        self.assertEqual(self.s.reason, 'action_budget')

    async def test_analyzer_checks_overlap_unused_captures_and_post_action_evidence(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        self.action_text = ACTION
        await asyncio.wait_for(self.policy.run(), 3)
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False),
            action_gate=dict(theta=1, fixed_wait_token_ids=INITIAL_IDS, fixed_wait_output=WAIT_OUTPUT,
                native_history_layout=native_history_layout(getattr(self, 'model_key', 'qwen3.5-9b')),
                reference_mode='full_wait_self_check', excluded_token_ids=[22, 99],
                memory_mode='native_recent', observation_mode='action_complete'))))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        previous = self.rows('async_actions')[0]
        def early_frame(name):
            data = self.rows(name)
            if name == 'captures.jsonl':
                data[1]['capture_start_mono'] = previous['action_submit'] + .001
            return data
        self.assertIn('post_action_evidence_before_completion', self.audit(early_frame))
        self.assertIn('post_action_capture_overlaps_execution', self.audit(early_frame))
        def background(name):
            data = self.rows(name)
            if name == 'captures.jsonl':
                extra = dict(data[0], frame_index=999, role='observer',
                    capture_start_mono=previous['action_submit']+.001,
                    capture_end_mono=previous['action_end']-.001)
                data.append(extra)
            return data
        self.assertIn('post_action_background_capture', self.audit(background))
        self.assertIn('post_action_capture_overlaps_execution', self.audit(background))
        # Verify full analyzer integration, not just direct audit invocation.
        (self.root/'captures.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in early_frame('captures.jsonl')))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertIn('post_action_evidence_before_completion', row['violations'])


class PostActionEntryTests(unittest.TestCase):
    def test_profile_suite_and_cli_select_new_mode_without_changing_other_parameters(self):
        import yaml
        from run_harness_rt import parser
        root = Path(__file__).resolve().parents[2]
        old = json.loads((root/'benchmark/policy_profiles/general_livestar_full_wait_selfcheck_native_recent2_lookup4_nothinking.json').read_text())
        new = json.loads((root/'benchmark/policy_profiles/general_livestar_full_wait_selfcheck_native_recent2_post_action_lookup4_nothinking.json').read_text())
        suite = yaml.safe_load((root/'benchmark/suites/harness_rt_qwen35_9b_full_wait_native_recent_post_action_40_s7.yaml').read_text())
        self.assertEqual(new['parameters'], dict(old['parameters'], wait_observation_mode='action_complete'))
        self.assertEqual(len(suite['cases']), 40)
        self.assertEqual(len({c['game'] for c in suite['cases']}), 36)
        self.assertEqual(suite['parameters']['policy_profile'], new['id'])
        self.assertEqual(suite['policy_name'], new['name'])
        argv = ['--config', '29_tetris+29_01+qwen3.5-9b', '--seed', '7', '--out-dir', '/tmp/not-launched']
        for key, value in suite['parameters'].items():
            argv.append('--'+key.replace('_', '-'))
            if not isinstance(value, bool):
                argv.append(str(value))
        args = parser().parse_args(argv)
        for key, value in new['parameters'].items():
            self.assertEqual(getattr(args, key), value)

    def test_entrypoint_records_serial_scheduling_and_gate_audit_mode(self):
        from contextlib import nullcontext
        from dataclasses import make_dataclass
        from streaming_config import GateConfig
        import run_harness_rt as runner
        config = make_dataclass('ObserverConfig', [('gate', GateConfig)])(GateConfig(1.03, 1, 1, True, 1, False))
        engine = NS(server_info=dict(capabilities=dict(top1_gated_generate_v1=True)),
            tokenizer=NS(encode=Mock(return_value=INITIAL_IDS), special_ids={22, 99}),
            max_pixels=262144, calls=[], prepare=Mock(), generate=Mock())
        response = NS(raise_for_status=lambda: None,
            json=lambda: dict(data=[dict(id='gameworld-qwen35-9b')]))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(runner, 'source_identity', return_value={}), \
                patch.object(runner, 'game_library_identity', return_value={}), \
                patch.object(runner, 'setup_logging'), \
                patch.object(runner.subprocess, 'check_output', return_value='test'), \
                patch.object(runner.requests, 'get', return_value=response), \
                patch.object(runner, 'connect_observer', side_effect=AssertionError('use resident bundle')), \
                patch('backends.vllm_http.experiment', side_effect=lambda *a, **k: nullcontext()), \
                patch.object(runner, 'RealtimeSupervisor', return_value=NS(run=AsyncMock(return_value=dict(error=None)))):
            args = runner.parser().parse_args(['--config', '29_tetris+29_01+qwen3.5-9b',
                '--harness', 'livestar-wait-gate', '--seed', '7', '--out-dir', tmp,
                '--served-model', 'gameworld-qwen35-9b', '--ours-memory-mode', 'native_recent',
                '--wait-reference-mode', 'full_wait_self_check', '--wait-observation-mode', 'action_complete'])
            self.assertEqual(runner.run_once(args, (engine, NS(), config)), 0)
            meta = json.loads((Path(tmp)/'run_config.json').read_text())
            self.assertEqual(meta['action_gate']['observation_mode'], 'action_complete')
            self.assertEqual(meta['action_gate']['wakeups'], ['nll_gate'])
            self.assertEqual(meta['action_gate']['max_pending_candidates'], 0)
            self.assertIn('no background screenshots', meta['scheduling'])
            self.assertFalse(meta['stm_enabled'])


del _Fixture
