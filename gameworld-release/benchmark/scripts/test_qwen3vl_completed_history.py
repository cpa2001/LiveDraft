"""Native Qwen3-VL payload parity and acceptance/cancellation boundaries; no GPU."""
import asyncio
import copy
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from test_livestar_native_recent import NativeRecentTests as _Native
from test_livestar_ours_game import PolicyTests as _Base
from test_livestar_full_wait_gate import INITIAL_IDS
from runtime.livestar_wait_reference import QWEN3VL_WAIT_OUTPUT as WAIT_OUTPUT
ACTION = '<tool_call>{"name":"move_left","arguments":{}}</tool_call>'
FULL_WAIT = 'A <think>Wait for the next frame.</think>\n' + WAIT_OUTPUT
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy
from runtime.livestar_game_audit import audit_ours_game
from runtime.realtime_common import ExpiredEvidence


class CompletedHistoryTests(unittest.IsolatedAsyncioTestCase):
    model_key = 'qwen3-vl-8b-instruct'
    memory_mode = 'native_recent'
    rows = _Base.rows
    asyncTearDown = _Base.asyncTearDown
    _full_setup = _Native._full_setup
    _fixture_setup = _Base.asyncSetUp
    _native_setup = _Native.asyncSetUp
    submit = _Native.submit

    async def _base_setup(self):
        await self._fixture_setup()
        self.s.args.native_history_update = 'completed_decisions'
        self.s.args.wait_observation_mode = 'action_complete'

    async def asyncSetUp(self):
        import test_livestar_full_wait_gate as fw
        import test_livestar_native_recent as nr
        for module in (fw, nr):
            replacement = patch.multiple(module, ACTION=ACTION, FULL_WAIT=FULL_WAIT, WAIT_OUTPUT=WAIT_OUTPUT)
            replacement.start()
            self.addCleanup(replacement.stop)
        await self._native_setup()
        self.action_text = ACTION
        self.finish_reason = 'stop'
        from runtime.harnesses import livestar_ours_game as module
        gate = module.gated_action.side_effect
        def with_finish(*args, **kwargs):
            result = gate(*args, **kwargs)
            if result['action_result']:
                result['action_result']['finish_reason'] = self.finish_reason
            return result
        module.gated_action.side_effect = with_finish

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=INITIAL_IDS, wait_output=WAIT_OUTPUT,
            reference_mode='full_wait_self_check', excluded_token_ids={22, 99},
            memory_mode='native_recent', observation_mode='action_complete',
            native_history_layout='inline_action_history', history_update='completed_decisions')

    async def assert_native_payload(self, native):
        frame = await self.s.capture('actor')
        path = Path(frame['path'])
        system, user, entries = native.prepare_prompt(path)
        expected = native.build_request_payload(system_prompt=system, user_prompt=user,
            memory_entries=entries, tools=native._tools, screenshot_path=path)
        payload, paths = self.policy.context.payload(frame)
        self.assertEqual(payload, expected)
        self.assertLessEqual(len(paths), 3)

    async def test_exact_native_payload_for_valid_invalid_truncated_and_empty(self):
        native = self.s.make_client(0)
        native._build_data_url = lambda *a, **k: '<image_placeholder>'
        for text, finish in [(ACTION, 'stop'), ('I cannot parse this screen.', 'stop'),
                (ACTION.replace('move_left', 'unregistered'), 'stop'),
                ('Partial output <tool_call>', 'length'), (ACTION, 'length'), ('', 'stop'), ('   ', 'stop'),
                (FULL_WAIT, 'stop')]:
            with self.subTest(text=text, finish=finish):
                self.action_text, self.finish_reason = text, finish
                packet = await self.submit()
                native.send_request = lambda p: dict(choices=[dict(message=dict(
                    role='assistant', content=text), finish_reason=finish)])
                native.get_action(Path(packet['frame']['path']))
                await self.assert_native_payload(native)
                self.assertTrue(packet['history_committed'])
                self.assertEqual(len(self.policy.context.rounds), min(packet['proposal'], 2))
                self.assertEqual(self.audit(), [])
        self.assertEqual(self.s.executed, 2)
        self.assertEqual(self.s.invalid, 6)
        self.assertEqual(self.rows('ours_stm'), [])

    async def test_unscorable_reply_and_executor_rejection_still_enter_history(self):
        self.generated_ids = (22,)  # excluded special token: not a scorable reference
        packet = await self.submit()
        self.assertTrue(packet['history_committed'])
        self.assertFalse(packet['committed'])
        self.generated_ids = (10, 20, 21, 22, 23)
        self.s.env._get_executor = lambda agent: type('Executor', (), {
            'inspect_action': staticmethod(lambda action: dict(is_valid=False))})()
        packet = await self.submit()
        self.assertTrue(packet['history_committed'])
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.context.rounds[-1]['text'], ACTION)
        self.assertEqual(self.s.executed, 0)
        self.assertEqual(self.audit(), [])

    async def test_history_is_installed_before_validation_and_executor(self):
        def inspect(action):
            self.assertEqual(self.policy.context.rounds[-1]['text'], ACTION)
            self.assertEqual(len(self.rows('decision_acceptances')), 1)
            return dict(is_valid=True)
        self.s.env._get_executor = lambda agent: type('Executor', (), {'inspect_action': staticmethod(inspect)})()
        execute = self.s.env.execute_action
        async def checked_execute(*args):
            self.assertEqual(self.policy.context.rounds[-1]['text'], ACTION)
            await execute(*args)
        self.s.env.execute_action = checked_execute
        packet = await self.submit()
        self.assertTrue(packet['committed'])
        self.assertEqual(len(self.rows('ours_history')), 1)
        self.assertEqual(self.rows('ours_history')[0]['event'], 'decision_completed')
        self.assertEqual(self.audit(), [])

    async def test_invalid_does_not_execute_or_replace_wait_reference(self):
        self.action_text = FULL_WAIT
        await self.submit()
        reference = copy.deepcopy(self.policy.reference)
        self.rises = {0: 2}
        self.action_text = 'Invalid reply without a tool call'
        packet = await self.submit()
        self.assertFalse(packet['committed'])
        self.assertTrue(packet['history_committed'])
        self.assertEqual(self.policy.reference, reference)
        self.assertEqual(self.s.executed, 1)
        self.action_text = FULL_WAIT
        packet = await self.policy.propose('nll_gate')
        payload, paths, _ = self.self_inputs[-1]
        self.assertEqual(paths[-2:], [packet['frame']['path']]*2)
        self.assertNotIn('Invalid reply without a tool call', json.dumps(payload))
        self.assertEqual(sum(c.get('text','').startswith('Action:') for c in payload['messages'][-1]['content']), 1)
        self.assertEqual(len(paths), 3)
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertEqual(self.audit(), [])

    async def test_execution_cancel_after_acceptance_keeps_history_without_wait_reference(self):
        self.action_text = FULL_WAIT
        entered = asyncio.Event()
        async def blocked(*args):
            entered.set()
            await asyncio.Event().wait()
        self.s.env.execute_action = blocked
        packet = await self.policy.propose('nll_gate')
        job = asyncio.create_task(self.s.act(self.client, 0, 'nll_gate', generated=packet))
        await asyncio.wait_for(entered.wait(), 2)
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        self.assertTrue(packet['history_committed'])
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.audit(), [])

    async def test_expiry_after_acceptance_keeps_history_without_input(self):
        async def expired(*args):
            raise ExpiredEvidence('input expired while waiting for browser lock')
        self.s.env.execute_action = expired
        packet = await self.submit()
        self.assertTrue(packet['history_committed'])
        self.assertFalse(packet['committed'])
        self.assertEqual(self.s.executed, 0)
        self.assertEqual(self.audit(), [])

    async def test_stale_version_frame_and_episode_never_accept_history(self):
        for kind in ('version', 'frame', 'episode'):
            with self.subTest(kind=kind):
                packet = await self.policy.propose('nll_gate')
                original = copy.deepcopy(packet['frame'])
                if kind == 'version':
                    self.s.action_seq += 1
                elif kind == 'frame':
                    packet['frame']['episode_id'] = -1
                else:
                    self.s.episode = 1
                await self.s.act(self.client, 0, 'nll_gate', generated=packet)
                self.assertFalse(packet.get('history_committed', False))
                self.assertEqual(self.policy.context.rounds, [])
                packet['frame'].update(original)
                self.s.episode = 0
        self.assertEqual(self.rows('decision_acceptances'), [])

    async def test_silence_preserves_history_and_reset_clears(self):
        self.action_text = FULL_WAIT
        await self.submit()
        history = self.policy.context.trace()
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.policy.context.trace(), history)
        new = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(new.context.rounds, [])
        self.assertEqual(len(new.context.payload(await self.s.capture('actor'))[1]), 1)
        self.assertEqual(self.audit(), [])

    async def test_provider_error_and_cancelled_generation_do_not_accept(self):
        target = 'runtime.harnesses.livestar_ours_game.gated_action'
        with patch(target, side_effect=RuntimeError('provider unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'provider unavailable'):
                await self.policy.propose('nll_gate')
        started, release = threading.Event(), threading.Event()
        from runtime.harnesses import livestar_ours_game as module
        gate = module.gated_action.side_effect
        def delayed(*args):
            started.set()
            release.wait(5)
            return gate(*args)
        with patch(target, side_effect=delayed):
            task = asyncio.create_task(self.policy.propose('nll_gate'))
            try:
                while not started.is_set():
                    await asyncio.sleep(.001)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            await self.s.model.close()
        self.assertEqual(self.policy.context.rounds, [])
        self.assertEqual(self.rows('decision_acceptances'), [])

    async def test_duplicate_acceptance_is_rejected(self):
        packet = await self.submit()
        with self.assertRaisesRegex(RuntimeError, 'duplicate'):
            packet['on_decision'](self.s.log.now())
        self.assertEqual(len(self.rows('ours_history')), 1)
        self.assertEqual(self.audit(), [])

    async def test_analyzer_and_negative_audits(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        self.action_text = 'invalid raw response'
        await self.submit()
        self.action_text = FULL_WAIT
        await self.submit()
        self.assertIsNone(await self.policy.propose('nll_gate'))
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False),
            action_gate=dict(theta=1, fixed_wait_token_ids=INITIAL_IDS, fixed_wait_output=WAIT_OUTPUT,
                reference_mode='full_wait_self_check', excluded_token_ids=[22, 99],
                memory_mode='native_recent', native_history_layout='inline_action_history', observation_mode='action_complete', history_update='completed_decisions'))))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        cases = [
            ('ours_history.jsonl', lambda rows: rows[1:], 'native_completed_missing_history_acceptance'),
            ('decision_acceptances.jsonl', lambda rows: rows+rows[:1], 'native_completed_duplicate_acceptance'),
            ('decision_acceptances.jsonl', lambda rows: [dict(rows[0], action_seq=999)]+rows[1:], 'native_completed_stale_identity'),
            ('decision_acceptances.jsonl', lambda rows: [dict(rows[0], time=999)]+rows[1:], 'native_completed_wrong_acceptance_time'),
            ('async_actions.jsonl', lambda rows: [dict(rows[0], history_committed=False)]+rows[1:], 'native_completed_lifecycle_mismatch'),
            ('action_gate_decisions.jsonl', lambda rows: [dict(rows[0], history_context={})]+rows[1:], 'native_completed_not_native_prompt'),
        ]
        for name, mutate, expected in cases:
            with self.subTest(name=name, expected=expected):
                def read(which):
                    data = self.rows(which)
                    return mutate(data) if which == name else data
                self.assertIn(expected, self.audit(read))

    async def test_unsupported_config_is_rejected(self):
        for key, value in [('ours_memory_mode', 'native_recent_stm'),
                ('wait_observation_mode', 'async'), ('config', '29_tetris+29_01+qwen3-vl-8b')]:
            old = getattr(self.s.args, key)
            setattr(self.s.args, key, value)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Completed native history'):
                LiveStarWaitGatePolicy(self.s, self.client, 0)
            setattr(self.s.args, key, old)


del _Native, _Base
