"""Native prompt parity and transactional history for full wait self-check."""
import copy
import json
from pathlib import Path
import shutil
import unittest

from test_livestar_full_wait_gate import FullWaitTests, ACTION, FULL_WAIT, INITIAL_IDS, WAIT_OUTPUT
from test_livestar_ours_game import PolicyTests
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy
from runtime.livestar_game_audit import audit_ours_game, assistant_text, native_inline_content
from runtime.native_recent_history import native_history_layout, native_history_update


class NativeRecentTests(unittest.IsolatedAsyncioTestCase):
    memory_mode = 'native_recent'
    rows = PolicyTests.rows
    asyncTearDown = PolicyTests.asyncTearDown
    _base_setup = PolicyTests.asyncSetUp
    _full_setup = FullWaitTests.asyncSetUp
    submit = FullWaitTests.submit

    async def asyncSetUp(self):
        await self._full_setup()
        self.s.args.action_budget = 10
        capture = self.s.capture
        async def distinct_capture(role):
            frame = await capture(role)
            path = self.root/f"native_{frame['frame_index']:06}.png"
            shutil.copy2(self.path, path)
            frame['path'] = str(path)
            frame.update(role=role, action_seq=self.s.action_seq, release_time=self.s.log.now())
            self.s.log.append('captures', **frame)
            return frame
        self.s.capture = distinct_capture

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=INITIAL_IDS, wait_output=WAIT_OUTPUT,
            native_history_layout=native_history_layout(getattr(self, 'model_key', 'qwen3.5-9b')),
            native_history_update=native_history_update(getattr(self, 'model_key', 'qwen3.5-9b')),
            reference_mode='full_wait_self_check', excluded_token_ids={22, 99}, memory_mode='native_recent')

    async def test_exact_native_payload_and_latest_two_rounds(self):
        native = self.s.make_client(0)
        native._build_data_url = lambda *a, **k: '<image_placeholder>'
        for i in range(4):
            self.action_text = f'Action {i}.\n'+ACTION
            packet = await self.submit()
            native.send_request = lambda p: dict(choices=[dict(message=dict(
                role='assistant', content=self.action_text), finish_reason='stop')])
            native.get_action(Path(packet['frame']['path']))
            frame = await self.s.capture('actor')
            path = Path(frame['path'])
            system, user, entries = native.prepare_prompt(path)
            expected = native.build_request_payload(system_prompt=system, user_prompt=user,
                memory_entries=entries, tools=native._tools, screenshot_path=path)
            payload, paths = self.policy.context.payload(frame)
            self.assertEqual(payload, expected)
            self.assertEqual(len(paths), min(i+1, 2)+1)
        self.assertEqual([r['proposal'] for r in self.policy.context.rounds], [3, 4])
        self.assertEqual(self.rows('ours_stm'), [])
        self.assertEqual(self.audit(), [])

    async def test_self_check_uses_native_retention_and_repeats_birth(self):
        self.action_text = ACTION
        await self.submit(); await self.submit()
        self.action_text = FULL_WAIT
        packet = await self.policy.propose('nll_gate')
        payload, paths, ids = self.self_inputs[-1]
        self.assertEqual(ids, self.generated_ids)
        self.assertEqual(len(paths), 3)
        self.assertEqual(paths[-2:], [packet['frame']['path']]*2)
        if native_history_layout(getattr(self, 'model_key', 'qwen3.5-9b')) == 'inline_action_history':
            self.assertEqual(payload['messages'][-1]['content'],
                native_inline_content([dict(text=ACTION), dict(text=FULL_WAIT)]))
        else:
            self.assertEqual(assistant_text(payload['messages'][-2]), FULL_WAIT)
        self.assertEqual([r['proposal'] for r in self.policy.context.rounds], [1, 2])
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertEqual([r['proposal'] for r in self.policy.context.rounds], [2, 3])
        self.assertEqual(self.policy.reference['ids'], self.generated_ids)
        self.assertEqual(self.audit(), [])

    async def test_silent_frames_do_not_replace_native_history_or_reference(self):
        await self.submit()
        history = self.policy.context.trace()
        reference = copy.deepcopy(self.policy.reference)
        for _ in range(4):
            self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.policy.context.trace(), history)
        self.assertEqual(self.policy.reference, reference)
        self.assertEqual(self.s.decisions, 1)
        self.assertEqual(self.audit(), [])

    async def test_nonwait_keeps_reference_and_expired_wait_cannot_commit(self):
        await self.submit()
        self.rises = {0: 2}
        self.action_text = ACTION
        reference = copy.deepcopy(self.policy.reference)
        await self.submit()
        self.assertEqual(self.policy.reference, reference)
        history = self.policy.context.trace()
        self.action_text = FULL_WAIT
        packet = await self.policy.propose('nll_gate')
        self.s.action_seq += 1
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.context.trace(), history)
        self.assertEqual(self.policy.reference, reference)
        self.assertEqual(self.audit(), [])
        reset = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(reset.context.rounds, [])
        self.assertEqual(reset.reference['reference_kind'], 'initial_floor')

    async def test_analyzer_rejects_wrong_history_and_self_check(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        await self.submit()
        self.assertIsNone(await self.policy.propose('nll_gate'))
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False),
            action_gate=dict(theta=1, fixed_wait_token_ids=INITIAL_IDS, fixed_wait_output=WAIT_OUTPUT,
                native_history_layout=native_history_layout(getattr(self, 'model_key', 'qwen3.5-9b')),
                reference_mode='full_wait_self_check', excluded_token_ids=[22, 99], memory_mode='native_recent'))))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        def wrong_history(name):
            data = self.rows(name)
            if name == 'action_gate_decisions.jsonl':
                data[-1]['history']['rounds'][0]['proposal'] = 999
            return data
        expected = ('native_recent_not_latest_completed_history' if self.policy.keep_invalid_native_rounds
            else 'native_recent_not_latest_submitted_history')
        self.assertIn(expected, self.audit(wrong_history))
        def wrong_check(name):
            data = self.rows(name)
            if name == 'ours_self_checks.jsonl':
                data[-1]['context']['messages'][1]['content'][0]['text'] = 'Non-native prompt'
            return data
        self.assertIn('native_recent_not_native_user_format', self.audit(wrong_check))


del FullWaitTests, PolicyTests
