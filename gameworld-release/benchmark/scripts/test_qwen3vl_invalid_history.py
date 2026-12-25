"""Native parity after rejected Qwen3-VL decisions, without GPU inference."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

from test_qwen3vl_aligned import Qwen3VLNativeRecentTests as _Fixture
from runtime.harnesses import livestar_ours_game
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy
from runtime.livestar_wait_reference import QWEN3VL_WAIT_OUTPUT


class InvalidHistoryTests(_Fixture):
    async def test_mixed_valid_and_invalid_rounds_match_original_native_payload(self):
        native = self.s.make_client(0)
        native._build_data_url = lambda *a, **k: '<image_placeholder>'
        replies = [
            '<tool_call>{"name":"move_left","arguments":{}}</tool_call>',
            'invalid_prose_should_not_enter_prompt',
            '{"tool_name":"move_right","arguments":{}}',
            '<tool_call>{"name":"unregistered_button","arguments":{}}</tool_call>',
            QWEN3VL_WAIT_OUTPUT,
        ]
        for i, reply in enumerate(replies):
            with self.subTest(reply=reply):
                self.action_text = reply
                packet = await self.submit()
                native.send_request = lambda payload: dict(choices=[dict(message=dict(
                    role='assistant', content=reply), finish_reason='stop')])
                native.get_action(Path(packet['frame']['path']))
                frame = await self.s.capture('actor')
                system, user, entries = native.prepare_prompt(Path(frame['path']))
                expected = native.build_request_payload(system_prompt=system, user_prompt=user,
                    memory_entries=entries, tools=native._tools, screenshot_path=Path(frame['path']))
                payload, paths = self.policy.context.payload(frame)
                self.assertEqual(payload, expected)
                self.assertEqual(len(paths), min(i+1, 2)+1)
                self.assertNotIn('invalid_prose_should_not_enter_prompt', json.dumps(payload))
                if i in (1, 2, 3):
                    self.assertFalse(packet['committed'])
                    self.assertTrue(packet['history_committed'])
                    self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
                if i == 3:
                    self.assertIn('unregistered_button', json.dumps(payload))
                self.assertEqual(self.audit(), [])
        self.assertEqual(self.s.invalid, 3)
        self.assertEqual(self.s.executed, 2)
        self.assertEqual([r['proposal'] for r in self.policy.context.rounds], [4, 5])
        self.assertEqual(self.policy.reference['proposal'], 5)

    async def test_unparseable_round_is_observation_only_in_next_wait_self_check(self):
        self.action_text = 'move_right'
        rejected = await self.submit()
        self.action_text = QWEN3VL_WAIT_OUTPUT
        accepted = await self.submit()
        payload, paths, _ = self.self_inputs[-1]
        self.assertEqual(paths, [rejected['frame']['path'], accepted['frame']['path'], accepted['frame']['path']])
        text = '\n'.join(p.get('text', '') for p in payload['messages'][-1]['content'])
        self.assertNotIn('move_right', text)
        self.assertEqual(text.count('Action:'), 1)
        self.assertEqual(self.audit(), [])

    async def test_rejected_reply_cannot_replace_an_executed_wait_reference(self):
        await self.submit()
        reference = copy.deepcopy(self.policy.reference)
        self.rises = {0: 2}
        self.action_text = 'invalid'
        packet = await self.submit()
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.reference, reference)
        self.assertEqual(len(self.rows('action_gate_references')), 2)
        self.rises = {}
        history = self.policy.context.trace()
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.policy.context.trace(), history)
        self.assertEqual(self.audit(), [])

    async def test_expired_invalid_candidate_does_not_enter_history(self):
        self.action_text = 'invalid'
        packet = await self.policy.propose('nll_gate')
        self.s.action_seq += 1
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertEqual(self.policy.context.rounds, [])
        self.assertEqual(self.rows('ours_history'), [])
        self.assertFalse(self.rows('async_actions')[-1]['history_committed'])
        self.assertEqual(self.s.invalid, 0)
        self.assertEqual(self.audit(), [])

    async def test_reset_does_not_install_old_invalid_candidate_or_round(self):
        self.action_text = 'invalid'
        await self.submit()
        packet = await self.policy.propose('nll_gate')
        old_history = self.policy.context.trace()
        self.s.episode = 1
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertEqual(self.policy.context.trace(), old_history)
        reset = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(reset.context.rounds, [])
        self.assertEqual(reset.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.audit(), [])

    async def test_truncated_parsed_reply_retains_native_memory_without_executing(self):
        self.action_text = QWEN3VL_WAIT_OUTPUT
        original_gate = livestar_ours_game.gated_action
        def truncated(*args, **kwargs):
            result = original_gate(*args, **kwargs)
            result['action_result']['finish_reason'] = 'length'
            return result
        with patch.object(livestar_ours_game, 'gated_action', side_effect=truncated):
            packet = await self.submit()
        self.assertIsNone(packet['action'])
        self.assertEqual(packet['interaction']['parsed_action']['tool_name'], 'wait')
        frame = await self.s.capture('actor')
        payload, _ = self.policy.context.payload(frame)
        self.assertIn('Action:', json.dumps(payload))
        self.assertEqual(self.s.executed, 0)
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.self_inputs, [])
        self.assertEqual(self.audit(), [])

    async def test_audit_rejects_missing_duplicate_or_stale_invalid_history(self):
        self.action_text = 'invalid'
        await self.submit()
        self.action_text = QWEN3VL_WAIT_OUTPUT
        await self.submit()
        for mode in ('missing', 'duplicate', 'stale'):
            with self.subTest(mode=mode):
                def tampered(name):
                    rows = self.rows(name)
                    if name == 'ours_history.jsonl':
                        invalid = next(r for r in rows if r['event'] == 'invalid_decision')
                        if mode == 'missing': rows.remove(invalid)
                        elif mode == 'duplicate': rows.append(copy.deepcopy(invalid))
                        else: invalid['time'] = -1
                    return rows
                expected = ('native_recent_invalid_round_not_current_rejection' if mode == 'stale'
                    else 'native_recent_invalid_round_mismatch')
                self.assertIn(expected, self.audit(tampered))

    async def test_full_analyzer_distinguishes_invalid_history_from_unsubmitted_actions(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        from test_livestar_full_wait_gate import INITIAL_IDS
        self.action_text = 'move_right'
        await self.submit()
        metadata = dict(args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False), action_gate=dict(theta=1,
                fixed_wait_token_ids=INITIAL_IDS, fixed_wait_output=QWEN3VL_WAIT_OUTPUT,
                native_history_layout='inline_action_history', native_history_update='completed_decisions',
                reference_mode='full_wait_self_check', excluded_token_ids=[22, 99], memory_mode='native_recent'))
        (self.root/'run_config.json').write_text(json.dumps(metadata))
        run = dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=0, status='completed', output=str(self.root))
        self.assertEqual(analyze_record(run, self.root)['violations'], [])
        rows = self.rows('async_actions')
        rows[0]['error'] = 'cancelled_by_supervisor'
        (self.root/'async_actions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        violations = analyze_record(run, self.root)['violations']
        self.assertIn('native_recent_invalid_round_not_current_rejection', violations)
        self.assertIn('unsubmitted_candidate_changed_memory', violations)


del _Fixture
