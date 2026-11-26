"""Behavior and lifecycle checks for the explicitly bounded experimental STM."""
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

from agents.harness.memory import MemoryStore, build_memory_round
from runtime.native_recent_stm1 import NativeRecentSTM1
from runtime.livestar_game_audit import audit_ours_game
from test_qwen3vl_completed_history import CompletedHistoryTests as Base, ACTION, FULL_WAIT, WAIT_OUTPUT
from test_livestar_full_wait_gate import INITIAL_IDS


class SelectionTests(unittest.TestCase):
    def test_older_best_survives_recent_protected_and_ties_prefer_newer(self):
        client = SimpleNamespace(config=SimpleNamespace(enable_memory=True, memory_rounds=2,
            memory_format='vtvtvt'), memory_store=MemoryStore(2))
        context = NativeRecentSTM1(client)
        for i, score in enumerate([1., 3., 2., 1., 4.], 1):
            candidate = copy.copy(context.client)
            candidate.memory_store = copy.deepcopy(context.client.memory_store)
            candidate.memory_store.add_memory_round(build_memory_round(screenshot_path=f'{i}.png', action=str(i)))
            staged = context.stage(dict(frame_index=i, path=f'{i}.png'), str(i),
                client=candidate, proposal=i, selection_score=score)
            self.assertNotEqual(context.rounds, staged.rounds)
            context = staged
            expected = [1] if i == 1 else ([4, 5] if i == 5 else [1, i])
            self.assertEqual([r['proposal'] for r in context.rounds], expected)
            entries = context.client.memory_store.get_recent_memory_rounds(2)
            self.assertEqual([e.image_path for e in entries if e.type == 'image'], [f'{j}.png' for j in expected])
            self.assertEqual([e.text for e in entries if e.field == 'action'], [str(j) for j in expected])


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    model_key = 'qwen3-vl-32b-instruct-fp8'
    memory_mode = 'native_recent_stm1'
    rows = Base.rows
    asyncTearDown = Base.asyncTearDown
    _full_setup = Base._full_setup
    _fixture_setup = Base._fixture_setup
    _native_setup = Base._native_setup
    _base_setup = Base._base_setup
    asyncSetUp = Base.asyncSetUp
    submit = Base.submit

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=INITIAL_IDS, wait_output=WAIT_OUTPUT,
            reference_mode='full_wait_self_check', excluded_token_ids={22, 99},
            memory_mode=self.memory_mode, observation_mode='action_complete',
            native_history_layout='inline_action_history', history_update='completed_decisions')

    async def test_valid_invalid_selfcheck_and_oracle(self):
        for text in [ACTION, 'invalid prose', ACTION, FULL_WAIT]:
            self.action_text = text
            self.rises = {0: 2}
            packet = await self.submit()
            self.assertTrue(packet['history_committed'])
            frame = await self.s.capture('actor')
            _, paths = self.policy.context.payload(frame)
            self.assertLessEqual(len(paths), 3)
            self.assertEqual(paths[-2], packet['frame']['path'])
            self.assertEqual(self.audit(), [])
        data = {name: copy.deepcopy(self.rows(name)) for name in
            ['action_gate_references', 'action_gate_decisions', 'ours_self_checks', 'wait_initial_scores',
             'async_generations', 'async_actions', 'async_commits', 'draft_decisions', 'action_submissions',
             'decision_acceptances', 'captures', 'ours_history', 'decisions']}
        data['action_gate_decisions'][-1]['image_paths'].insert(0, 'extra.png')
        self.assertIn('stm1_image_limit_or_order_mismatch', self.audit(lambda name: data.get(name.removesuffix('.jsonl'), [])))

    test_stale_version_frame_and_episode_never_accept_history = Base.test_stale_version_frame_and_episode_never_accept_history
    test_silence_preserves_history_and_reset_clears = Base.test_silence_preserves_history_and_reset_clears
    test_provider_error_and_cancelled_generation_do_not_accept = Base.test_provider_error_and_cancelled_generation_do_not_accept
    test_duplicate_acceptance_is_rejected = Base.test_duplicate_acceptance_is_rejected

    test_history_is_installed_before_validation_and_executor = Base.test_history_is_installed_before_validation_and_executor
    test_execution_cancel_after_acceptance_keeps_history_without_wait_reference = Base.test_execution_cancel_after_acceptance_keeps_history_without_wait_reference
    test_expiry_after_acceptance_keeps_history_without_input = Base.test_expiry_after_acceptance_keeps_history_without_input


if __name__ == '__main__':
    unittest.main()
