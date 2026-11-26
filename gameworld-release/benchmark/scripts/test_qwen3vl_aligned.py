"""Exercise the aligned wait/history/executor contract with the real Qwen3-VL adapter."""
import test_livestar_full_wait_gate as full_wait
import test_livestar_native_recent as recent
import test_livestar_post_action as post_action
from unittest.mock import patch
from runtime.livestar_wait_reference import QWEN3VL_WAIT_OUTPUT


class Qwen3VLFixture:
    model_key = 'qwen3-vl-8b-instruct'

    async def asyncSetUp(self):
        # Keep the native Qwen3-VL parser, and supply its documented JSON tool calls.
        for module in (full_wait, recent, post_action):
            replacement = patch.multiple(module, WAIT_OUTPUT=QWEN3VL_WAIT_OUTPUT,
                FULL_WAIT='A <think>Wait for the next frame.</think>\n' + QWEN3VL_WAIT_OUTPUT,
                ACTION='<tool_call>\n{"name": "move_left", "arguments": {}}\n</tool_call>')
            replacement.start()
            self.addCleanup(replacement.stop)
        await super().asyncSetUp()


class Qwen3VLFullWaitTests(Qwen3VLFixture, full_wait.FullWaitTests):
    pass


class Qwen3VLNativeRecentTests(Qwen3VLFixture, recent.NativeRecentTests):
    async def test_inline_parsed_history_reasoning_and_tampering(self):
        from runtime.livestar_game_audit import native_inline_content
        text = ('Unstored prose. <tool_call>\n{"name":"wait",'
            '"arguments":{"reasoning":"Wait for a clear frame"}}\n</tool_call>')
        self.action_text = text
        await self.submit()
        check = self.rows('ours_self_checks')[-1]
        self.assertEqual(check['context']['messages'][-1]['content'],
            native_inline_content([dict(text=text)]))
        self.assertEqual(check['token_ids'], list(self.generated_ids))
        self.assertEqual(self.audit(), [])
        def wrong_action(name):
            rows = self.rows(name)
            if name == 'ours_self_checks.jsonl':
                content = rows[-1]['context']['messages'][-1]['content']
                next(item for item in content if item.get('text', '').startswith('Action:'))['text'] = 'Action: wrong\n'
            return rows
        self.assertIn('native_recent_self_check_history_mismatch', self.audit(wrong_action))
        self.assertIn('full_wait_self_check_not_actual_history', self.audit(wrong_action))


class Qwen3VLPostActionTests(Qwen3VLFixture, post_action.PostActionTests):
    pass
