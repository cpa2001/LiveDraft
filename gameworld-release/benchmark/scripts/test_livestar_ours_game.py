"""Method correspondence, actual General parsing and finite-action scheduling (no GPU)."""
import asyncio
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

ROOT = Path(__file__).resolve().parents[2]
LS = ROOT.parent
sys.path[:0] = [str(ROOT), str(LS), str(LS/'inference')]
from catalog import build_runtime_config
from run_harness_rt import parser
from runtime.livestar_game_context import GameSTM
from runtime.livestar_game_audit import audit_ours_game
from runtime.harnesses.livestar_ours_game import LiveStarOursGamePolicy
from runtime.realtime_common import Journal, ModelQueue
from runtime.realtime_supervisor import RealtimeSupervisor
from streaming_config import GateConfig


def frame(i, path='frame.png'):
    return dict(frame_index=i, path=path, capture_end_mono=float(i), episode_id=0)


class ContextTests(unittest.TestCase):
    def test_action_history_orders_later_screens_after_their_input(self):
        engine = NS(load_frame=lambda path: NS(grid=(2, 2)))
        ctx = GameSTM('native', 100, chronological_actions=True)
        ctx = ctx.stage(frame(1, 'before.png'), 'first action', [7], engine)
        ctx.arm_birth(1)
        ctx.silent(frame(2, 'after.png'), engine, 1)
        ctx = ctx.stage(frame(3, 'next_birth.png'), 'second action', [8], engine)
        ctx.arm_birth(1)
        ctx.silent(frame(4, 'later.png'), engine, 1)
        payload, paths = ctx.payload(frame(5, 'current.png'))
        messages = payload['messages']
        self.assertEqual(paths, ['before.png', 'after.png', 'next_birth.png', 'later.png', 'current.png'])
        self.assertEqual([m['role'] for m in messages],
            ['system', 'user', 'assistant', 'user', 'user', 'assistant', 'user', 'user'])
        self.assertEqual(messages[2]['content'], 'first action')
        self.assertIn('2.000000', messages[3]['content'][0]['text'])
        self.assertEqual(messages[5]['content'], 'second action')
        self.assertIn('4.000000', messages[6]['content'][0]['text'])

    def test_pruned_birth_does_not_reorder_post_action_evidence(self):
        engine = NS(load_frame=lambda path: NS(grid=(2, 2)))
        ctx = GameSTM('native', 1, chronological_actions=True)
        ctx = ctx.stage(frame(1, 'before.png'), 'executed action', [7], engine)
        ctx.arm_birth(9)
        ctx.silent(frame(2, 'after.png'), engine, 1)
        self.assertNotIn(1, ctx.frames)
        payload, paths = ctx.payload(frame(3, 'current.png'))
        messages = payload['messages']
        self.assertEqual(paths, ['after.png', 'current.png'])
        self.assertIn('pruned', messages[1]['content'][0]['text'])
        self.assertEqual(messages[2]['content'], 'executed action')
        self.assertIn('2.000000', messages[3]['content'][0]['text'])
        self.assertLessEqual(ctx.stm.token_count(), 1)

    def test_self_check_repeats_birth_and_silence_uses_extended_clip(self):
        engine = NS(load_frame=lambda path: NS(grid=(4, 4)))
        old = GameSTM('native system', 100)
        staged = old.stage(frame(1), 'Action output', [7, 8], engine)
        self.assertEqual(old.stm.clips, [])
        payload, paths = staged.payload(frame(1))
        self.assertEqual(paths, ['frame.png', 'frame.png'])
        self.assertEqual([m['role'] for m in payload['messages']], ['system', 'user', 'assistant', 'user'])
        staged.arm_birth(2)
        staged.silent(frame(2, 'second.png'), engine, 3)
        payload, paths = staged.payload(frame(3, 'third.png'))
        self.assertEqual(paths, ['frame.png', 'second.png', 'third.png'])
        self.assertEqual(staged.stm.clips[0].frames[0].n_tokens, 4)

    def test_original_stm_pruning_and_closed_token_accounting(self):
        engine = NS(load_frame=lambda path: NS(grid=(2, 2)))
        ctx = GameSTM('native', 4).stage(frame(1), 'a', [7, 8], engine)
        ctx.arm_birth(1)
        ctx.silent(frame(2), engine, 10)
        ctx.silent(frame(3), engine, 2)
        new = ctx.stage(frame(4), 'b', [9], engine)
        reference = copy.deepcopy(new.stm)
        new.arm_birth(1)
        reference.clips[-1].frames[0].score = 1
        reference.compress()
        new.compress()
        self.assertEqual(new.stm.clips, reference.clips)
        self.assertEqual(new.active_ids, (9,))
        self.assertEqual(new.stm.clips[-1].caption_tokens, 0)
        self.assertEqual(set(new.frames), {f.t for c in new.stm.clips for f in c.frames})


class Tokenizer:
    special_ids = {99}
    word_start_ids = {10, 20}
    def decode(self, ids, **kwargs):
        return 'Action: wait.\n<tool_call>\n<function=wait>\n</function>\n</tool_call>'


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Load image-token accounting before the short scheduling deadlines.
        # Isolated tests do not get this import from test_livestar_game_requests.
        from backends.qwen3vl_frames import MERGE_SIZE
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        from PIL import Image
        self.path = self.root/'000001.png'
        Image.new('RGB', (16, 16)).save(self.path)
        model_key = getattr(self, 'model_key', 'qwen3.5-9b')
        args = parser().parse_args(['--config', f'29_tetris+29_01+{model_key}', '--harness',
            'livestar-ours-game', '--seed', '7', '--out-dir', str(self.root), '--wall-budget-sec', '0',
            '--action-budget', '3', '--action-gate-poll-sec', '.005', '--max-evidence-age-sec', '0'])
        engine = NS(tokenizer=Tokenizer(), answer_policy=NS(eos_token_ids=[99]),
            server_info=dict(capabilities=dict(top1_gated_generate_v1=True)),
            calls=[], load_frame=lambda path, expected_sha256=None: NS(grid=(2, 2)))
        s = RealtimeSupervisor(build_runtime_config(args.config), args, engine=engine,
            observer_config=NS(gate=GateConfig(1.03, 1, 1, True, 1, False)))
        s.log.close(); s.log = Journal(self.root)
        s.model = ModelQueue(s.log); s.model.start()
        self.duration, self.delay, self.fires, self.frames = .04, .001, False, 0
        self.gate_inputs, self.self_inputs = [], []
        async def capture(role):
            self.frames += 1
            now = s.log.now()
            return dict(frame_index=self.frames, path=str(self.path), episode_id=s.episode,
                capture_start_mono=now, capture_end_mono=now, evidence_source_time=now)
        async def execute(agent, action):
            s.env.wait_callback()
            await asyncio.sleep(self.duration)
        s.capture, s.evaluate_once = capture, AsyncMock(return_value=False)
        s.env = NS(execute_action=execute, _get_executor=lambda agent: NS(inspect_action=lambda action: dict(is_valid=True)))
        client = s.make_client(0)
        p = LiveStarOursGamePolicy(s, client, 0)
        def generate(*args, **kwargs):
            time.sleep(self.delay)
            return dict(token_ids=[10, 20, 99], finish_reason='stop', token_nll=[.01, .02, .01])
        def gate(engine, prompt, reference, theta, max_tokens):
            self.gate_inputs.append(copy.deepcopy(reference))
            time.sleep(self.delay)
            nll = [x + (2 if self.fires else 0) for x in reference['nll']]
            return dict(gate=dict(fired=self.fires, statistic=2 if self.fires else 0, token_nll=nll),
                action_result=generate() if self.fires else None)
        def score(payload, paths, ids, **kwargs):
            self.self_inputs.append((copy.deepcopy(payload), list(paths), tuple(ids)))
            return dict(nll=[.7, .8])
        p.decoder.score = Mock(side_effect=score)
        self.patches = [patch('runtime.harnesses.livestar_ours_game.prepare_request',
            side_effect=lambda *args: NS(expected_ids=(1, 2))),
            patch('runtime.harnesses.livestar_ours_game.generate_native_action', side_effect=generate),
            patch('runtime.harnesses.livestar_ours_game.gated_action', side_effect=gate)]
        for patched in self.patches: patched.start()
        self.s, self.policy, self.client = s, p, client

    async def asyncTearDown(self):
        self.s.stop.set()
        await self.s.model.close()
        self.s.log.close()
        for patched in self.patches: patched.stop()
        self.tmp.cleanup()

    def rows(self, name):
        p = self.root/(name if name.endswith('.jsonl') else name+'.jsonl')
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    async def test_reference_is_self_check_not_generation_and_commit_is_transactional(self):
        packet = await self.policy.propose('bootstrap')
        self.assertIsNone(self.policy.reference)
        self.assertEqual(self.policy.context.stm.clips, [])
        self.assertEqual(self.self_inputs[0][1], [str(self.path), str(self.path)])
        self.assertEqual(packet['reference']['nll'], (.7, .8))
        await self.s.act(self.client, 0, 'bootstrap', generated=packet)
        self.assertEqual(self.policy.action_gate.reference.token_nll, (.7, .8))
        self.assertEqual(self.policy.reference['ids'], (10, 20))
        self.assertEqual(audit_ours_game(self.rows, 1), [])

    async def test_silence_preserves_reference_and_consumes_no_action_step(self):
        packet = await self.policy.propose('bootstrap')
        await self.s.act(self.client, 0, 'bootstrap', generated=packet)
        before = copy.deepcopy(self.policy.reference)
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.s.decisions, 1)
        self.assertEqual(self.policy.reference, before)
        self.assertEqual(len(self.policy.context.stm.clips[-1].frames), 2)
        self.assertEqual(audit_ours_game(self.rows, 1), [])

    async def test_completion_renewal_uses_fresh_frame_and_is_not_a_gate_fire(self):
        await asyncio.wait_for(self.policy.run(), 3)
        self.assertEqual(self.s.executed, 3)
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')],
            ['bootstrap', 'action_completion', 'action_completion'])
        lives = self.rows('async_actions')
        for a, b in zip(lives, lives[1:]):
            self.assertLessEqual(a['action_end'], b['generation_start'])
        self.assertEqual(audit_ours_game(self.rows, 1), [])

    async def test_fire_prepares_one_candidate_without_overlap_or_lost_last_step(self):
        self.fires = True
        await asyncio.wait_for(self.policy.run(), 3)
        self.assertEqual(self.s.executed, 3)
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')], ['bootstrap', 'nll_gate', 'nll_gate'])
        lives = self.rows('async_actions')
        for a, b in zip(lives, lives[1:]):
            self.assertLessEqual(a['action_end'], b['action_submit'])
        self.assertEqual(audit_ours_game(self.rows, 1), [])

    async def test_discarded_candidate_cannot_change_memory(self):
        packet = await self.policy.propose('bootstrap')
        self.s.action_seq += 1
        await self.s.act(self.client, 0, 'bootstrap', generated=packet)
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.context.stm.clips, [])
        self.assertIsNone(self.policy.action_gate.reference)

    async def test_truncated_output_never_submits_or_arms(self):
        with patch('runtime.harnesses.livestar_ours_game.generate_native_action',
                return_value=dict(token_ids=[10, 20], finish_reason='length')):
            packet = await self.policy.propose('bootstrap')
        self.assertEqual(self.s.decisions, 1)
        self.assertIsNone(packet['action'])
        self.assertEqual(self.self_inputs, [])

    async def test_new_episode_has_empty_stm_and_no_reference(self):
        packet = await self.policy.propose('bootstrap')
        await self.s.act(self.client, 0, 'bootstrap', generated=packet)
        new = LiveStarOursGamePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(new.context.stm.clips, [])
        self.assertIsNone(new.reference)

    async def test_reset_during_gate_counts_generated_output_and_prevents_budget_bypass(self):
        packet = await self.policy.propose('bootstrap')
        await self.s.act(self.client, 0, 'bootstrap', generated=packet)
        self.s.args.action_budget = 2
        started, release = threading.Event(), threading.Event()
        def delayed_gate(engine, prompt, ref, *args):
            started.set()
            if not release.wait(2):
                raise TimeoutError('test did not release gate')
            return dict(gate=dict(fired=True, statistic=2, token_nll=[x+2 for x in ref['nll']]),
                action_result=dict(token_ids=[10, 20, 99], finish_reason='stop'))
        with patch('runtime.harnesses.livestar_ours_game.gated_action', side_effect=delayed_gate):
            pending = asyncio.create_task(self.policy.propose('nll_gate'))
            while not started.is_set():
                await asyncio.sleep(.001)
            self.s.episode = 1
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            new = LiveStarOursGamePolicy(self.s, self.s.make_client(1), 1)
            next_turn = asyncio.create_task(new.propose('bootstrap'))
            release.set()
            self.assertIsNone(await next_turn)
        self.assertEqual(self.s.decisions, 2)
        self.assertEqual(self.s.executed, 1)
        self.assertEqual(new.context.stm.clips, [])

    async def test_double_bootstrap_is_rejected(self):
        await self.policy.propose('bootstrap')
        with self.assertRaises(RuntimeError):
            await self.policy.propose('bootstrap')

    async def test_audit_rejects_self_check_and_gate_tampering(self):
        self.fires = True
        await asyncio.wait_for(self.policy.run(), 3)
        data = {name: self.rows(name) for name in ['action_gate_references.jsonl', 'action_gate_decisions.jsonl',
            'ours_self_checks.jsonl', 'async_generations.jsonl', 'async_actions.jsonl', 'async_commits.jsonl', 'draft_decisions.jsonl']}
        data['action_gate_references.jsonl'][0]['token_nll'][0] += 1
        data['action_gate_decisions.jsonl'][0]['gate_statistic'] += 10
        issues = audit_ours_game(lambda name: data.get(name, []), 1)
        self.assertIn('ours_reference_not_from_self_check', issues)
        self.assertIn('ours_fixed_reference_changed', issues)
        self.assertIn('ours_top1_decision_mismatch', issues)

    async def test_existing_full_analyzer_accepts_new_trace(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        self.fires = True
        await asyncio.wait_for(self.policy.run(), 3)
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False), action_gate=dict(theta=1))))
        row = analyze_record(dict(harness='livestar-ours-game', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        self.assertEqual(row['ours_game_generations_by_trigger'],
            dict(bootstrap=1, nll_gate=2, action_completion=0, decision_retry=0))


if __name__ == '__main__':
    unittest.main()
