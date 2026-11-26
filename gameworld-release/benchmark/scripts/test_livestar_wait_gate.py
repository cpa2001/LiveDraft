"""Last executed wait reference, numeric initialization and causal submission."""
import asyncio
import copy
import json
import unittest
from unittest.mock import Mock, patch

from test_livestar_ours_game import PolicyTests as _Fixture
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy, WAIT_OUTPUT
from runtime.livestar_game_audit import audit_ours_game
from runtime.livestar_wait_reference import INITIAL_WAIT_NLL


ACTION = 'Action: Move left.\n<tool_call>\n<function=move_left>\n</function>\n</tool_call>'
WAIT_IDS = (30, 31, 32)


class WaitGateTests(unittest.IsolatedAsyncioTestCase):
    rows = _Fixture.rows
    asyncTearDown = _Fixture.asyncTearDown
    _base_setup = _Fixture.asyncSetUp

    async def asyncSetUp(self):
        await self._base_setup()
        self.s.args.harness = 'livestar-wait-gate'
        self.s.engine.tokenizer.encode = Mock(return_value=WAIT_IDS)
        self.action_text, self.nll = ACTION, [.5]*len(WAIT_IDS)
        self.s.engine.tokenizer.decode = lambda ids, **kw: WAIT_OUTPUT if tuple(ids) == WAIT_IDS else self.action_text
        original_capture = self.s.capture
        async def capture(role):
            f = await original_capture(role)
            f['action_seq'] = self.s.action_seq
            return f
        self.s.capture = capture
        self.policy = LiveStarWaitGatePolicy(self.s, self.client, 0)
        self.policy.decoder.score = Mock(side_effect=AssertionError('no separate reference request'))
        def gate(engine, prompt, ref, theta, *args):
            self.gate_inputs.append(copy.deepcopy(ref))
            statistic = max(self.nll[i]-ref['nll'][i] for i in ref['indices'])
            return dict(gate=dict(fired=statistic > theta, statistic=statistic, token_nll=list(self.nll)),
                action_result=dict(token_ids=[10, 20, 99], finish_reason='stop') if statistic > theta else None)
        patched = patch('runtime.harnesses.livestar_ours_game.gated_action', side_effect=gate)
        patched.start()
        self.patches.append(patched)

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=WAIT_IDS, wait_output=WAIT_OUTPUT,
            reference_mode='last_executed_wait')

    async def submit(self, text):
        self.action_text = text
        packet = await self.policy.propose('nll_gate')
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        return packet

    async def test_only_actual_wait_submission_rearms_from_existing_score(self):
        initial = copy.deepcopy(self.policy.reference)
        await self.submit(ACTION)
        self.assertEqual(self.policy.reference, initial)
        self.action_text = WAIT_OUTPUT
        packet = await self.policy.propose('nll_gate')
        self.assertEqual(packet['reference']['nll'], (.5, .5, .5))
        self.assertEqual(self.policy.reference, initial)
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        ref = copy.deepcopy(self.policy.reference)
        self.assertEqual(ref['nll'], (.5, .5, .5))
        self.assertEqual(ref['source_check_id'], 2)
        self.assertEqual(self.policy.context.stm.clips[-1].caption, WAIT_OUTPUT)
        self.nll = [2.5]*3
        await self.submit(ACTION)
        self.assertEqual(self.policy.reference, ref)
        self.assertEqual(self.policy.context.stm.clips[-1].caption, ACTION)
        self.assertEqual(self.policy.decoder.score.call_count, 0)
        self.assertEqual(self.rows('ours_self_checks'), [])
        self.assertEqual(self.rows('wait_initial_scores'), [])
        self.assertEqual(self.audit(), [])

    async def test_unsubmitted_wait_preserves_initial_floor(self):
        self.action_text = WAIT_OUTPUT
        before = copy.deepcopy(self.policy.reference)
        packet = await self.policy.propose('nll_gate')
        self.assertIsNotNone(packet['action'])
        self.assertEqual(self.policy.reference, before)
        self.assertEqual(len(self.rows('action_gate_references')), 1)
        self.assertEqual(self.policy.decoder.score.call_count, 0)
        self.assertEqual(self.audit(), [])

    async def test_expired_wait_never_installs_reference(self):
        self.action_text = WAIT_OUTPUT
        packet = await self.policy.propose('nll_gate')
        self.s.action_seq += 1
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.policy.context.stm.clips, [])
        self.assertEqual(self.audit(), [])

    async def test_every_generation_uses_numeric_rise_until_first_executed_wait(self):
        await asyncio.wait_for(self.policy.run(), 3)
        self.assertEqual(self.s.executed, 3)
        self.assertEqual(self.policy.decoder.score.call_count, 0)
        self.assertEqual([g['trigger'] for g in self.rows('async_generations')], ['nll_gate']*3)
        checks = self.rows('action_gate_decisions')
        self.assertEqual(len(checks), 3)
        for c in checks:
            self.assertEqual(c['reference_nll'], [INITIAL_WAIT_NLL]*3)
            self.assertEqual(c['gate_statistic'], .5-INITIAL_WAIT_NLL)
            self.assertTrue(c['gate_fire'])
            self.assertEqual(c['reason'], 'nll_gate')
        lives = self.rows('async_actions')
        for a, b in zip(lives, lives[1:]):
            self.assertLessEqual(a['action_end'], b['action_submit'])
        self.assertEqual(len(self.rows('action_gate_references')), 1)
        self.assertEqual(self.audit(), [])

    async def test_completion_and_silence_after_real_wait_do_not_rearm_or_admit(self):
        self.action_text = WAIT_OUTPUT
        task = asyncio.create_task(self.policy.run())
        try:
            async def observe():
                while not self.rows('async_actions') or len(self.gate_inputs) < 12:
                    await asyncio.sleep(.005)
            await asyncio.wait_for(observe(), 3)
        finally:
            self.s.stop.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(self.s.decisions, 1)
        self.assertEqual(self.s.executed, 1)
        end = self.rows('async_actions')[0]['action_end']
        self.assertTrue(any(c['start'] > end and not c['gate_fire'] for c in self.rows('action_gate_decisions')))
        self.assertEqual(self.policy.reference['nll'], (.5, .5, .5))
        self.assertEqual(len(self.rows('action_gate_references')), 2)
        self.assertEqual(self.audit(), [])

    async def test_next_actual_wait_refreshes_and_subthreshold_check_stays_silent(self):
        await self.submit(WAIT_OUTPUT)
        self.nll = [2.5]*3
        await self.submit(WAIT_OUTPUT)
        self.assertEqual(self.policy.reference['proposal'], 2)
        self.assertEqual(self.policy.reference['nll'], (2.5, 2.5, 2.5))
        self.nll = [3.5]*3  # strict greater than theta, not >=
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.s.decisions, 2)
        self.assertEqual(self.audit(), [])

    async def test_invalid_output_retries_through_same_gate_without_rearming(self):
        self.action_text = 'invalid'
        await asyncio.wait_for(self.policy.run(), 3)
        self.assertEqual(self.s.decisions, 3)
        self.assertEqual(self.s.executed, 0)
        self.assertEqual(len(self.rows('action_gate_references')), 1)
        self.assertEqual(self.policy.context.stm.clips, [])
        self.assertEqual(self.audit(), [])

    async def test_new_episode_restores_floor_not_previous_wait(self):
        await self.submit(WAIT_OUTPUT)
        new = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(new.reference['nll'], (INITIAL_WAIT_NLL,)*3)
        self.assertEqual(new.reference['proposal'], 0)
        self.assertEqual(new.context.stm.clips, [])
        self.assertEqual(self.audit(), [])

    async def test_unconditional_generation_rejected(self):
        for trigger in ['bootstrap', 'action_completion', 'decision_retry', 'no_wait_reference']:
            with self.assertRaises(ValueError):
                await self.policy.propose(trigger)

    async def test_reserved_action_version_is_not_proof_of_input_submission(self):
        self.s.action_seq = 4
        packet = dict(committed=True, submitted_at=2.0)
        self.assertFalse(self.policy.follows_submission(
            dict(action_seq=4, capture_start_mono=1.9, capture_end_mono=1.999), packet))
        self.assertFalse(self.policy.follows_submission(
            dict(action_seq=4, capture_start_mono=1.9, capture_end_mono=2.1), packet))
        self.assertTrue(self.policy.follows_submission(
            dict(action_seq=4, capture_start_mono=2.01, capture_end_mono=2.1), packet))

    async def test_full_analyzer_and_tamper_checks(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        await asyncio.wait_for(self.policy.run(), 3)
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False),
            action_gate=dict(theta=1, fixed_wait_token_ids=WAIT_IDS, fixed_wait_output=WAIT_OUTPUT,
                reference_mode='last_executed_wait'))))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=7, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        self.assertEqual(row['action_gate_fires'], 3)
        self.assertEqual(row['action_gate_initial_floor_fires'], 3)
        def tampered(name):
            rows = self.rows(name)
            if name == 'async_generations.jsonl':
                rows[0]['trigger'] = 'action_completion'
            return rows
        self.assertIn('wait_generation_bypassed_gate', self.audit(tampered))

    async def test_audit_rejects_wrong_reference_extra_request_and_nonwait_rearm(self):
        await self.submit(WAIT_OUTPUT)
        def tampered(name):
            rows = self.rows(name)
            if name == 'action_gate_references.jsonl':
                rows[-1]['token_nll'][0] += .25
            if name == 'ours_self_checks.jsonl':
                rows = [dict(episode_id=0, proposal=0)]
            if name == 'action_submissions.jsonl':
                rows[-1]['action']['semantic_controls'] = 'move_left'
            return rows
        issues = self.audit(tampered)
        self.assertIn('wait_reference_not_reused_arrival_score', issues)
        self.assertIn('wait_arrival_reference_has_extra_self_check', issues)
        self.assertIn('wait_reference_without_executed_wait', issues)

    async def test_audit_rejects_reverting_to_floor_after_wait(self):
        await self.submit(WAIT_OUTPUT)
        await self.policy.propose('nll_gate')
        def tampered(name):
            rows = self.rows(name)
            if name == 'action_gate_decisions.jsonl':
                rows[-1]['reference_proposal'] = 0
            return rows
        self.assertIn('wait_reference_not_latest_executed_wait', self.audit(tampered))


# Import the setup helper without collecting its original test class again.
del _Fixture


class WaitEntryPointTests(unittest.TestCase):
    def test_initial_score_is_covered_by_completed_artifact_seal(self):
        from pathlib import Path
        import tempfile
        from benchmark.scripts.analyze_harness_rt import artifact_seal
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = artifact_seal(root)
            (root/'wait_initial_scores.jsonl').write_text('{}\n')
            self.assertNotEqual(before, artifact_seal(root))

    def test_partial_audit_skips_unsettled_metadata_but_checks_completed_runs(self):
        from pathlib import Path
        import tempfile
        from benchmark.scripts.analyze_harness_rt import analyze_record
        with tempfile.TemporaryDirectory() as tmp:
            for harness in ['livestar-ours-game', 'livestar-wait-gate']:
                for status in ['pending', 'running', 'completed', 'error']:
                    with self.subTest(harness=harness, status=status):
                        row = analyze_record(dict(harness=harness, status=status,
                            game='29_tetris', task='29_01', seed=7, run_id='not_started'),
                            Path(tmp), settled_only=True)
                        self.assertEqual('missing_ours_game_gate_metadata' in row['violations'],
                            status in ['completed', 'error'])
                        self.assertEqual(row['calls'], 0)

    def test_resident_entry_binds_engine_before_recording_wait_tokens(self):
        from contextlib import nullcontext
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock
        import run_harness_rt as runner
        from streaming_config import GateConfig
        from dataclasses import make_dataclass
        config = make_dataclass('ObserverConfig', [('gate', GateConfig)])(GateConfig(1.03, 1, 1, True, 1, False))
        engine = NS(server_info=dict(capabilities=dict(top1_gated_generate_v1=True)),
            tokenizer=NS(encode=Mock(return_value=WAIT_IDS)), max_pixels=262144, calls=[],
            prepare=Mock(), generate=Mock())
        response = NS(raise_for_status=lambda: None,
            json=lambda: dict(data=[dict(id='gameworld-qwen35-9b')]))
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(runner, 'source_identity', return_value={}), \
                patch.object(runner, 'game_library_identity', return_value={}), \
                patch.object(runner, 'setup_logging'), \
                patch.object(runner.subprocess, 'check_output', return_value='test'), \
                patch.object(runner.requests, 'get', return_value=response), \
                patch.object(runner, 'connect_observer', side_effect=AssertionError('reuse resident bundle')), \
                patch('backends.vllm_http.experiment', side_effect=lambda *a, **k: nullcontext()), \
                patch.object(runner, 'RealtimeSupervisor', return_value=NS(run=AsyncMock(return_value=dict(error=None)))):
            args = runner.parser().parse_args(['--config', '29_tetris+29_01+qwen3.5-9b',
                '--harness', 'livestar-wait-gate', '--seed', '7', '--out-dir', tmp,
                '--served-model', 'gameworld-qwen35-9b'])
            self.assertEqual(runner.run_once(args, (engine, NS(), config)), 0)
            meta = json.loads((Path(tmp)/'run_config.json').read_text())
            self.assertEqual(meta['action_gate']['fixed_wait_token_ids'], list(WAIT_IDS))
            self.assertEqual(meta['action_gate']['wakeups'], ['nll_gate'])
            self.assertEqual(meta['action_gate']['reference_mode'], 'last_executed_wait')
            self.assertEqual(meta['action_gate']['initial_reference_nll'], INITIAL_WAIT_NLL)
            self.assertFalse(meta['native_draft']['reference_self_check'])
