"""Full executed-wait reference: exact tokens, original self-check and no bypass."""
import copy
import json
import unittest
from unittest.mock import Mock, patch

from test_livestar_ours_game import PolicyTests as _Fixture
from runtime.harnesses.livestar_wait_gate import LiveStarWaitGatePolicy, WAIT_OUTPUT
from runtime.livestar_game_audit import audit_ours_game

FULL_WAIT = 'Action: No input is needed yet.\n' + WAIT_OUTPUT
ACTION = '<tool_call>\n<function=move_left>\n</function>\n</tool_call>'
INITIAL_IDS = (30, 31, 32)


class FullWaitTests(unittest.IsolatedAsyncioTestCase):
    rows = _Fixture.rows
    asyncTearDown = _Fixture.asyncTearDown
    _base_setup = _Fixture.asyncSetUp

    async def asyncSetUp(self):
        await self._base_setup()
        self.s.args.harness = 'livestar-wait-gate'
        self.s.args.wait_reference_mode = 'full_wait_self_check'
        self.s.args.ours_memory_mode = getattr(self, 'memory_mode', 'clip_stm')
        self.action_text, self.generated_ids = FULL_WAIT, (10, 20, 21, 22, 23)
        self.s.engine.tokenizer.encode = Mock(return_value=INITIAL_IDS)
        self.s.engine.tokenizer.special_ids = {22, 99}
        self.s.engine.tokenizer.decode = lambda ids, **kw: WAIT_OUTPUT if tuple(ids) == INITIAL_IDS else self.action_text
        self.policy = LiveStarWaitGatePolicy(self.s, self.client, 0)
        def score(payload, paths, ids, **kw):
            self.self_inputs.append((copy.deepcopy(payload), list(paths), tuple(ids)))
            return dict(nll=[.7 + i*.01 for i in range(len(ids))])
        self.policy.decoder.score = Mock(side_effect=score)
        self.rises = {}
        def gate(engine, prompt, ref, theta, max_tokens):
            self.gate_inputs.append(copy.deepcopy(ref))
            nll = ([.5]*len(ref['ids']) if ref['reference_kind'] == 'initial_floor' else
                [x+self.rises.get(i, 0) for i, x in enumerate(ref['nll'])])
            statistic = max(nll[i]-ref['nll'][i] for i in ref['indices'])
            return dict(gate=dict(fired=statistic > theta, statistic=statistic, token_nll=nll),
                action_result=dict(token_ids=list(self.generated_ids)+[99], finish_reason='stop',
                    token_nll=[.01]*(len(self.generated_ids)+1)) if statistic > theta else None)
        patched = patch('runtime.harnesses.livestar_ours_game.gated_action', side_effect=gate)
        patched.start(); self.patches.append(patched)

    def audit(self, read=None):
        return audit_ours_game(read or self.rows, 1, wait_ids=INITIAL_IDS, wait_output=WAIT_OUTPUT,
            reference_mode='full_wait_self_check', excluded_token_ids={22, 99})

    async def submit(self):
        packet = await self.policy.propose('nll_gate')
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        return packet

    async def test_actual_full_output_self_check_then_install_on_submission(self):
        packet = await self.policy.propose('nll_gate')
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        payload, paths, ids = self.self_inputs[0]
        self.assertEqual(ids, self.generated_ids)
        self.assertEqual(paths[-2:], [str(self.path)]*2)
        self.assertEqual(payload['messages'][-2], dict(role='assistant', content=FULL_WAIT))
        self.assertEqual(packet['reference']['indices'], [0, 1, 2, 4])
        self.assertEqual(packet['reference']['nll'], (.7, .71, .72, .73, .74))
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertEqual(self.policy.reference['ids'], self.generated_ids)
        self.assertEqual(self.policy.reference['reference_kind'], 'full_wait_self_check')
        self.assertEqual(self.rows('draft_decisions')[0]['body_token_ids'], list(self.generated_ids))
        self.assertEqual(self.audit(), [])

    async def test_prose_token_alone_can_fire_but_special_token_cannot(self):
        await self.submit()
        old = copy.deepcopy(self.policy.reference)
        self.rises = {3: 20}  # token 22 is special and must not affect Top1
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.rises = {0: 1}  # strict > theta
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.rises = {0: 1.1}  # explanatory prose changes, tool-call tokens do not
        self.action_text = ACTION
        packet = await self.submit()
        self.assertTrue(packet['committed'])
        self.assertEqual(self.policy.reference, old)
        self.assertEqual(self.policy.decoder.score.call_count, 1)
        self.assertEqual(self.audit(), [])

    async def test_new_wait_changes_complete_token_sequence_and_reference_length(self):
        await self.submit()
        self.rises = {0: 2}
        self.generated_ids = (10, 40, 41, 42, 43, 44, 45)
        self.action_text = 'Action: Wait for a gap.\n' + WAIT_OUTPUT
        await self.submit()
        self.assertEqual(self.policy.reference['ids'], self.generated_ids)
        self.assertEqual(len(self.policy.reference['nll']), 7)
        self.assertEqual(self.policy.reference['indices'], list(range(7)))
        self.rises = {}
        self.assertIsNone(await self.policy.propose('nll_gate'))
        self.assertEqual(self.gate_inputs[-1]['ids'], self.generated_ids)
        self.assertEqual(self.audit(), [])

    async def test_nonwait_does_not_selfcheck_or_replace_floor(self):
        self.action_text = ACTION
        await self.submit()
        self.assertEqual(self.policy.decoder.score.call_count, 0)
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.audit(), [])

    async def test_unsubmitted_or_expired_wait_never_installs_reference(self):
        packet = await self.policy.propose('nll_gate')
        self.assertEqual(self.audit(), [])
        self.s.action_seq += 1
        await self.s.act(self.client, 0, 'nll_gate', generated=packet)
        self.assertFalse(packet['committed'])
        self.assertEqual(self.policy.reference['reference_kind'], 'initial_floor')
        self.assertEqual(self.policy.context.stm.clips, [])
        self.assertEqual(self.audit(), [])

    async def test_reset_restores_floor_and_bypass_is_rejected(self):
        await self.submit()
        new = LiveStarWaitGatePolicy(self.s, self.s.make_client(1), 1)
        self.assertEqual(new.reference['ids'], INITIAL_IDS)
        self.assertEqual(new.reference['reference_kind'], 'initial_floor')
        for trigger in ['bootstrap', 'action_completion', 'decision_retry']:
            with self.assertRaises(ValueError):
                await new.propose(trigger)
        self.assertEqual(self.audit(), [])

    async def test_full_analyzer_and_tampered_output_span_are_rejected(self):
        from benchmark.scripts.analyze_harness_rt import analyze_record
        await self.submit()
        (self.root/'run_config.json').write_text(json.dumps(dict(
            args=dict(wall_budget_sec=0, max_evidence_age_sec=0, actor_max_tokens=2048),
            native_draft=dict(full_response_reuse=False),
            action_gate=dict(theta=1, fixed_wait_token_ids=INITIAL_IDS, fixed_wait_output=WAIT_OUTPUT,
                reference_mode='full_wait_self_check', excluded_token_ids=[22, 99]))))
        row = analyze_record(dict(harness='livestar-wait-gate', game='29_tetris', task='29_01',
            seed=0, status='completed', output=str(self.root)), self.root)
        self.assertEqual(row['violations'], [])
        for field, value, expected in [
                ('token_ids', [23], 'full_wait_reference_not_complete_generated_output'),
                ('scored_indices', [4], 'full_wait_reference_incomplete_scored_span'),
                ('token_nll', [.01]*5, 'full_wait_reference_not_self_checked')]:
            def tampered(name):
                rows = self.rows(name)
                if name == 'action_gate_references.jsonl': rows[-1][field] = value
                return rows
            with self.subTest(field=field): self.assertIn(expected, self.audit(tampered))


del _Fixture
