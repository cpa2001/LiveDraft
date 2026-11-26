"""Confirmatory plans require an audited candidate and cannot be rewritten."""
import json
from pathlib import Path
import tempfile
import unittest

from freeze_task_efficiency_confirmation import confirmation_harness_parameters, freeze


class ConfirmationPlanTests(unittest.TestCase):
    def development(self, root, promising=True):
        development = root/'development'
        development.mkdir()
        values = {'task_benefit_selection.json': dict(development_task_benefit_observed=promising,
            sources={}, parameters=dict(wall_budget_sec=60, action_budget=400, stream_context='grounded')),
            'development_final_audit.json': dict(passed=True),
            'resource_status.json': dict(phase='restored'),
            'manifest.json': dict(identity=dict(suite=dict(suite_name='development_v3')))}
        for name, value in values.items():
            (development/name).write_text(json.dumps(value))
        return development

    def test_no_task_gain_cannot_enter_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AssertionError):
                freeze(self.development(root, promising=False), root/'confirmation')
            self.assertFalse((root/'confirmation').exists())

    def test_plan_has_fixed_1000_runs_and_fresh_seeds_and_is_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            development = self.development(root)
            out = root/'confirmation'
            plan = freeze(development, out)
            import yaml
            suite = yaml.safe_load((out/'suite_plan.yaml').read_text())
            self.assertEqual(len(suite['cases']), 100)
            self.assertEqual(suite['seeds'], [1001, 1002, 1003, 1004, 1005])
            self.assertEqual(plan['runs'], 1000)
            self.assertEqual(plan['time45_followup']['seeds'], [2001, 2002, 2003, 2004, 2005])
            self.assertNotIn('profiles', suite)
            before = (out/'CONFIRMATION_PLAN.json').read_bytes()
            with self.assertRaises(AssertionError):
                freeze(development, out)
            self.assertEqual((out/'CONFIRMATION_PLAN.json').read_bytes(), before)

    def test_time_route_cannot_be_started_without_first_independent_screening(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AssertionError):
                freeze(self.development(root), root/'time', route='time45')

    def test_candidate_encoding_does_not_leak_into_native_run_arguments(self):
        from run_harness_rt_parallel import make_runs
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            development = self.development(root)
            path = development/'task_benefit_selection.json'
            selection = json.loads(path.read_text())
            selection['parameters']['png_encoding'] = 'speed'
            path.write_text(json.dumps(selection))
            out = root/'confirmation'
            freeze(development, out)
            suite = yaml.safe_load((out/'suite_plan.yaml').read_text())
            rows = make_runs(suite)
            self.assertEqual(len(rows), 1000)
            for row in rows:
                parameters = {**suite['parameters'], **row.get('parameters', {})}
                self.assertEqual(parameters['png_encoding'], 'default' if row['harness'] == 'gameworld' else 'speed')
                self.assertEqual(parameters['wall_budget_sec'], 60)

    def test_encoding_override_preserves_conditional_candidate_budget(self):
        self.assertEqual(confirmation_harness_parameters({'png_encoding': 'speed'}, 'time45'), {
            'gameworld': {'png_encoding': 'default'}, 'livestar-stream-action': {'wall_budget_sec': 45}})


if __name__ == '__main__':
    unittest.main()
