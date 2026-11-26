"""Task-benefit gates must reject faster requests with unchanged task outcomes."""
import json
from pathlib import Path
import tempfile
import unittest

from analyze_task_efficiency import analyze, benefit_statistics, exact_paired_pvalue


class TaskBenefitTests(unittest.TestCase):
    def test_completed_but_unaudited_trajectories_are_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(game='g', task='04_01', seed=17, harness='livestar-stream-action',
                profile='stateful', run_id='bad', status='completed')
            manifest = dict(identity=dict(suite=dict(parameters={'wall_budget_sec':60},
                profiles={'feedback':{}, 'stateful':{}})), runs=[row])
            (root/'manifest.json').write_text(json.dumps(manifest))
            (root/'analysis.json').write_text(json.dumps(dict(runs=[dict(**row,
                violations=['stale_input'], paused_samples=0, held_inputs_after_run=[])])))
            result = analyze(root, reference_profile='feedback', samples=100)
            self.assertEqual(result['valid_completed'], 0)
            self.assertEqual(result['excluded_trajectories'][0]['reasons'], ['stale_input'])
            self.assertFalse(result['comparisons']['stateful']['statistics']['benefit_proven'])

    def test_selection_does_not_trade_success_for_progress_or_fast_calls(self):
        from select_task_efficiency import ranking
        successful = dict(successes=4, failure_penalized_mean_seconds=55, PG=.3)
        high_progress = dict(successes=3, failure_penalized_mean_seconds=54, PG=.9)
        self.assertGreater(ranking(successful), ranking(high_progress))

    def pairs(self, success=True, reference_time=40, candidate_time=30):
        return [dict(game=f'g{game}', task=f'{game}_{task}', seed=seed,
            reference=dict(success=success, event_time=reference_time if success else None),
            candidate=dict(success=success, event_time=candidate_time if success else None))
            for game in range(20) for task in range(5) for seed in range(5)]

    def test_equal_outcomes_and_times_cannot_prove_task_benefit(self):
        result = benefit_statistics(self.pairs(reference_time=50, candidate_time=50), samples=100)
        self.assertFalse(result['benefit_proven'])
        self.assertEqual(result['success_delta_60s']['exact_pvalue'], 1)

    def test_shorter_budget_requires_at_least_reference_success(self):
        pairs = self.pairs(reference_time=50, candidate_time=30)
        # At 45s the reference comparison still uses its full 60s success rate.
        result = benefit_statistics(pairs, samples=100)
        self.assertTrue(result['shorter_budget_gate'])
        for pair in pairs:
            pair['candidate'].update(success=False, event_time=None)
        result = benefit_statistics(pairs, samples=100)
        self.assertFalse(result['benefit_proven'])

    def test_success_gains_survive_task_and_game_clustering(self):
        pairs = self.pairs(success=False)
        for pair in pairs[::2]:
            pair['candidate'].update(success=True, event_time=30)
        result = benefit_statistics(pairs, samples=100)
        self.assertTrue(result['success_rate_gate'])
        self.assertFalse(result['shorter_budget_gate'])
        self.assertFalse(benefit_statistics(pairs[:10], samples=100)['benefit_proven'])

    def test_exact_discordant_probability(self):
        self.assertEqual(exact_paired_pvalue([1, 1, 1, 1]), 1/16)
        self.assertEqual(exact_paired_pvalue([1, -1]), .75)


if __name__ == '__main__':
    unittest.main()
