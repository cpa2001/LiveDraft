"""Actual end-to-end task benefit cannot be inferred from a shorter request."""
import json
from pathlib import Path
import tempfile
import unittest

from analyze_task_efficiency_confirmation import check_png_encoding, confirmed_statistics, load_record


class ConfirmationTests(unittest.TestCase):
    def test_encoding_modes_match_their_declared_arms(self):
        for harness, encoding in [('gameworld', 'default'), ('livestar-stream-action', 'speed')]:
            check_png_encoding(dict(parameters={'png_encoding': encoding}, capture_png_encoding=encoding),
                               harness, {'png_encoding': 'speed'})

    def test_native_encoding_leak_is_rejected(self):
        with self.assertRaises(AssertionError):
            check_png_encoding(dict(parameters={'png_encoding': 'speed'}, capture_png_encoding='speed'),
                               'gameworld', {'png_encoding': 'speed'})

    def test_mismatched_or_missing_encoding_metadata_is_rejected(self):
        for tagged in ('default', None):
            with self.subTest(tagged=tagged), self.assertRaises(AssertionError):
                check_png_encoding(dict(parameters={'png_encoding': 'speed'}, capture_png_encoding=tagged),
                                   'livestar-stream-action', {'png_encoding': 'speed'})

    def test_legacy_records_without_encoding_option_remain_supported(self):
        check_png_encoding(dict(parameters={}), 'gameworld', {})
        check_png_encoding(dict(parameters={}), 'livestar-stream-action', {})

    def pairs(self, route='time45', native_time=64, candidate_time=49, success=True):
        return [dict(game=f'g{game}', task=f'{game}_{task}', seed=seed,
            reference=dict(success=success, budget=60, penalized_task_seconds=native_time),
            candidate=dict(success=success, budget=45 if route == 'time45' else 60,
                penalized_task_seconds=candidate_time))
            for game in range(20) for task in range(5) for seed in range(5)]

    def check(self, pairs, route='time45', coverage=True):
        return confirmed_statistics(pairs, route, coverage_valid=coverage, samples=100)

    def test_truncating_a_60_second_candidate_does_not_prove_actual_45_second_execution(self):
        result = self.check(self.pairs(route='success60'))
        self.assertFalse(result['actual_budgets_valid'])
        self.assertFalse(result['benefit_proven'])

    def test_same_success_and_faster_actual_task_publication_can_pass(self):
        self.assertTrue(self.check(self.pairs())['actual_shorter_task_gate'])

    def test_request_cleanup_can_erase_apparent_game_time_savings(self):
        result = self.check(self.pairs(candidate_time=66))
        self.assertFalse(result['benefit_proven'])
        self.assertGreater(result['penalized_task_time_difference']['mean'], 0)

    def test_early_failure_is_not_a_useful_time_win(self):
        self.assertFalse(self.check(self.pairs(success=False))['benefit_proven'])
        pairs = self.pairs()
        pairs[0]['candidate']['success'] = False
        self.assertFalse(self.check(pairs)['actual_shorter_task_gate'])

    def test_tiny_but_statistically_detectable_time_win_is_not_material(self):
        result = self.check(self.pairs(candidate_time=63))
        self.assertLess(result['penalized_task_time_difference']['game_cluster_95ci'][1], 0)
        self.assertFalse(result['benefit_proven'])

    def test_request_latency_without_different_tasks_cannot_pass(self):
        result = self.check(self.pairs(route='success60', candidate_time=64), route='success60')
        self.assertFalse(result['benefit_proven'])

    def test_more_successes_with_complete_same_budget_pairs_can_pass(self):
        pairs = self.pairs(route='success60', success=False)
        for pair in pairs[::2]:
            pair['candidate']['success'] = True
        result = self.check(pairs, route='success60')
        self.assertTrue(result['success_rate_gate'])
        self.assertFalse(result['actual_shorter_task_gate'])

    def test_incomplete_or_unverified_coverage_cannot_pass(self):
        self.assertFalse(self.check(self.pairs()[:499])['benefit_proven'])
        self.assertFalse(self.check(self.pairs(), coverage=False)['benefit_proven'])

    def test_early_failure_keeps_full_budget_penalty_and_all_publication_overhead(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identity = dict(sources={}, observer_sources={}, engine_fingerprint='engine', model={}, game_library={})
            meta = dict(args=dict(wall_budget_sec=45, action_budget=400),
                capture_io_mode='browser-lock capture only; background durable PNG write; age bound from capture start; mandatory flush',
                runtime=dict(pause_during_inference=False, speed_multiplier=1),
                source_sha256={}, livestar_source_sha256={}, game_library={},
                server_info=dict(engine_fingerprint='engine', model={}))
            summary = dict(status='completed', error=None, success=False, progress=.2,
                journal_flush_seconds=.01, elapsed_seconds=2,
                capture_io_flush_seconds=.01, capture_io_pending_after_flush=0)
            timing = dict(pid=42, total_seconds=6, initialization_seconds=.01)
            for name, value in [('summary.json', summary), ('run_config.json', meta), ('worker_timing.json', timing)]:
                (root/name).write_text(json.dumps(value))
            (root/'calls.jsonl').write_text('')
            row = dict(output=str(root), worker_pid=42, assigned_monotonic=100,
                completion_observed_monotonic=107, worker_status=dict(pid=42, phase='done', returncode=0, monotonic=106.5),
                game='game', task='task', seed=1, gpu=0)
            record = load_record(row, 45, identity)
            self.assertEqual(record['actual_task_seconds'], 7)
            self.assertEqual(record['penalized_task_seconds'], 50)
            del row['completion_observed_monotonic']
            with self.assertRaises(KeyError):
                load_record(row, 45, identity)


if __name__ == '__main__':
    unittest.main()
