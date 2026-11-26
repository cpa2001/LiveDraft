"""Completed-record caching must preserve reports and expose modified artifacts."""
import ast
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'benchmark/scripts')]
import analyze_harness_rt as current
from run_harness_rt_parallel import audit_completed


class IncrementalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.out = Path(self.temporary.name)
        self.run = self.out / 'fixture'
        self.run.mkdir()
        self.manifest = dict(fingerprint='fixture', identity=dict(protocol='cache-test', suite=dict(parameters=dict(wall_budget_sec=1)),
            sources={}, observer_sources={}, engine_fingerprint='engine'), runs=[dict(run_id='fixture',
            game='fixture', task='fixture', seed=1, harness='gameworld', output=str(self.run), status='completed')])
        self.write('summary.json', dict(status='completed', error=None, success=False, progress=.2, elapsed_seconds=1))
        self.write('run_config.json', dict(args=dict(wall_budget_sec=1, max_evidence_age_sec=2),
            server_info=dict(engine_fingerprint='engine'), source_sha256={}, livestar_source_sha256={},
            runtime=dict(speed_multiplier=1, pause_during_inference=False)))
        self.write_lines('input_events.jsonl', [dict(method=method, args=['a'], kwargs={}, device='keyboard',
            episode_id=0, time=when, evidence_age_seconds=.1) for method, when in [('down', .2), ('up', .3)]])
        self.cache = current.CompletedAnalysisCache()

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, value):
        (self.run / name).write_text(json.dumps(value))

    def write_lines(self, name, values):
        (self.run / name).write_text(''.join(json.dumps(value) + '\n' for value in values))

    def save_manifest(self):
        (self.out / 'manifest.json').write_text(json.dumps(self.manifest))

    def parity(self):
        self.save_manifest()
        # Compare caching against a fresh analysis with the current schema,
        # including newer gate/thinking metrics absent from the old snapshot.
        expected = current.analyze(self.out, settled_only=True, quiet=True)
        actual = current.analyze(self.out, settled_only=True, quiet=True, cache=self.cache)
        self.assertEqual(actual, expected)
        return actual

    def late_input(self, path=None):
        path = path or self.run / 'input_events.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(dict(method='down', args=['a'], kwargs={}, device='keyboard',
                episode_id=0, time=1.1, evidence_age_seconds=.1)) + '\n')

    def test_report_parity_and_completed_record_reuse(self):
        self.parity()
        self.parity()
        self.assertEqual(self.cache.completed_computed, 1)
        self.assertEqual(self.cache.hits, 1)

    def test_default_full_audit_recomputes_after_cached_poll(self):
        self.parity()
        with patch.object(current, 'analyze_record', wraps=current.analyze_record) as analyze_record:
            full = current.analyze(self.out, settled_only=True, quiet=True)
            self.assertEqual(analyze_record.call_count, 1)
        self.assertEqual(full, current.analyze(self.out, settled_only=True, quiet=True))

    def test_new_thinking_artifact_invalidates_completed_cache(self):
        self.parity()
        self.write_lines('thinking_traces.jsonl', [dict(generated_tokens=3)])
        self.assertEqual(self.parity()['runs'][0]['thinking_output_tokens'], 3)
        self.assertEqual(self.cache.completed_computed, 2)

    def test_late_input_not_hidden_by_cache(self):
        self.parity()
        self.late_input()
        self.assertIn('input_after_deadline', self.parity()['runs'][0]['violations'])
        self.assertEqual(self.cache.completed_computed, 2)

    def test_same_size_and_restored_mtime_still_invalidates(self):
        self.parity()
        path = self.run / 'summary.json'
        info = path.stat()
        path.write_text(path.read_text().replace('"progress": 0.2', '"progress": 0.8'))
        self.assertEqual(path.stat().st_size, info.st_size)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertEqual(self.parity()['runs'][0]['progress'], .8)
        self.assertEqual(self.cache.completed_computed, 2)

    def test_created_artifact_is_checked(self):
        self.parity()
        self.write_lines('events.jsonl', [dict(event='episode_invalidated', episode_id=0, time=.1)])
        self.assertIn('old_episode_input', self.parity()['runs'][0]['violations'])

    def test_deleted_artifact_invalidates(self):
        self.parity()
        (self.run / 'input_events.jsonl').unlink()
        self.parity()
        self.assertEqual(self.cache.completed_computed, 2)

    def test_pending_completed_and_regressed_status(self):
        self.manifest['runs'][0]['status'] = 'pending'
        self.assertIsNone(self.parity()['runs'][0]['age_p50'])
        self.manifest['runs'][0]['status'] = 'completed'
        self.parity()
        self.manifest['runs'][0]['status'] = 'pending'
        self.parity()
        self.assertNotIn('fixture', self.cache._entries)

    def test_changed_campaign_identity_invalidates_all(self):
        self.parity()
        self.manifest['fingerprint'] = 'another-campaign'
        self.parity()
        self.assertEqual(self.cache.completed_computed, 2)

    def test_returned_report_cannot_mutate_cache(self):
        value = self.parity()
        value['runs'][0]['violations'].append('invented')
        self.assertNotIn('invented', self.parity()['runs'][0]['violations'])

    def test_duplicate_run_ids_rejected(self):
        self.manifest['runs'].append(copy.deepcopy(self.manifest['runs'][0]))
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            current.analyze(self.out, settled_only=True, quiet=True, cache=self.cache)

    def test_symlink_artifact_rejected(self):
        path = self.run / 'summary.json'
        real = self.run / 'real_summary.json'
        path.rename(real)
        path.symlink_to(real)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Non-regular'):
            current.analyze(self.out, settled_only=True, quiet=True, cache=self.cache)

    def test_completed_artifact_changed_during_parse_rejected(self):
        original = current.analyze_record
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            self.write('summary.json', dict(status='completed', success=False, progress=.8, elapsed_seconds=1))
            return result
        self.save_manifest()
        with patch.object(current, 'analyze_record', side_effect=changed), self.assertRaisesRegex(ValueError, 'changed during'):
            current.analyze(self.out, settled_only=True, quiet=True, cache=self.cache)

    def test_seal_inventory_covers_all_record_file_dependencies(self):
        function = next(n for n in ast.parse(Path(current.__file__).read_text()).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'analyze_record')
        names = set()
        for node in ast.walk(function):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'read'
                    and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)):
                names.add(node.args[0].value)
            if (isinstance(node, ast.BinOp) and isinstance(node.left, ast.Name) and node.left.id == 'root'
                    and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)):
                names.add(node.right.value)
        self.assertEqual(set(current.AUDIT_ARTIFACTS), names)

    def test_cache_cannot_be_used_for_live_partial_artifacts(self):
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'settled-only'):
            current.analyze(self.out, quiet=True, cache=self.cache)

    def test_complete_manager_hook_preserves_outputs(self):
        self.save_manifest()
        expected = audit_completed(self.out, self.manifest, {'engine'})
        filenames = ['analysis.json', 'runs.csv', 'games.csv', 'REPORT.md']
        before = {name: (self.out / name).read_bytes() for name in filenames}
        actual = audit_completed(self.out, self.manifest, {'engine'}, cache=self.cache)
        self.assertEqual(actual, expected)
        self.assertEqual(before, {name: (self.out / name).read_bytes() for name in filenames})

    def reject_manager_change(self, change):
        self.save_manifest()
        audit_completed(self.out, self.manifest, {'engine'}, cache=self.cache)
        path = self.run / 'run_config.json'
        meta = json.loads(path.read_text())
        change(meta)
        path.write_text(json.dumps(meta))
        for cache in (None, self.cache):
            with self.assertRaises(AssertionError):
                audit_completed(self.out, self.manifest, {'engine'}, cache=cache)

    def test_manager_rejects_changed_engine_after_cache_warmup(self):
        self.reject_manager_change(lambda m: m['server_info'].update(engine_fingerprint='wrong'))

    def test_manager_rejects_changed_source_after_cache_warmup(self):
        self.reject_manager_change(lambda m: m['source_sha256'].update(injected='wrong'))

    def test_manager_rejects_game_acceleration_after_cache_warmup(self):
        self.reject_manager_change(lambda m: m['runtime'].update(speed_multiplier=2))

    def test_manager_rejects_late_input_after_cache_warmup(self):
        self.save_manifest()
        audit_completed(self.out, self.manifest, {'engine'}, cache=self.cache)
        self.late_input()
        for cache in (None, self.cache):
            with self.assertRaises(AssertionError):
                audit_completed(self.out, self.manifest, {'engine'}, cache=cache)

    def test_error_record_retains_original_error_count(self):
        self.manifest['runs'][0]['status'] = 'error'
        self.assertEqual(self.parity()['errors'], 1)
        self.assertNotIn('fixture', self.cache._entries)

    def test_same_id_with_different_output_is_not_reused(self):
        self.parity()
        replacement = self.out / 'another-output'
        shutil.copytree(self.run, replacement)
        self.late_input(replacement / 'input_events.jsonl')
        self.manifest['runs'][0]['output'] = str(replacement)
        self.assertIn('input_after_deadline', self.parity()['runs'][0]['violations'])
        self.assertEqual(self.cache.completed_computed, 2)


if __name__ == '__main__':
    unittest.main()
