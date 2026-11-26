"""An alias path must not silently change the predeclared model service."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from launch_prospective_task_efficiency import build_command, wrapper_environment
from prospective_task_efficiency import ROOT, pipeline_pins
from run_harness_rt_parallel import assert_expected_service


class ProspectiveEngineIdentityTests(unittest.TestCase):
    def test_matching_expected_identity_passes(self):
        assert_expected_service(dict(engine_fingerprint='a'*64),'a'*64)

    def test_wrong_identity_and_invalid_digest_fail(self):
        with self.assertRaises(AssertionError):
            assert_expected_service(dict(engine_fingerprint='b'*64),'a'*64)
        with self.assertRaises(ValueError):
            assert_expected_service(dict(engine_fingerprint='a'*64),'not-a-digest')

    def test_unpinned_legacy_launch_retains_its_previous_behavior(self):
        assert_expected_service(dict(engine_fingerprint='legacy'),None)

    def test_guard_runs_before_any_evaluator_launch(self):
        tree=ast.parse((ROOT/'benchmark/scripts/run_harness_rt_parallel.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        guard=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
            and n.func.id=='assert_expected_service']
        worker=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr=='Popen' and any(isinstance(c,ast.Constant) and isinstance(c.value,str)
                and c.value.endswith('harness_rt_worker.py') for c in ast.walk(n))]
        self.assertEqual(len(guard),1)
        self.assertEqual(len(worker),1)
        self.assertLess(guard[0].lineno,worker[0].lineno)

    def test_launch_environment_overrides_inherited_alias_with_exact_literal(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'old').mkdir()
            (root/'model').mkdir()
            literal=str(root/'old/../model')
            with patch.dict(os.environ,dict(MODEL_PATH='wrong',PROBE_PUBLIC_VALUE='preserved'),clear=True):
                env=wrapper_environment(dict(model_settings=dict(path=literal)))
            self.assertEqual(env['MODEL_PATH'],literal)
            self.assertEqual(env['PROBE_PUBLIC_VALUE'],'preserved')

    def test_missing_model_directory_fails_before_wrapper_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(AssertionError):
                wrapper_environment(dict(model_settings=dict(path=str(Path(folder)/'missing'))))

    def test_expected_identity_is_added_or_replaced_exactly_once(self):
        with tempfile.TemporaryDirectory() as folder:
            previous=Path(folder)
            command=['python','wrapper','--out','old','--gpu0-pid','1','--burn-parent','2',
                '--','--suite','suite','--preflight','flight']
            for prior in (command,command+['--expected-engine-fingerprint','b'*64]):
                (previous/'preparation.json').write_text(json.dumps(dict(command=prior)))
                actual=build_command(previous,dict(restored_pids=dict(gpu0=11,burn=22)),
                    previous/'new',previous/'flight','a'*64)
                self.assertEqual(actual.count('--expected-engine-fingerprint'),1)
                self.assertEqual(actual[actual.index('--expected-engine-fingerprint')+1],'a'*64)

    def test_actual_service_shell_is_part_of_the_pipeline_freeze(self):
        self.assertIn('benchmark/scripts/serve_harness_rt.sh',pipeline_pins())


if __name__=='__main__':
    unittest.main()
