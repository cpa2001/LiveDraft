"""Invalid preparations must fail before borrowing GPUs or replacing live work."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from launch_task_efficiency_confirmation import main


class ConfirmationLaunchTests(unittest.TestCase):
    def fixture(self, root):
        development=root/'development'
        out=root/'confirmation'
        development.mkdir();out.mkdir()
        def save(path,value): path.write_text(json.dumps(value))
        save(development/'development_final_audit.json',dict(passed=True))
        save(development/'task_benefit_selection.json',dict(development_task_benefit_observed=True))
        save(development/'resource_status.json',dict(phase='restored'))
        save(development/'confirmation_schema_probe.json',dict(passed=True))
        (out/'suite_plan.yaml').write_text('synthetic suite\n')
        digest=hashlib.sha256((out/'suite_plan.yaml').read_bytes()).hexdigest()
        save(out/'CONFIRMATION_PLAN.json',dict(suite_sha256=digest,runs=1000,paired_tasks=500))
        save(out/'preflight.json',dict(errors=0,passed_tasks=100,suite_sha256=digest))
        (out/'tests.log').write_text('\nOK\nExpected 70 meaningful CPU checks, actual 70\n')
        save(out/'preparation.json',dict(selected_development_out=str(development),
            resource_prior_out=str(development),preflight_path=str(out/'preflight.json'),
            combined_tests_log=str(out/'tests.log')))
        return development,out,save

    def test_unpromising_candidate_cannot_borrow_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            dev,out,save=self.fixture(Path(directory))
            save(dev/'task_benefit_selection.json',dict(development_task_benefit_observed=False))
            with patch('launch_task_efficiency_confirmation.subprocess.Popen') as start:
                with self.assertRaises(AssertionError): main(out)
                start.assert_not_called()

    def test_changed_suite_after_preflight_cannot_borrow_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            _,out,_=self.fixture(Path(directory))
            (out/'suite_plan.yaml').write_text('changed\n')
            with patch('launch_task_efficiency_confirmation.subprocess.Popen') as start:
                with self.assertRaises(AssertionError): main(out)
                start.assert_not_called()

    def test_existing_campaign_cannot_be_restarted(self):
        with tempfile.TemporaryDirectory() as directory:
            _,out,save=self.fixture(Path(directory))
            save(out/'manifest.json',dict(runs=[]))
            with patch('launch_task_efficiency_confirmation.subprocess.Popen') as start:
                with self.assertRaises(AssertionError): main(out)
                start.assert_not_called()


if __name__=='__main__':
    unittest.main()
