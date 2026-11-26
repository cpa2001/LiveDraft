"""Check that an external budget cannot credit a late native success."""
from datetime import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark.scripts.run_gameworld_original import summarize
from benchmark.scripts.upstream_vllm_baseline import upstream_deployment, clear_upstream_cache


class OriginalScoringTests(unittest.TestCase):
    def score(self, records, budget=60):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'agent_0').mkdir()
            (root/'agent_0/interactions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            return summarize(root,dict(started_wall=1000,started_mono=0,wall_budget_sec=budget,deadline_reached=bool(budget)))

    def row(self,seconds,status,progress):
        return dict(task_evaluation=dict(timestamp=datetime.fromtimestamp(1000+seconds).isoformat(),
            task_status=status,progress=progress),output=dict(action_validity=dict(is_valid=True),executed_action={'action':'wait'}))

    def test_post_deadline_success_cannot_replace_accepted_progress(self):
        result=self.score([self.row(59,'unknown',.4),self.row(60.01,'success',1)])
        self.assertFalse(result['success']);self.assertEqual(result['progress'],.4)
        self.assertEqual(result['late_evaluations_excluded'],1)
        self.assertEqual(result['elapsed_seconds'],60)

    def test_success_time_excludes_browser_cleanup(self):
        result=self.score([self.row(12.5,'success',1)])
        self.assertTrue(result['success']);self.assertEqual(result['elapsed_seconds'],12.5)

    def test_unfinished_interaction_does_not_fabricate_evaluation(self):
        result=self.score([dict(task_evaluation=None)])
        self.assertFalse(result['success']);self.assertEqual(result['progress'],0)
        self.assertEqual(result['decisions'],0);self.assertEqual(result['unfinished_interactions'],1)

    def test_step_budget_preserves_all_400_evaluations_after_60_seconds(self):
        records=[self.row(2*(step+1),'unknown',.4) for step in range(400)]
        records[-1]['task_evaluation'].update(should_stop=True,stop_reason='max_steps_exhausted')
        result=self.score(records,budget=0)
        self.assertEqual(result['decisions'],400)
        self.assertEqual(result['elapsed_seconds'],800)
        self.assertEqual(result['stop_reason'],'max_steps_exhausted')
        self.assertEqual(result['late_evaluations_excluded'],0)

    def test_step_budget_accepts_early_success_after_60_seconds(self):
        result=self.score([self.row(180,'success',1)],budget=0)
        self.assertTrue(result['success'])
        self.assertEqual(result['elapsed_seconds'],180)


class UpstreamDeploymentTests(unittest.TestCase):
    def test_plain_baseline_cannot_inherit_custom_runtime_or_plugins(self):
        profile=dict(vllm_root='/clean/upstream', environment_prefix='/deps',
            python='/clean/upstream/.venv/bin/python',model_path='/models/qwen',
            served_model='qwen',args=['--max-num-seqs','1'])
        with patch.dict('os.environ', {'PYTHONPATH':'/patched/runtime',
                'VLLM_PLUGINS':'livestar_api','VLLM_BATCH_INVARIANT':'1',
                'TEMPORAL_LOOKUP':'2,4'}):
            command,env=upstream_deployment(profile,2,19022)
        self.assertEqual(env['PYTHONPATH'],'/clean/upstream')
        self.assertEqual(env['VLLM_PLUGINS'],'')
        self.assertNotIn('VLLM_BATCH_INVARIANT',env)
        self.assertNotIn('TEMPORAL_LOOKUP',env)
        self.assertEqual(command[1:4],['-m','vllm.entrypoints.cli.main','serve'])

    def test_cache_clear_uses_official_endpoints_and_checks_prefix_result(self):
        class Response:
            status_code=200
            def raise_for_status(self):pass
            def json(self):return {'success':True}
        with patch('benchmark.scripts.upstream_vllm_baseline.requests.post',return_value=Response()) as post:
            result=clear_upstream_cache('http://local','episode')
        self.assertTrue(result['success'])
        self.assertEqual([c.args[0] for c in post.call_args_list],[
            'http://local/reset_prefix_cache','http://local/reset_mm_cache','http://local/reset_encoder_cache'])


if __name__=='__main__':unittest.main()
