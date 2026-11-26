"""Historical pairing excludes pending cases and runtime mismatches stay explicit."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from runtime.realtime_common import save_json
from compare_harness_rt_native import freeze_reference, compare
from run_harness_rt_four_gpu import stop_saved, idle


class NativeComparisonTests(unittest.TestCase):
    def run_record(self,root,task,success,version,harness='gameworld'):
        out=root/(task+'_'+harness);out.mkdir()
        save_json(out/'summary.json',dict(status='completed',error=None,success=success,progress=float(success),
            elapsed_seconds=60,decisions=1,invalid_actions=0))
        save_json(out/'run_config.json',dict(protocol='fixture',game_library={'commit':'same'},
            args=dict(wall_budget_sec=60,action_budget=400,seed=7,config=f'game+{task}+model'),
            server_info=dict(model={'path':'/models/test','served_name':['ignored']},
                engine_fingerprint=version,runtime={'native_source_sha256':version})))
        return dict(game='game',task=task,seed=7,harness=harness,status='completed',
            output=str(out),run_id=task+'_'+harness)

    def test_partial_pairing_and_runtime_strata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
            native=[self.run_record(old,'a',True,'old'),self.run_record(old,'b',False,'new')]
            save_json(old/'manifest.json',dict(runs=native))
            suite=dict(cases=[dict(game='game',task=t) for t in ('a','b')],seeds=[7],model='model',
                parameters=dict(wall_budget_sec=60,action_budget=400))
            reference=freeze_reference(old,new,suite)
            first=self.run_record(new,'a',False,'new','livestar-stream-action')
            second=self.run_record(new,'b',True,'new','livestar-stream-action');second['status']='pending'
            manifest=dict(identity={'native_reference':reference},runs=[first,second])
            save_json(new/'manifest.json',manifest)
            result=compare(new)
            self.assertEqual(result['paired_completed'],1)
            self.assertEqual(result['all_pairs']['native']['SR'],1)
            self.assertEqual(result['same_native_and_settings']['n'],0)
            second['status']='completed';save_json(new/'manifest.json',manifest)
            result=compare(new)
            self.assertEqual(result['same_native_and_settings']['n'],1)
            self.assertEqual(result['all_pairs']['native']['SR'],.5)
            self.assertEqual(result['all_pairs']['stream']['SR'],.5)
            self.assertEqual(set(result['by_native_source']),{'old','new'})
            with (new/'native_reference.json').open('a') as f:f.write(' ')
            with self.assertRaises(AssertionError):compare(new)

    def test_resource_shutdown_rejects_pid_reuse_and_busy_service(self):
        saved=dict(pid=123,start_ticks='original',members={'123':'original'})
        with patch('run_harness_rt_four_gpu.identity',return_value='replacement'), \
             patch('run_harness_rt_four_gpu.os.kill') as kill:
            with self.assertRaises(AssertionError):stop_saved(saved)
            kill.assert_not_called()
        class Response:
            text='vllm:num_requests_running{model="test"} 1\nvllm:num_requests_waiting{model="test"} 0'
            def raise_for_status(self):pass
        with patch('run_harness_rt_four_gpu.requests.get',return_value=Response()):
            with self.assertRaises(AssertionError):idle('http://test')


if __name__=='__main__':unittest.main()
