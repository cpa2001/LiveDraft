"""CPU-only protocol checks, including full fresh-file synthetic pipelines."""
from collections import defaultdict
import copy
from io import BytesIO
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest

from PIL import Image
import yaml

from analyze_task_efficiency import clustered_interval
from catalog import build_runtime_config
from prospective_confirmation import finalize, freeze, interval, study_statistics
from prospective_task_efficiency import (ROOT, audit_development, checked_plan, draft,
    audit_collection,freeze_development, read, sha)
from run_harness_rt import source_identity
from run_harness_rt_parallel import SOURCE_PATTERNS, make_runs


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value)+'\n')


def example_pairs(route='time45'):
    return [dict(game=f'g{g:02}',task=f'{g:02}_{t}',seed=s,
        reference=dict(budget=60,success=t==0,penalized_task_seconds=65),
        candidate=dict(budget=45 if route=='time45' else 60,
            success=t==0 if route=='time45' else True,penalized_task_seconds=49))
        for g in range(20) for t in range(5) for s in range(5)]


class ProspectiveStatisticsTests(unittest.TestCase):
    def test_alpha_point025_matches_predecessor_cluster_intervals(self):
        pairs=example_pairs()
        values=[(i%7)-3 for i in range(500)]
        result=interval(pairs,values,.025,120)
        for field in ('task','game'):
            self.assertEqual(result[field+'_cluster_ci'],clustered_interval(pairs,values,field,120))

    def test_new_alpha_also_changes_interval_confidence(self):
        result=study_statistics(example_pairs(),'time45',.0125,True,samples=120)
        self.assertEqual(result['success_difference']['confidence_level'],.975)
        self.assertTrue(result['actual_shorter_task_gate'])

    def test_actual_equal_budget_success_gain_can_pass(self):
        self.assertTrue(study_statistics(example_pairs('success60'),'success60',.0125,True,120)['benefit_proven'])

    def test_no_time_claim_from_wrong_actual_budget(self):
        pairs=example_pairs()
        pairs[0]['candidate']['budget']=60
        self.assertFalse(study_statistics(pairs,'time45',.0125,True,120)['benefit_proven'])

    def test_full_coverage_and_sample_count_required(self):
        for pairs,coverage in ((example_pairs()[:-1],True),(example_pairs(),False)):
            self.assertFalse(study_statistics(pairs,'time45',.0125,coverage,120)['benefit_proven'])

    def test_zero_success_or_lost_success_cannot_pass_time_route(self):
        for no_success in (True,False):
            pairs=example_pairs()
            for pair in pairs:
                pair['candidate']['success']=False
                if no_success:pair['reference']['success']=False
            self.assertFalse(study_statistics(pairs,'time45',.0125,True,120)['benefit_proven'])

    def test_small_complete_time_saving_is_insufficient(self):
        pairs=example_pairs()
        for pair in pairs:pair['candidate']['penalized_task_seconds']=64
        self.assertFalse(study_statistics(pairs,'time45',.0125,True,120)['benefit_proven'])


class ProspectivePipelineTests(unittest.TestCase):
    """Artificial journals and PNGs exercise real validators, never a game/model."""
    def make_predecessor(self, scratch):
        template=read(ROOT/'results/fast_png_preparation/prospective_design_draft/DESIGN_DRAFT.json')
        identity=copy.deepcopy(read(Path(template['predecessor'])/'manifest.json')['identity'])
        identity['sources']=source_identity(ROOT,SOURCE_PATTERNS)
        identity['orchestration_sources']=source_identity(ROOT,[
            'benchmark/scripts/harness_rt_worker.py','benchmark/scripts/run_harness_rt_parallel.py',
            'benchmark/scripts/analyze_harness_rt.py','benchmark/scripts/summarize_harness_rt_campaign.py',
            'benchmark/scripts/compare_harness_rt_native.py','benchmark/scripts/harness_rt_tuning.py'])
        identity['engine_fingerprint']='SYNTHETIC_ENGINE_NO_MODEL'
        identity['observer_sources']={}
        old_development=scratch/'synthetic_old_development'
        source_suite=yaml.safe_load((ROOT/'results/fast_png_preparation/prospective_design_draft/development_suite_draft.yaml').read_text())
        source_suite['historical_comparison']='SYNTHETIC_NOT_CONSUMED_BY_AUDIT'
        save(old_development/'manifest.json',dict(identity=dict(suite=source_suite)))
        selection=old_development/'task_benefit_selection.json'
        save(selection,dict(synthetic=True))
        predecessor=scratch/'synthetic_predecessor'
        save(predecessor/'manifest.json',dict(identity=identity))
        save(predecessor/'CONFIRMATION_PLAN.json',dict(route='success60',alpha_per_route=.025,
            candidate_parameters=source_suite['parameters'],development_selection=str(selection)))
        save(predecessor/'CONFIRMED_TASK_BENEFIT.json',dict(benefit_proven=False))
        save(predecessor/'CONFIRMATION_AUDIT.json',dict(passed=True,runs=1000,
            confirmed_result_sha256=sha(predecessor/'CONFIRMED_TASK_BENEFIT.json')))
        save(predecessor/'resource_status.json',dict(phase='restored',restored_engine_fingerprint='SYNTHETIC_RESTORE'))
        save(predecessor/'resource_restore_config.json',dict(original_server_info=dict(engine_fingerprint='SYNTHETIC_RESTORE')))
        return predecessor,identity

    def populate(self, out, base_identity, route):
        suite=yaml.safe_load((out/'suite_plan.yaml').read_text())
        shutil.copyfile(out/'suite_plan.yaml',out/'suite_used.yaml')
        identity=copy.deepcopy(base_identity)
        identity.update(suite=suite,execution='resident_per_gpu_v1')
        sources={**identity['sources'],**identity['orchestration_sources']}
        for name in sources:
            target=out/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)
        save(out/'source_snapshot_manifest.json',sources)
        rows=make_runs(suite)
        counts=defaultdict(int)
        cases={c['task']:i for i,c in enumerate(suite['cases'])}
        images={}
        for row in rows:
            ci=cases[row['task']]
            si=suite['seeds'].index(row['seed'])
            gpu=(ci*len(suite['seeds'])+si)%4
            counts[gpu]+=1
            index=counts[gpu]
            params={**suite['parameters'],**row['parameters']}
            budget=params['wall_budget_sec']
            native=row['harness']=='gameworld'
            success=ci%4==0 if native or route=='time45' else row['profile']=='png60'
            elapsed=(40 if native else 30) if success else budget
            initialization=58 if index==1 else .01
            observed=elapsed+5+initialization
            assigned=1000+gpu*100000+index*200
            run=out/'runs'/row['run_id']
            config=f"{row['game']}+{row['task']}+{suite['model']}"
            params.update(seed=row['seed'],harness=row['harness'],config=config,out_dir=str(run))
            save(run/'run_config.json',dict(args=params,runtime=dict(pause_during_inference=False,speed_multiplier=1),
                source_sha256=identity['sources'],livestar_source_sha256=identity['observer_sources'],
                game_library=identity['game_library'],journal_mode='asynchronous SYNTHETIC fixture',
                capture_png_encoding=params['png_encoding'],
                capture_io_mode='browser-lock capture only; background durable PNG write; age bound from capture start; mandatory flush',
                server_info=dict(engine_fingerprint=identity['engine_fingerprint'],model=identity['model'])))
            save(run/'summary.json',dict(status='completed',error=None,success=success,progress=1 if success else .2,
                journal_flush_seconds=.001,elapsed_seconds=elapsed,capture_io_flush_seconds=.001,capture_io_pending_after_flush=0))
            save(run/'worker_timing.json',dict(pid=500+gpu,job_index=index,initialization_seconds=initialization,
                total_seconds=observed-1,resident_bundle_reused=index>1))
            save(run/'calls.jsonl',dict(start=.1,ready=.3,error=None,stage='action_generate',
                role='controller' if not native else 'actor'))
            if config not in images:
                cfg=build_runtime_config(config)
                buffer=BytesIO()
                Image.new('RGB',(cfg.width,cfg.height),(8,16,32)).save(buffer,format='PNG')
                images[config]=buffer.getvalue()
            frame=run/'frames/000000.png'
            frame.parent.mkdir()
            frame.write_bytes(images[config])
            save(run/'captures.jsonl',dict(path=str(frame),sha256=sha(frame),frame_index=0,
                role='actor' if native else 'controller',capture_start_mono=.01,capture_end_mono=.02,
                evidence_source_time=.01,release_time=.03))
            row.update(status='completed',output=str(run),gpu=gpu,worker_pid=500+gpu,
                assigned_monotonic=assigned,completion_observed_monotonic=assigned+observed,
                worker_status=dict(job=row['run_id'],pid=500+gpu,phase='done',returncode=0,monotonic=assigned+observed-.2))
        save(out/'manifest.json',dict(identity=identity,runs=rows,synthetic=True,
            fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()))
        save(out/'managed_status.json',dict(phase='completed',started=time.time(),completed=len(rows),cleanup_complete=time.time(),errors=0))
        save(out/'resource_status.json',dict(phase='restored',restored_engine_fingerprint='SYNTHETIC_RESTORE'))

    def test_both_full_prospective_routes_and_corruption_rejection(self):
        for route in ('success60','time45'):
            with self.subTest(route=route),tempfile.TemporaryDirectory(prefix='synthetic-prospective-') as folder:
                scratch=Path(folder)
                predecessor,identity=self.make_predecessor(scratch)
                design_folder=scratch/'design'
                draft(predecessor,design_folder)
                development=scratch/'development'
                freeze_development(design_folder,development)
                self.populate(development,identity,route)
                if route=='success60':
                    row=read(development/'manifest.json')['runs'][0]
                    run=Path(row['output'])
                    frame=run/'frames/000000.png'
                    original=frame.read_bytes()
                    frame.write_bytes(original+b'corrupted')
                    with self.assertRaises(AssertionError):audit_collection(development,84)
                    frame.write_bytes(original)
                    meta=read(run/'run_config.json')
                    altered=copy.deepcopy(meta)
                    altered['capture_png_encoding']='wrong'
                    save(run/'run_config.json',altered)
                    with self.assertRaises(AssertionError):audit_collection(development,84)
                    save(run/'run_config.json',meta)
                    timing=read(run/'worker_timing.json')
                    save(run/'worker_timing.json',dict(timing,job_index=9999))
                    with self.assertRaises(AssertionError):audit_collection(development,84)
                    save(run/'worker_timing.json',timing)
                selection=audit_development(development)
                self.assertEqual(selection['primary_route'],route)
                self.assertEqual(selection['collection_audit']['released_png_files_hash_and_crc_verified'],84)
                confirmation=scratch/'confirmation'
                plan=freeze(development,confirmation)
                self.assertEqual(plan['alpha'],.0125)
                self.populate(confirmation,identity,route)
                result=finalize(confirmation)
                self.assertTrue(result['benefit_proven'])
                self.assertEqual(result['collection_audit']['fresh_jobs'],1000)
                self.assertEqual(result['collection_audit']['released_png_files_hash_and_crc_verified'],1000)
                self.assertTrue(read(confirmation/'PROSPECTIVE_CONFIRMATION_AUDIT.json')['passed'])
                resources=read(confirmation/'resource_status.json')
                save(confirmation/'resource_status.json',dict(resources,restored_engine_fingerprint='wrong'))
                with self.assertRaises(AssertionError):checked_plan(confirmation,'PROSPECTIVE_CONFIRMATION_PLAN.json')
                save(confirmation/'resource_status.json',resources)
                # A changed runtime snapshot must invalidate even a completed campaign.
                name=next(iter(plan['pipeline_sha256']))
                with (confirmation/'frozen_pipeline'/name).open('a') as stream:stream.write('\n# corrupt\n')
                with self.assertRaises(AssertionError):checked_plan(confirmation,'PROSPECTIVE_CONFIRMATION_PLAN.json')

    def test_activation_requires_completed_negative_predecessor_and_exact_restore(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-prospective-gates-') as folder:
            scratch=Path(folder)
            predecessor,_=self.make_predecessor(scratch)
            design=scratch/'design'
            draft(predecessor,design)
            for patch in (dict(phase='restoring',restored_engine_fingerprint='SYNTHETIC_RESTORE'),
                          dict(phase='restored',restored_engine_fingerprint='wrong')):
                save(predecessor/'resource_status.json',patch)
                with self.assertRaises(AssertionError):freeze_development(design,scratch/'never-launched')
            save(predecessor/'resource_status.json',dict(phase='restored',restored_engine_fingerprint='SYNTHETIC_RESTORE'))
            save(predecessor/'CONFIRMED_TASK_BENEFIT.json',dict(benefit_proven=True))
            with self.assertRaises(AssertionError):freeze_development(design,scratch/'never-launched')

    def test_launch_command_uses_new_tree_and_only_current_restored_occupants(self):
        from launch_prospective_task_efficiency import build_command
        with tempfile.TemporaryDirectory(prefix='synthetic-command-') as folder:
            previous=Path(folder)
            command=['old-python','old-wrapper','--out','old','--gpu0-pid','1','--burn-parent','2',
                '--','--suite','old-suite','--preflight','old-flight','--snapshot-manifest','pinned']
            save(previous/'preparation.json',dict(command=command))
            out=previous/'new'
            result=build_command(previous,dict(restored_pids=dict(gpu0=11,burn=22)),out,previous/'flight')
            self.assertEqual(result[1],str(ROOT/'benchmark/scripts/run_harness_rt_four_gpu.py'))
            self.assertEqual(result[result.index('--gpu0-pid')+1],'11')
            self.assertEqual(result[result.index('--burn-parent')+1],'22')
            self.assertEqual(result[result.index('--snapshot-manifest')+1],'pinned')


if __name__=='__main__':
    unittest.main()
