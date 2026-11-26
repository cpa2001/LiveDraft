"""Regression checks for delayed local servers and interrupted resident campaigns."""
from collections import deque
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from env.game_launcher import GameLauncher
from runtime.realtime_common import save_json
from run_harness_rt_parallel import (
    STARTUP_SOURCE_MIGRATIONS, import_completed, native_source_transition, settle_active, take_group,
    wait_for_authorized_gpu_occupants,
    assert_import_scope, match_reference_gpus,
)
from analyze_harness_rt import unreleased_by_episode
from run_harness_rt_four_gpu import verify_restore_source, wait_for_gpu_release


class RecoveryTests(unittest.TestCase):
    def test_fresh_rerun_matches_reference_gpu_without_importing_outcome(self):
        row = dict(game='a',task='a1',seed=7,harness='new',status='pending')
        prior = dict(row,harness='old',status='completed',gpu=2,success=True,output='/old')
        match_reference_gpus([row], [prior], [0,1,2,3])
        self.assertEqual(row['status'], 'pending')
        self.assertNotIn('output', row)
        groups = deque([deque([row])])
        self.assertFalse(take_group(groups, 0))
        self.assertIs(take_group(groups, 2)[0], row)

    def test_gpu_matching_rejects_missing_ambiguous_or_unavailable_reference(self):
        row = dict(game='a',task='a1',seed=7,status='pending')
        prior = dict(row,status='completed',gpu=2)
        for references, gpus in [([], [2]), ([prior,dict(prior,gpu=3)], [2,3]), ([prior], [0,1])]:
            with self.subTest(references=references,gpus=gpus), self.assertRaises(AssertionError):
                match_reference_gpus([dict(row)], references, gpus)

    def test_scope_restriction_preserves_thresholds_seeds_and_budgets(self):
        old=dict(cases=[dict(game='a',task='a1'),dict(game='b',task='b1')],seeds=[7,17],
            parameters=dict(actor_max_tokens=2048),profiles={'theta05':dict(gate_theta=.5)})
        new={**old,'cases':old['cases'][:1]}
        assert_import_scope(old,new)
        for changed in [dict(seeds=[7]),dict(parameters=dict(actor_max_tokens=160)),
                        dict(profiles={'theta05':dict(gate_theta=1)}),dict(cases=[dict(game='c',task='c1')])]:
            with self.subTest(changed=changed),self.assertRaises(AssertionError):
                assert_import_scope(old,{**new,**changed})

    def test_startup_can_wait_for_a_transient_gpu_occupant(self):
        with patch('run_harness_rt_parallel.subprocess.check_output', side_effect=['GPU0, 807264\n', '']), \
                patch('run_harness_rt_parallel.time.sleep'):
            self.assertEqual(wait_for_authorized_gpu_occupants({'GPU0':set()}), '')

    def test_startup_still_rejects_persistent_unrelated_gpu_work(self):
        with patch('run_harness_rt_parallel.subprocess.check_output', return_value='GPU0, 807264\n'), \
                patch('run_harness_rt_parallel.time.monotonic', side_effect=[0, 31]), \
                patch('run_harness_rt_parallel.os.kill') as kill:
            with self.assertRaisesRegex(AssertionError, 'persistent unrelated'):
                wait_for_authorized_gpu_occupants({'GPU0':set()})
            kill.assert_not_called()

    def test_transient_cuda_probe_can_exit_before_restore(self):
        with patch('run_harness_rt_four_gpu.subprocess.check_output', side_effect=['500506\n', '']), \
                patch('run_harness_rt_four_gpu.time.sleep') as sleep:
            wait_for_gpu_release(set())
            sleep.assert_called_once()

    def test_persistent_unknown_gpu_occupant_still_blocks_restore(self):
        with patch('run_harness_rt_four_gpu.subprocess.check_output', return_value='500506\n'), \
                patch('run_harness_rt_four_gpu.time.monotonic', side_effect=[0, 31]), \
                patch('run_harness_rt_four_gpu.os.kill') as kill:
            with self.assertRaisesRegex(AssertionError, 'restoration deferred'):
                wait_for_gpu_release(set())
            kill.assert_not_called()

    def test_restore_rejects_missing_or_modified_runtime_before_borrowing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'vllm';source.mkdir()
            (source/'__init__.py').write_text('original runtime')
            saved=dict(env=dict(PYTHONPATH=str(root)))
            expected=hashlib.sha256(b'original runtime').hexdigest()
            info=dict(runtime=dict(vllm_source=str(source),native_source_files=['__init__.py'],native_source_sha256=expected))
            self.assertEqual(verify_restore_source(saved,info)['native_source_sha256'],expected)
            (source/'__init__.py').write_text('different runtime')
            with self.assertRaisesRegex(AssertionError,'source changed'):
                verify_restore_source(saved,info)
            (source/'__init__.py').unlink()
            with self.assertRaisesRegex(AssertionError,'PYTHONPATH'):
                verify_restore_source(saved,info)

    def test_new_episode_release_does_not_hide_old_episode_held_key(self):
        events=[dict(episode_id=episode,device='keyboard',method=method,args=['ArrowLeft'],kwargs={})
                for episode,method in [(0,'down'),(1,'down'),(1,'up')]]
        self.assertEqual(unreleased_by_episode(events),[(0,'keyboard','ArrowLeft')])

    def launcher(self, root):
        game = root / "game"
        game.mkdir()
        (game / "index.html").write_text("ready")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        return GameLauncher("game", port=port, base_dir=root)

    def test_delayed_child_is_serving_before_start_returns(self):
        real_popen = subprocess.Popen
        children = []
        def delayed(argv, **kwargs):
            code = "import sys,time,runpy; time.sleep(.35); sys.argv=sys.argv[1:]; runpy.run_module('http.server',run_name='__main__')"
            child = real_popen([sys.executable, "-c", code, *argv[2:]], **kwargs)
            children.append(child)
            return child
        with tempfile.TemporaryDirectory() as tmp:
            launcher = self.launcher(Path(tmp))
            try:
                with patch("env.game_launcher.subprocess.Popen", side_effect=delayed):
                    url = launcher.start()
                from urllib.request import urlopen
                with urlopen(url, timeout=1) as response:
                    self.assertEqual(response.read(), b"ready")
            finally:
                launcher.stop()
        self.assertIsNotNone(children[0].poll())

    def test_startup_timeout_stops_owned_child(self):
        real_popen = subprocess.Popen
        children = []
        def stalled(argv, **kwargs):
            child = real_popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
            children.append(child)
            return child
        with tempfile.TemporaryDirectory() as tmp:
            launcher = self.launcher(Path(tmp))
            launcher.STARTUP_TIMEOUT_SECONDS = .15
            with patch("env.game_launcher.subprocess.Popen", side_effect=stalled):
                with self.assertRaises(TimeoutError):
                    launcher.start()
            self.assertIsNone(launcher.process)
        self.assertIsNotNone(children[0].poll())

    def test_final_status_retains_error_and_late_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for phase, outcome in (("error", "error"), ("done", "completed")):
                row = dict(run_id="run", output=str(root), status="running")
                slot = dict(active=row, control=root)
                save_json(root / "summary.json", dict(status=outcome, error="connection refused" if phase == "error" else None))
                save_json(root / "status.json", dict(job="run", phase=phase))
                self.assertTrue(settle_active(slot))
                self.assertEqual(row["status"], outcome)
                self.assertIsNone(slot["active"])
                if phase == "error":
                    self.assertEqual(row["error"], "connection refused")

    def test_import_recovers_done_worker_and_rejects_unreviewed_source_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            source, (before, after) = next(iter(STARTUP_SOURCE_MIGRATIONS.items()))
            identity = dict(suite={}, sources={source: after}, observer_sources={}, game_library={})
            save_json(root / "manifest.json", dict(identity={"suite": {}}, runs=[dict(
                run_id="run", output=str(run), status="running", gpu=3, execution_mode="resident")]))
            (root / "worker_gpu3").mkdir()
            save_json(root / "worker_gpu3/status.json", dict(job="run", phase="done", returncode=0))
            save_json(run / "summary.json", dict(status="completed", success=False))
            save_json(run / "worker_timing.json", dict(job_index=2))
            meta = dict(source_sha256={source: before}, livestar_source_sha256={}, game_library={},
                server_info={"engine_fingerprint": "same"})
            save_json(run / "run_config.json", meta)
            rows = [dict(run_id="run", status="pending")]
            audits = import_completed(rows, root, identity)
            self.assertEqual(rows[0]["status"], "completed")
            self.assertEqual(rows[0]["execution_mode"], "resident")
            self.assertTrue(audits[0]["recovered_after_manager_exit"])
            meta["source_sha256"]["runtime/realtime_supervisor.py"] = "unexpected"
            save_json(run / "run_config.json", meta)
            with self.assertRaises(AssertionError):
                import_completed([dict(run_id="run")], root, identity)

    def test_resume_keeps_partial_group_on_original_gpu(self):
        pinned = deque([dict(run_id="pinned", resume_gpu=3)])
        free = deque([dict(run_id="free")])
        groups = deque([pinned, free])
        self.assertIs(take_group(groups, 1), free)
        self.assertFalse(take_group(groups, 2))
        self.assertIs(take_group(groups, 3), pinned)
        self.assertFalse(groups)

    def test_authorized_native_change_still_rejects_model_setting_changes(self):
        old = dict(engine_fingerprint="old", server_instance_id="one", model={"temperature": 0},
            runtime=dict(native_source_sha256="old-source", vllm_source="shared"))
        new = dict(engine_fingerprint="new", server_instance_id="two", model={"temperature": 0},
            runtime=dict(native_source_sha256="new-source", vllm_source="snapshot"))
        self.assertEqual(native_source_transition(old, new)["current_engine"], "new")
        new["model"]["temperature"] = .7
        with self.assertRaises(AssertionError):
            native_source_transition(old, new)


if __name__ == "__main__":
    unittest.main()
