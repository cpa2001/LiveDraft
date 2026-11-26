"""Resident isolation and parallel reporting regression checks, without a GPU."""
import json
from dataclasses import dataclass, field
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "inference"))
from backends.vllm_http import EngineCache, ExperimentLock
from run_harness_rt import parser, run_once
from runtime.realtime_supervisor import RealtimeSupervisor
from runtime.realtime_common import save_json
from analyze_harness_rt import analyze
from run_harness_rt_parallel import make_runs


class ResidentTests(unittest.TestCase):
    def test_second_run_has_fresh_policy_state_and_cleared_caches(self):
        transport = SimpleNamespace(clear_cache=lambda **kwargs: {"success": True})
        engine = SimpleNamespace(server_info={}, calls=["old"], _sent_mm_uuids={"old"})
        engine.cache = EngineCache(transport, on_mm_clear=engine._sent_mm_uuids.clear)
        engine.session_lock = ExperimentLock("gameworld-resident-cpu-test")
        engine.prepare = lambda *args: None
        engine.generate = lambda *args: engine.calls.append("warmup")
        observer_args = SimpleNamespace(memory=[])
        @dataclass
        class Config:
            state: list = field(default_factory=list)
        observer_config = Config()
        captured = []
        class ProbeSupervisor(RealtimeSupervisor):
            async def run(inner):
                self.assertEqual(inner.episode, 0)
                self.assertEqual(inner.agent.step_index, 0)
                self.assertFalse(inner.agent.eval_metrics)
                self.assertFalse(inner.observer_args.memory)
                self.assertFalse(inner.observer_config.state)
                self.assertFalse(engine.calls)
                self.assertFalse(engine._sent_mm_uuids)
                captured.append(inner)
                inner.observer_args.memory.append("caption")
                inner.observer_config.state.append("mutated")
                inner.agent.eval_metrics["progress"] = 1
                engine.calls.append("run")
                engine._sent_mm_uuids.add("frame")
                result = dict(status="completed", error=None, success=False)
                save_json(inner.out / "summary.json", result)
                return result
        response = SimpleNamespace(raise_for_status=lambda: None,
            json=lambda: {"data": [{"id": "gameworld-qwen3vl-8b"}]})
        with tempfile.TemporaryDirectory() as tmp, patch("run_harness_rt.requests.get", return_value=response), \
                patch("run_harness_rt.RealtimeSupervisor", ProbeSupervisor), \
                patch("run_harness_rt.connect_observer", side_effect=AssertionError("Must reuse bundle")):
            for index, config in enumerate(("08_core-ball+08_01", "10_doodle-jump+10_02")):
                args = parser().parse_args(["--config", config+"+qwen3-vl-8b-instruct",
                    "--harness", "livestar-gated", "--seed", "7", "--out-dir", str(Path(tmp)/str(index))])
                self.assertEqual(run_once(args, (engine, observer_args, observer_config)), 0)
                self.assertFalse(engine._sent_mm_uuids)
                self.assertEqual(engine.session_lock._depth, 0)
        self.assertEqual(engine.cache.clears, 8)
        self.assertIsNot(captured[0].agent, captured[1].agent)
        self.assertIsNot(captured[0].env, captured[1].env)
        self.assertIsNot(captured[0].model, captured[1].model)
        self.assertFalse(observer_args.memory)
        self.assertFalse(observer_config.state)

    def test_parallel_analysis_does_not_read_an_active_partial_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "active"
            run.mkdir()
            (run / "evaluations.jsonl").write_text('{"partial":')
            (run / "calls.jsonl").write_text('{"partial":')
            manifest = dict(identity={"protocol": "test"}, fingerprint="test", runs=[dict(
                game="test", task="task", seed=7, harness="gameworld", run_id="active",
                output=str(run), status="running")])
            save_json(root / "manifest.json", manifest)
            report = analyze(root, settled_only=True, quiet=True)
            self.assertEqual(report["completed"], 0)
            self.assertEqual(report["runs"][0]["status"], "running")
            self.assertEqual(report["runs"][0]["calls"], 0)

    def test_pair_groups_keep_the_full_arm_set(self):
        suite = dict(cases=[dict(game="game", task="task1"), dict(game="game", task="task2")],
            seeds=[7, 8], harnesses=["gameworld", "livestar-periodic", "livestar-gated"])
        rows = make_runs(suite)
        self.assertEqual(len(rows), 12)
        for task in ("task1", "task2"):
            for seed in (7, 8):
                group = [r for r in rows if r["task"] == task and r["seed"] == seed]
                self.assertEqual({r["harness"] for r in group}, set(suite["harnesses"]))


if __name__ == "__main__":
    unittest.main()
