"""CPU-only contracts for configuration, packaging and pairing."""

import dataclasses
import json
import pathlib
import tempfile
import unittest

from runtime import experiment_config
from runtime import model_capabilities
from runtime import source_identity
from runtime import service_contract
from tools import campaigns
from tools import result_summary


class ReleaseContracts(unittest.TestCase):
    """Exercise rejected combinations and preserve externally visible behavior."""

    def test_profiles_compile_without_resources(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        for path in (root / "benchmark/profiles").glob("*.json"):
            record = json.loads(path.read_text())
            if record["kind"] != "experiment":
                with self.assertRaises(ValueError):
                    experiment_config.read_config(path)
                continue
            with self.subTest(profile=path.name):
                profile = experiment_config.read_config(path)
                task = campaigns.TaskKey("game", "task", 0)
                resources = experiment_config.ResourcePaths(
                    pathlib.Path("/models"),
                    pathlib.Path("/games"),
                    pathlib.Path("/output"),
                    pathlib.Path("/runtime"),
                )
                args = campaigns.ours_arguments(
                    profile,
                    task,
                    resources,
                    campaigns.WorkerEndpoint(
                        "http://localhost", "model", 18120
                    ),
                )
                self.assertIn(profile.memory, args)
                self.assertIn(str(profile.http_timeout_seconds), args)
                with self.assertRaises(ValueError):
                    dataclasses.replace(profile, runtime="upstream").validate()
                with self.assertRaises(ValueError):
                    dataclasses.replace(profile, theta=float("nan")).validate()

    def test_connected_service_budgets_are_checked(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        profile = experiment_config.read_config(
            root / "benchmark/profiles/qwen3vl32b_fp8_native_recent.json"
        )
        info = {
            "engine_fingerprint": "expected",
            "model": {
                "max_model_len": 16384,
                "gpu_memory_utilization": 0.9,
                "mm_processor_kwargs": {
                    "min_pixels": 65536,
                    "max_pixels": 262144,
                },
            },
            "capabilities": {"top1_gated_generate_v1": True},
        }
        service_contract.validate(info, profile, "expected")
        with self.assertRaises(ValueError):
            service_contract.validate(info, profile, "stale")
        info["model"]["max_model_len"] = 8192
        with self.assertRaises(ValueError):
            service_contract.validate(info, profile, "expected")

    def test_source_identity_without_git(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            identity = source_identity.identify(pathlib.Path(directory))
            self.assertIsNone(identity.git_commit)
            self.assertEqual(identity.version, "0.1.0")

    def test_model_semantics_are_distinct(self) -> None:
        vl = model_capabilities.get_model("qwen3-vl-32b-instruct-fp8")
        chat = model_capabilities.get_model("qwen3.5-9b")
        self.assertNotEqual(vl.wait_output, chat.wait_output)
        self.assertNotEqual(vl.history_layout, chat.history_layout)
        with self.assertRaises(ValueError):
            model_capabilities.get_model("unknown")

    def test_fifo_and_exclusive_lease(self) -> None:
        keys = [campaigns.TaskKey("g", str(i), 0) for i in range(3)]
        pool = campaigns.TaskPool(keys, keys[:1])
        self.assertEqual(
            [pool.claim(), pool.claim(), pool.claim()], [keys[1], keys[2], None]
        )
        cancelled = campaigns.TaskPool(keys)
        cancelled.cancel_pending()
        self.assertIsNone(cancelled.claim())
        with self.assertRaises(ValueError):
            campaigns.TaskPool(keys + keys[:1])
        with tempfile.TemporaryDirectory() as directory:
            lease = pathlib.Path(directory) / "lease.json"
            with campaigns.client_lease(lease, "first"):
                with self.assertRaises(FileExistsError):
                    with campaigns.client_lease(lease, "second"):
                        self.fail("Second owner acquired a live lease")
            self.assertFalse(lease.exists())

    def test_results_include_failures_and_require_pairing(self) -> None:
        rows = [
            dict(
                game="g",
                task=str(i),
                seed=0,
                processed_frames=10,
                summary=dict(
                    success=i == 0,
                    progress=i / 2,
                    elapsed_seconds=5,
                    status="completed",
                ),
            )
            for i in range(2)
        ]
        result = result_summary.paired_summary({"a": rows, "b": rows})
        self.assertEqual(result["a"]["fps"], 2)
        self.assertEqual(result["a"]["n"], 2)
        self.assertEqual(result["a"]["common_success_n"], 1)
        with self.assertRaises(ValueError):
            result_summary.paired_summary({"a": rows, "b": rows[:1]})
        with self.assertRaises(ValueError):
            result_summary.aggregate(rows + rows[:1])


if __name__ == "__main__":
    unittest.main()
