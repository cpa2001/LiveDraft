"""Validate the standalone Native boundary without constructing a game."""

import importlib.util
import json
import os
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "release_native_worker", ROOT / "integrations/native/worker.py"
)
WORKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(WORKER)


class NativeBoundaryTests(unittest.TestCase):
    """Reject patched runtimes and mismatched image budgets."""

    def test_all_native_profiles_are_isolated(self) -> None:
        for path in (ROOT / "benchmark/profiles").glob("*native*.json"):
            document = json.loads(path.read_text(encoding="utf-8"))
            if document["kind"] == "native_baseline":
                self.assertEqual(
                    WORKER.load_profile(path)["runtime"], "upstream"
                )

    def test_native_registry_checks_process_and_image_budget(self) -> None:
        profile = WORKER.load_profile(
            ROOT / "benchmark/profiles/qwen3vl32b_fp8_native.json"
        )
        profile["image_budget"] = {"max_pixels": 262144}
        stat = pathlib.Path(f"/proc/{os.getpid()}/stat").read_text()
        ticks = stat[stat.rfind(")") + 2 :].split()[19]
        registry = {
            "runtime": "upstream",
            "state": "ready",
            "model_id": profile["model_id"],
            "clean_upstream": True,
            "plugins": [],
            "upstream_commit": "test-identity",
            "image_budget": profile["image_budget"],
            "services": [
                {
                    "endpoint": "http://unused.invalid",
                    "pid": os.getpid(),
                    "start_ticks": ticks,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "registry.json"
            path.write_text(json.dumps(registry))
            WORKER.verify_service(path, "http://unused.invalid", profile)
            registry["runtime"] = "livedraft"
            path.write_text(json.dumps(registry))
            with self.assertRaises(ValueError):
                WORKER.verify_service(path, "http://unused.invalid", profile)
            registry["runtime"] = "upstream"
            registry["image_budget"] = {"max_pixels": 16777216}
            path.write_text(json.dumps(registry))
            with self.assertRaises(ValueError):
                WORKER.verify_service(path, "http://unused.invalid", profile)


if __name__ == "__main__":
    unittest.main()
