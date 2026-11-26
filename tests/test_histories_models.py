"""CPU/mock end-to-end coverage for both additional histories backends."""
from dataclasses import asdict
import hashlib
import json
import sys

import pytest

from evaluate.vllm_eval import eval_histories_models as models
from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
from test_public_history_session import TemporalEngine, arrival, cli_args


@pytest.mark.parametrize("backend", ["livestar_vllm", "internvl3"])
@pytest.mark.parametrize("mode", ["public", "inference"])
def test_backend_cli_preserves_protocol_and_audits(tmp_path, monkeypatch, backend, mode):
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text("".join(json.dumps(asdict(arrival(t))) + "\n" for t in range(4)))
    out = tmp_path / "result"
    engine = TemporalEngine()
    monkeypatch.setattr(driver, "build_engine", lambda args: engine)
    old_identity = driver.require_vllm_eval_identity
    old_session = driver.VLLMArrivalSession
    monkeypatch.setattr(sys, "argv", cli_args(out) + [
        "--backend", backend, "--history-mode", mode, "--frame-manifest", str(manifest)])
    models.main()
    assert driver.require_vllm_eval_identity is old_identity
    assert driver.VLLMArrivalSession is old_session
    config = json.loads((out / "run_config.json").read_text())
    assert config["args"]["backend"] == backend
    assert config["history_ablation"]["history_mode"] == mode
    assert config["history_ablation"]["memory_accounting"] == "raw_clips"
    source = "evaluate/vllm_eval/eval_histories_models.py"
    assert config["source_sha256"][source] == hashlib.sha256(
        (models.base.REPO_ROOT / source).read_bytes()).hexdigest()
    summary = json.loads((out / "video_summary.jsonl").read_text())
    assert summary["frames"] == 4
    assert summary["public_lines"] == summary["public_revisions"] == 2
    # Shared driver warm-up/reset lifecycle plus one multimodal video reset;
    # the two revisions introduce no additional cache clears.
    assert engine.resets == ["before:eval", True, False, False, True, "after:eval"]


@pytest.mark.parametrize("extra", [
    ["--backend", "qwen3vl"], ["--backend", "qwen35"],
    ["--revision-ratio", "nan"], ["--vllm-spec-decode", "off"],
    ["--gate-k", "0", "--gate-alpha", "1.1"],
])
def test_invalid_backend_protocol_rejected_before_io(tmp_path, monkeypatch, extra):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid histories protocol reached I/O")
    monkeypatch.setattr(driver, "build_engine", forbidden)
    monkeypatch.setattr(driver, "load_manifest", forbidden)
    old = driver.require_vllm_eval_identity
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path / "out") + ["--backend", "internvl3"] + extra)
    with pytest.raises(SystemExit):
        models.main()
    assert driver.require_vllm_eval_identity is old
    assert driver.build_engine is forbidden
    assert not (tmp_path / "out").exists()
