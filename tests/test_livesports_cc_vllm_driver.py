"""CC vLLM driver: system prompt template and the semantic run hash."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "inference")]

pytest.importorskip("requests")

from evaluate.livesports_cc import eval_livesports_cc_vllm as D
from evaluate.livesports_cc.protocol import (
    CCEvent,
    build_instructed_cc_prompt,
    prepared_from_event,
    prompt_for_event,
    render_prompt,
)


def _event(preasr="Earlier he scored."):
    return prepared_from_event(CCEvent(
        index=0, key="v_1", video_id="v", event_id=1, video_path="/x.mp4",
        begin=0.0, end=10.0, event_title="Final lap.", preasr_text=preasr))


def _semantics(tmp_path, *extra):
    events = tmp_path / "events.jsonl"
    ids = tmp_path / "ids.txt"
    events.write_text("{}\n")
    ids.write_text("v_1\n")
    args = D.build_parser().parse_args([
        "--events", str(events), "--frame-manifest", "m.jsonl",
        "--event-ids", str(ids), "--out-dir", str(tmp_path / "out"),
        "--backend", "qwen3vl", "--model-kind", "instruct", *extra])
    instruction = D.read_instruction(args)
    config, ac = D.resolve_configs(args)
    return D.run_semantics(args, config, ac, "manifest-hash", instruction)


def test_prompt_for_event_without_instruction_is_the_cc_prompt():
    item = _event()
    prompt, rendered = prompt_for_event(item, None)
    assert (prompt, rendered) == (item.prompt, item.rendered_prompt)


def test_prompt_for_event_with_instruction_keeps_context():
    item = _event()
    prompt, rendered = prompt_for_event(item, "Describe the frame.\n")
    assert prompt == build_instructed_cc_prompt("Describe the frame.", "Final lap.",
                                                "Earlier he scored.")
    assert rendered == render_prompt(prompt)
    assert "Earlier he scored." in rendered and "expert video commentator" not in rendered


def test_task_prompt_file_is_read_and_hashed(tmp_path):
    instr = tmp_path / "syntax.txt"
    instr.write_text("Describe the frame.")
    base = _semantics(tmp_path)
    with_file = _semantics(tmp_path, "--task-prompt-file", str(instr))
    assert base["task_instruction_sha256"] is None
    assert with_file["task_instruction_sha256"] is not None
    assert with_file["prompt_version"] != base["prompt_version"]
    assert with_file["semantic_run_hash"] != base["semantic_run_hash"]


@pytest.mark.parametrize("a, b", [
    (("--gate-k", "0", "--gate-alpha", "1.10"), ("--gate-k", "0", "--gate-alpha", "1.12")),
    (("--gate-theta", "12.6", "--vllm-spec-decode", "off"), ("--gate-theta", "12.6", "--vllm-spec-decode", "temporal")),
    (("--gate-theta", "12.6"), ("--gate-theta", "13.5")),
])
def test_every_operating_knob_changes_the_hash(tmp_path, a, b):
    assert _semantics(tmp_path, *a)["semantic_run_hash"] != _semantics(tmp_path, *b)["semantic_run_hash"]


def test_backend_sources_are_hashed(tmp_path):
    files = _semantics(tmp_path)["source_sha256"]
    assert "inference/backends/qwen3vl_vllm.py" in files
    assert "inference/revise.py" in files
    assert "evaluate/livesports_cc/eval_livesports_cc_vllm.py" in files
