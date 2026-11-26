"""CPU/mock coverage of the online prompt projection and independent CLI."""

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import pytest

from evaluate.vllm_eval import eval_histories as histories
from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
from evaluate.vllm_eval.derive_revise import derive_rows, events_of
from evaluate.vllm_eval.score_revise import score_records
from revise import fold
from public_history_session import PublicHistorySession
from streaming_arrival import FrameArrival, ReleasedFrame, ServiceClock
from streaming_config import (StreamingProfile, add_streaming_arguments,
                              apply_pro_preset, streaming_config_from_args)
from streaming_vllm import VLLMArrivalSession
from test_livedraft_scope import Engine, snapshot


CAPTIONS = ["a b c", "a b d", "new fact", "new fact x"]


class TemporalEngine(Engine):
    def __init__(self, captions=CAPTIONS, peaks=(0, 0, 0)):
        super().__init__(captions, peaks)
        self.model_kind = "instruct"
        self.settings = {"engine_fingerprint": "mock"}
        self.server_info = {
            "capabilities": {"temporal_spec_v1": True},
            "model": {"speculative_decoding": {
                "method": "temporal_gpu", "num_speculative_tokens": 4,
                "temporal_lookup": [1, 4]}},
        }
        self.resets = []
        self.cache = SimpleNamespace(clear=lambda reason: self.resets.append(reason))

    def prepare(self, history, question, frames, **kwargs):
        result = super().prepare(history, question, frames, **kwargs)
        result.warmup = question == "Describe briefly. <image>\n"
        # Check actual frame identities/order, including the self-check copy.
        marker_times = re.findall(r"Frame at ([0-9.]+) s", "".join(q for q, _ in history) + question)
        if marker_times:
            assert ["k%d" % int(float(t)) for t in marker_times] == self.requests[-1]["frames"]
        return result

    def generate(self, prompt, max_tokens, temporal_draft_ids=()):
        if prompt.warmup:
            return dict(text="a", token_ids=[1, 99], finish_reason="stop")
        result = super().generate(prompt, max_tokens)
        self.requests[-1]["temporal_draft_ids"] = list(temporal_draft_ids)
        metrics = dict(method="temporal_gpu", source_draft_tokens=len(temporal_draft_ids),
                       num_draft_tokens=4 if temporal_draft_ids else 0,
                       num_accepted_draft_tokens=0)
        result["speculative_decoding"] = metrics
        self.calls[-1]["speculative_decoding"] = metrics
        return result

    def score(self, prompt):
        if prompt.warmup:
            return dict(token_ids=[1], token_nll=[.1], ppl=1.1, cache_fallback=False)
        return super().score(prompt)

    def load_frame(self, path, expected_sha256=None):
        stem = Path(path).stem
        key = "k" + stem[1:] if stem.startswith("f") else stem
        return SimpleNamespace(grid=(2, 2), key=key)

    def reset_cache(self, multimodal=False):
        self.resets.append(multimodal)


def config_args(mode="public", ratio=.1):
    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    args = parser.parse_args(["--backend", "qwen3vl", "--gate-k", "1", "--gate-theta", "1",
                             "--kv", "--no-retrieval", "--max-new-tokens", "64",
                             "--l-max", "1000000000"])
    args.history_mode, args.revision_ratio = mode, ratio
    args.vllm_spec_decode = "temporal"
    apply_pro_preset(args)
    return args, streaming_config_from_args(args)


def arrival(t, n=4):
    return FrameArrival("v", "f%d" % t, "/f%d.jpg" % t, "a" * 64,
                        float(t), float(t), float(t), 0., float(n), 1., 1., t)


def run_session(mode="public", captions=CAPTIONS, peaks=(0, 0, 0), cls=None, ratio=.1):
    args, config = config_args(mode, ratio)
    engine = TemporalEngine(captions, peaks)
    factory = cls or histories.make_session
    session = factory(engine, args, config, ServiceClock("virtual"), task_prompt="TASK\n")
    session.video_id = "v"
    traces = []
    for t in range(len(peaks) + 1):
        session.current_trace = {"frame_id": "f%d" % t}
        fired = session.step_arrival(ReleasedFrame(arrival(t, len(peaks) + 1), float(t)),
                                     engine.load_frame("/f%d.jpg" % t), float(t))
        session.current_trace["fire"] = fired
        traces.append(copy.deepcopy(session.current_trace))
    return session, engine, traces


def test_revision_chain_self_check_and_next_requests_share_public_history():
    session, engine, traces = run_session()
    assert [r["public_line_id"] for r in traces] == [0, 0, 1, 1]
    assert [r["public_revision"] for r in traces] == [False, True, False, True]
    checks = [r for r in engine.requests if r["kind"] == "self_check"]
    assert [[a for _, a in r["history"]] for r in checks] == [
        ["a b c"], ["a b d"], ["a b d", "new fact"], ["a b d", "new fact x"]]
    for kind in ("gate", "generate"):
        requests = [r for r in engine.requests if r["kind"] == kind]
        if kind == "generate":
            requests = requests[1:]
        assert [r["history"] for r in requests] == [r["history"] for r in checks[:-1]]
    # The previous output's raw tokens equal the latest public line; no older
    # overwritten draft is supplied via the temporal_draft_ids side channel.
    generations = [r for r in engine.requests if r["kind"] == "generate"]
    assert generations[2]["temporal_draft_ids"] == engine.tokenizer("a b d").input_ids + [99]
    assert [c.caption for c in session.stm.clips] == CAPTIONS
    assert [f.text for f in session.fires] == CAPTIONS
    assert [a for _, a in session._derive_history()] == ["a b d", "new fact x"]
    assert engine.resets == []


@pytest.mark.parametrize("mode,captions,peaks", [
    ("inference", CAPTIONS, (0, 0, 0)),
    ("public", ["a b c", "new fact", "fresh fact"], (None, 0, None, 0)),
])
def test_original_requests_and_stm_are_identical_without_feedback(mode, captions, peaks):
    actual, actual_engine, _ = run_session(mode, captions, peaks)
    baseline, baseline_engine, _ = run_session(mode, captions, peaks, cls=VLLMArrivalSession)
    assert snapshot(actual, actual_engine) == snapshot(baseline, baseline_engine)
    if mode == "inference":
        assert type(actual) is VLLMArrivalSession


def test_silent_frames_do_not_rearm_and_are_preserved_when_revision_merges_turns():
    session, engine, traces = run_session(captions=["a b c", "a b d"], peaks=(None, 0, None))
    assert [r["fire"] for r in traces] == [True, False, True, False]
    assert "public_line_id" not in traces[1] and "public_line_id" not in traces[3]
    assert sum(r["kind"] == "self_check" for r in engine.requests) == 2
    assert session.gate.reference.t0 == 2
    assert [f.t for c in session.stm.clips for f in c.frames] == [0, 1, 2, 3]
    history = session._derive_history()
    assert len(history) == 1 and history[0][1] == "a b d"
    assert history[0][0].count("<image>") == 4


def test_real_stm_pruning_and_partial_or_whole_chain_eviction():
    session, _, _ = run_session()
    # Exercise the original STM controller: first remove part of line 0,
    # then its last clip. No additional memory becomes available from folding.
    session.stm.l_max = 9
    session._compress()
    assert [c.clip_id for c in session.stm.clips] == [1, 2, 3]
    assert [a for _, a in session._derive_history()] == ["a b d", "new fact x"]
    session.stm.l_max = 4
    session._compress()
    assert [c.clip_id for c in session.stm.clips] == [2, 3]
    assert [a for _, a in session._derive_history()] == ["new fact x"]
    assert session._derive_history()[0][0].count("TASK\n") == 1
    # Peak-End prunes silent frames inside the retained active clip.
    session.stm.add_frame(4, score=10., n_tokens=1)
    session.frame_arrivals[4] = arrival(4, 5)
    session.stm.l_max = 4
    session._compress()
    assert [f.t for c in session.stm.clips for f in c.frames] == [2, 3]
    assert session._derive_history()[0][0].count("<image>") == 2


@pytest.mark.parametrize("ratio", [-.1, 1.1, float("nan"), float("inf")])
def test_bad_ratio_rejected_without_requests(ratio):
    args, config = config_args(ratio=ratio)
    engine = TemporalEngine()
    with pytest.raises(ValueError, match="revision ratio"):
        PublicHistorySession(engine, args, config, ServiceClock("virtual"))
    assert engine.requests == []


def test_empty_generation_does_not_resurrect_previous_public_caption():
    with pytest.raises(ValueError, match="nonempty current caption"):
        run_session(captions=["a b c", ""], peaks=(0,))


def test_gamma_boundary_and_missing_evidence():
    # LCP=2 / four raw candidate tokens (including EOS), so equality revises.
    session, _, _ = run_session(captions=["a b c", "a b d"], peaks=(0,), ratio=.5)
    assert len(session._derive_history()) == 1
    args, config = config_args()
    empty = PublicHistorySession(TemporalEngine(), args, config, ServiceClock("virtual"))
    empty.stm.start_clip().caption = "a"
    with pytest.raises(ValueError, match="verification provenance"):
        empty._arm_reference(0, "a")


def cli_args(out):
    return ["histories", "--out-dir", str(out), "--backend", "qwen3vl",
            "--model-kind", "instruct", "--vllm-spec-decode", "temporal",
            "--gate-k", "1", "--gate-theta", "1", "--clock", "virtual",
            "--frame-manifest", "/unused/frames.jsonl"]


@pytest.mark.parametrize("extra", [
    ["--revision-ratio", "nan"], ["--revision-ratio", "-0.1"],
    ["--history-mode", "unknown"], ["--vllm-spec-decode", "off"],
    ["--gate-k", "0", "--gate-alpha", "1.1"],
    ["--replay-fires", "/unused.jsonl"], ["--backend", "qwen35"],
])
def test_invalid_cli_fails_before_loading_inputs_or_connecting(extra, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid ablation reached I/O")
    monkeypatch.setattr(driver, "build_engine", forbidden)
    monkeypatch.setattr(driver, "load_manifest", forbidden)
    before = driver.VLLMArrivalSession
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path / "unused") + extra)
    with pytest.raises(SystemExit):
        histories.main()
    assert driver.VLLMArrivalSession is before
    assert driver.build_engine is forbidden
    assert not (tmp_path / "unused").exists()


def test_non_lookup_service_rejected_without_generating(monkeypatch):
    engine = TemporalEngine()
    engine.server_info["model"]["speculative_decoding"]["temporal_lookup"] = None
    monkeypatch.setattr(driver, "build_engine", lambda args: engine)
    with histories.history_driver():
        with pytest.raises(ValueError, match="lookup K4"):
            driver.build_engine(SimpleNamespace())
    assert engine.requests == []


@pytest.mark.parametrize("mode", ["inference", "public"])
def test_cli_output_provenance_fold_and_raw_timing(tmp_path, monkeypatch, mode):
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text("".join(json.dumps(asdict(arrival(t))) + "\n" for t in range(4)))
    out = tmp_path / mode
    engine = TemporalEngine()
    monkeypatch.setattr(driver, "build_engine", lambda args: engine)
    original_session = driver.VLLMArrivalSession
    monkeypatch.setattr(sys, "argv", cli_args(out) + [
        "--history-mode", mode, "--frame-manifest", str(manifest)])
    histories.main()
    assert driver.VLLMArrivalSession is original_session
    config = json.loads((out / "run_config.json").read_text())
    assert config["history_ablation"] == histories.history_protocol(
        SimpleNamespace(history_mode=mode, revision_ratio=.1))
    for name in histories.SOURCES:
        assert config["source_sha256"][name] == hashlib.sha256(
            (histories.REPO_ROOT / name).read_bytes()).hexdigest()
    record = json.loads((out / "online_eval_result.jsonl").read_text())
    summary = json.loads((out / "video_summary.jsonl").read_text())
    trace = [json.loads(s) for s in (out / "frame_trace.jsonl").read_text().splitlines()]
    assert len(record["fires"]) == len(record["source_result"]) == 4
    assert summary["public_lines"] == summary["public_revisions"] == 2
    assert summary["revises"] == 0 and summary["lines"] == 4
    assert summary["executor_service_seconds"] > 0
    assert summary["frames"] == 4
    expected = fold(events_of(record), .1)
    derived = derive_rows([record], .1, "final")[0]
    assert [c for _, c in derived["result"]] == [line.text for line in expected]
    assert derived["fires"] == record["fires"]
    gt = {"v": [(float(t), float(t + 1), "event") for t in range(4)]}
    assert score_records([record], gt)["summary"]["n_responses"] == 4
    assert score_records([derived], gt)["summary"]["n_responses"] == 2
    if mode == "public":
        corrupted = copy.deepcopy(trace)
        corrupted[1]["public_line_id"] = 1
        with pytest.raises(ValueError, match="disagrees"):
            histories.annotate_result(record, summary, {"frame_trace.jsonl": corrupted},
                                      SimpleNamespace(history_mode=mode, revision_ratio=.1))
    # Existing output directories are refused before another service connection.
    request_count = len(engine.requests)
    with pytest.raises(FileExistsError):
        histories.main()
    assert len(engine.requests) == request_count
    assert driver.VLLMArrivalSession is original_session


def test_failed_audit_preserves_the_completed_raw_trajectory(tmp_path, monkeypatch):
    manifest = tmp_path / "frames.jsonl"
    manifest.write_text("".join(json.dumps(asdict(arrival(t))) + "\n" for t in range(4)))
    out = tmp_path / "public"
    monkeypatch.setattr(driver, "build_engine", lambda args: TemporalEngine())
    def failed_audit(*args):
        raise ValueError("deliberate audit mismatch")
    monkeypatch.setattr(histories, "annotate_result", failed_audit)
    monkeypatch.setattr(sys, "argv", cli_args(out) + [
        "--history-mode", "public", "--frame-manifest", str(manifest)])
    with pytest.raises(ValueError, match="deliberate audit"):
        histories.main()
    partial = out / "v_history_audit_failed"
    record = json.loads((partial / "online_eval_result.jsonl").read_text())
    assert [f["caption"] for f in record["fires"]] == CAPTIONS
    assert len((partial / "frame_trace.jsonl").read_text().splitlines()) == 4
    assert (out / "failures.jsonl").exists()
    assert not (out / "online_eval_result.jsonl").exists()
