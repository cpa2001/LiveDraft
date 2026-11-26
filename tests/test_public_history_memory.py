"""Memory-pressure and CLI regressions for public-caption accounting."""
import copy
from dataclasses import asdict, replace
import hashlib
import json
import sys

import pytest

from evaluate.vllm_eval import eval_histories_public_budget as budget
from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
from public_history_memory import PublicBudgetHistorySession, PublicCaptionMemory
from public_history_session import PublicHistorySession
from streaming_arrival import ReleasedFrame, ServiceClock
from streaming_vllm import VLLMArrivalSession
from test_livedraft_scope import snapshot
from test_public_history_session import (TemporalEngine, arrival, cli_args,
                                         config_args, run_session)
from tshm import ShortTermMemory


def memory(l_max=100):
    mapping = {}
    stm = PublicCaptionMemory(l_max, mapping)
    for line_id, caption_tokens in [(0, 5), (0, 7), (1, 11), (1, 13)]:
        clip = stm.start_clip()
        mapping[clip.clip_id] = line_id
        stm.add_frame(clip.clip_id, score=0, n_tokens=1)
        stm.finalize_clip("draft%d" % clip.clip_id, caption_tokens)
    return stm


def test_only_overwritten_caption_charges_are_removed():
    stm = memory()
    clips = list(stm.clips)
    before = copy.deepcopy(stm.clips)
    assert ShortTermMemory.token_count(stm) == 40
    assert stm.token_count() == 24  # four frames plus latest captions 7 + 13
    assert stm.clips == before
    assert all(a is b for a, b in zip(stm.clips, clips))
    # An uncaptioned active clip still charges its frames, without a line ID.
    stm.start_clip()
    stm.add_frame(4, score=0, n_tokens=5)
    assert stm.token_count() == 29


def test_partial_and_whole_chain_eviction_recompute_visible_cost():
    stm = memory(l_max=23)
    first, dropped = stm.compress()
    assert [u.caption for u in first] == ["draft0"]
    assert [c.clip_id for c in stm.clips] == [1, 2, 3]
    assert stm.token_count() == 23
    assert dropped == []
    stm.l_max = 22
    second, _ = stm.compress()
    assert [u.caption for u in second] == ["draft1"]
    assert [c.clip_id for c in stm.clips] == [2, 3]
    assert stm.token_count() == 15
    assert [c.caption_tokens for c in stm.clips] == [11, 13]


def test_peak_end_operates_on_original_clips_and_rechecks_new_charge():
    stm = PublicCaptionMemory(19, {0: 0, 1: 0})
    stm.start_clip()
    for t, score in enumerate([0, 10, 20]):
        stm.add_frame(t, score=score, n_tokens=5, pos_start=t*5, pos_end=(t+1)*5)
    stm.finalize_clip("overwritten", 7)
    stm.start_clip()
    stm.add_frame(3, score=0, n_tokens=5)
    stm.finalize_clip("visible", 4)
    evicted, dropped = stm.compress()
    assert not evicted
    assert dropped == list(range(10, 15))
    assert [[f.t for f in c.frames] for c in stm.clips] == [[0, 1], [3]]
    assert [c.caption for c in stm.clips] == ["overwritten", "visible"]
    assert stm.token_count() == 19


def test_missing_line_mapping_is_not_silently_undercharged():
    stm = memory()
    del stm.clip_to_line[1]
    with pytest.raises(ValueError, match="no public line mapping"):
        stm.token_count()


def test_revision_changes_budget_without_changing_requests_until_pressure():
    public, engine, _ = run_session(cls=PublicBudgetHistorySession)
    raw, raw_engine, _ = run_session(cls=PublicHistorySession)
    assert snapshot(public, engine) == snapshot(raw, raw_engine)
    assert [c.caption_tokens for c in public.stm.clips] == [3, 3, 2, 0]
    assert raw.stm.token_count() == 12
    assert public.stm.token_count() == 7
    public.stm.l_max = raw.stm.l_max = 9
    public._compress()
    raw._compress()
    assert [c.clip_id for c in public.stm.clips] == [0, 1, 2, 3]
    assert [c.clip_id for c in raw.stm.clips] == [1, 2, 3]
    assert [a for _, a in public._derive_history()] == ["a b d", "new fact x"]
    assert [f.t for c in public.stm.clips for f in c.frames] == [0, 1, 2, 3]


def test_no_revision_has_identical_accounting_and_eviction():
    args = dict(captions=["a b c", "new fact", "fresh fact"], peaks=(None, 0, None, 0))
    public, engine, _ = run_session(cls=PublicBudgetHistorySession, **args)
    raw, raw_engine, _ = run_session(cls=PublicHistorySession, **args)
    assert public.stm.token_count() == raw.stm.token_count()
    public.stm.l_max = raw.stm.l_max = 4
    public._compress()
    raw._compress()
    assert snapshot(public, engine) == snapshot(raw, raw_engine)


def test_streaming_finalization_revision_and_eviction_keep_visible_context_valid():
    args, config = config_args()
    config = replace(config, memory=replace(config.memory, l_max=7))
    sessions = []
    costs = []
    for cls in (PublicBudgetHistorySession, PublicHistorySession):
        engine = TemporalEngine(
            captions=["a b c", "a b d", "new fact", "new fact x", "fresh fact"],
            peaks=(0, 0, 0, 0, None))
        session = cls(engine, args, config, ServiceClock("virtual"), task_prompt="TASK\n")
        session.video_id = "v"
        counts = []
        for t in range(6):
            session.current_trace = {"frame_id": "f%d" % t}
            session.step_arrival(ReleasedFrame(arrival(t, 6), float(t)),
                                 engine.load_frame("/f%d.jpg" % t), float(t))
            counts.append(session.stm.token_count())
        sessions.append(session)
        costs.append(counts)
    public, raw = sessions
    # The active caption remains uncharged until the next fire finalizes it.
    # A revision then removes the predecessor's charge before compression.
    assert costs == [[1, 2, 6, 7, 6, 7], [1, 5, 5, 4, 5, 6]]
    assert [c.clip_id for c in public.stm.clips] == [2, 3, 4]
    assert [c.clip_id for c in raw.stm.clips] == [3, 4]
    assert [c.caption_tokens for c in public.stm.clips] == [2, 3, 0]
    assert [a for _, a in public._derive_history()] == ["new fact x", "fresh fact"]
    assert sorted(public.frames_px) == [2, 3, 4, 5]
    assert public.fires == raw.fires


def test_session_rejects_retrieval_before_any_requests():
    args, config = config_args()
    config = replace(config, memory=replace(config.memory, retrieval_enabled=True))
    engine = TemporalEngine()
    with pytest.raises(ValueError, match="requires --no-retrieval"):
        PublicBudgetHistorySession(engine, args, config, ServiceClock("virtual"))
    assert engine.requests == []


@pytest.mark.parametrize("backend", budget.BACKENDS)
@pytest.mark.parametrize("mode", ["public", "inference"])
def test_cli_records_effective_policy_and_keeps_audit_cache_lifecycle(tmp_path, monkeypatch, backend, mode):
    manifest = tmp_path/"frames.jsonl"
    manifest.write_text("".join(json.dumps(asdict(arrival(t)))+"\n" for t in range(4)))
    out = tmp_path/"result"
    engine = TemporalEngine()
    monkeypatch.setattr(driver, "build_engine", lambda args: engine)
    original_session = driver.VLLMArrivalSession
    original_identity = driver.require_vllm_eval_identity
    monkeypatch.setattr(sys, "argv", cli_args(out)+[
        "--backend", backend, "--history-mode", mode, "--no-retrieval",
        "--frame-manifest", str(manifest)])
    budget.main()
    config = json.loads((out/"run_config.json").read_text())
    record = json.loads((out/"online_eval_result.jsonl").read_text())
    summary = json.loads((out/"video_summary.jsonl").read_text())
    trace = [json.loads(s) for s in (out/"frame_trace.jsonl").read_text().splitlines()]
    policy = record["history_ablation"]
    assert policy == config["history_ablation"]
    assert policy["memory_accounting"] == ("public_captions" if mode == "public" else "raw_clips")
    assert policy["memory_structure"] == "raw_clips"
    assert policy["caption_charge_timing"] == "on_finalize"
    assert trace[-1]["active_tokens"] == (7 if mode == "public" else 12)
    for name in budget.SOURCES:
        assert config["source_sha256"][name] == hashlib.sha256((budget.base.REPO_ROOT/name).read_bytes()).hexdigest()
    assert summary["public_lines"] == summary["public_revisions"] == 2
    assert summary["frames"] == 4 and len(record["fires"]) == 4
    assert engine.resets == ["before:eval", True, False, False, True, "after:eval"]
    assert driver.VLLMArrivalSession is original_session
    assert driver.require_vllm_eval_identity is original_identity
    requests = len(engine.requests)
    with pytest.raises(FileExistsError):
        budget.main()
    assert len(engine.requests) == requests


def test_cli_defaults_to_corrected_public_and_preserves_failure_output(tmp_path, monkeypatch):
    manifest = tmp_path/"frames.jsonl"
    manifest.write_text("".join(json.dumps(asdict(arrival(t)))+"\n" for t in range(4)))
    out = tmp_path/"result"
    monkeypatch.setattr(driver, "build_engine", lambda args: TemporalEngine())
    original_session = driver.VLLMArrivalSession
    seen = []
    def fail(record, summary, artifacts, args):
        seen.append("public" if args.history_session == "public-clip" else "inference")
        raise ValueError("deliberate audit failure")
    monkeypatch.setattr(budget.history, "annotate", fail)
    monkeypatch.setattr(sys, "argv", cli_args(out)+["--no-retrieval", "--frame-manifest", str(manifest)])
    with pytest.raises(ValueError, match="deliberate audit failure"):
        budget.main()
    assert seen == ["public"]
    assert (out/"v_history_audit_failed/online_eval_result.jsonl").exists()
    assert not (out/"online_eval_result.jsonl").exists()
    assert driver.VLLMArrivalSession is original_session


@pytest.mark.parametrize("extra", [
    ["--backend", "internvl35"], ["--model-kind", "thinking"],
    ["--revision-ratio", "nan"], ["--revision-ratio", "1.1"],
    ["--gate-k", "0", "--gate-alpha", "1.1"],
    ["--replay-fires", "/unused.jsonl"], ["--pro"],
])
def test_invalid_protocol_rejected_before_io(tmp_path, monkeypatch, extra):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid public-budget protocol reached I/O")
    monkeypatch.setattr(driver, "load_manifest", forbidden)
    monkeypatch.setattr(driver, "build_engine", forbidden)
    original_session = driver.VLLMArrivalSession
    # --pro alone enables retrieval; other cases explicitly disable it.
    retrieval = [] if extra == ["--pro"] else ["--no-retrieval"]
    monkeypatch.setattr(sys, "argv", cli_args(tmp_path/"unused")+retrieval+extra)
    with pytest.raises(SystemExit):
        budget.main()
    assert driver.VLLMArrivalSession is original_session
    assert driver.build_engine is forbidden


def test_inference_factory_uses_original_session():
    args, config = config_args(mode="inference")
    session = budget.make_session(TemporalEngine(), args, config, ServiceClock("virtual"))
    assert type(session) is VLLMArrivalSession
    assert type(session.stm) is ShortTermMemory
