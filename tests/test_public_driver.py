"""Online ablations must affect requests, memory and resume identity."""

import dataclasses

import pytest

from evaluate.vllm_eval import history
from public_history_memory import PublicBudgetHistorySession
from streaming_arrival import ReleasedFrame, ServiceClock
from test_livesports_cc_vllm_driver import _semantics
from test_public_history_session import TemporalEngine, arrival, config_args


@pytest.mark.parametrize(
    "model", ["instruct", "qwen35", "internvl3", "livestar_vllm"]
)
@pytest.mark.parametrize("top_k", [1, 2, 4])
@pytest.mark.parametrize(
    "revision_off,speculation",
    [(False, "temporal"), (True, "temporal"), (False, "off")],
)
def test_explicit_online_session(
    model: str, top_k: int, revision_off: bool, speculation: str
) -> None:
    args, config = config_args()
    args.history_session = "public-clip"
    args.revision_off = revision_off
    args.vllm_spec_decode = speculation
    config = dataclasses.replace(
        config, gate=dataclasses.replace(config.gate, k=top_k)
    )
    engine = TemporalEngine()
    engine.model_kind = model
    session = history.session_class(args, object)(
        engine, args, config, ServiceClock("virtual")
    )
    session.video_id = "v"
    assert isinstance(session, PublicBudgetHistorySession)
    for index in range(4):
        session.current_trace = {}
        session.step_arrival(
            ReleasedFrame(arrival(index), float(index)),
            engine.load_frame(f"/f{index}.jpg"),
            float(index),
        )
    should_revise = not revision_off and speculation == "temporal"
    assert session.last_line_id == (1 if should_revise else 3)
    checks = [
        request
        for request in engine.requests
        if request["kind"] == "self_check"
    ]
    assert [answer for _, answer in checks[-1]["history"]] == (
        ["a b d", "new fact x"]
        if should_revise
        else ["a b c", "a b d", "new fact", "new fact x"]
    )
    assert session.stm.token_count() == (7 if should_revise else 12)


@pytest.mark.parametrize(
    "extra",
    [
        ("--history-session", "inference"),
        ("--revision-off",),
        ("--revision-ratio", "0.2"),
        ("--revision-ratio", "0.3"),
        ("--gate-k", "2"),
        ("--gate-k", "4"),
    ],
)
def test_livesports_resume_separates_each_online_arm(
    tmp_path, extra: tuple
) -> None:
    assert (
        _semantics(tmp_path)["semantic_run_hash"]
        != _semantics(tmp_path, *extra)["semantic_run_hash"]
    )
