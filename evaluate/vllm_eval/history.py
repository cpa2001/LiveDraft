"""Explicit online history selection and post-run evidence audit."""

from __future__ import annotations

import argparse
from typing import Any

import revise
import public_history_memory
import public_history_session
from evaluate.vllm_eval import derive_revise


def protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Describe memory and revision semantics independently of speculation."""
    mode = getattr(args, "history_session", "inference")
    return dict(
        schema="livedraft_history_v3",
        history_session=mode,
        history_mode="inference" if mode == "inference" else "public",
        revision_ratio=args.revision_ratio,
        revision_off=getattr(args, "revision_off", False),
        memory_accounting=(
            "public_captions" if mode == "public-clip" else "raw_clips"
        ),
        memory_structure="raw_clips",
        pruning_policy="raw_clip_peak_end_oldest",
        caption_charge_timing="on_finalize",
        timing_view="online_raw_fires",
        quality_view="online_public_lines",
    )


def session_class(args: argparse.Namespace, original: type) -> type:
    """Select a session without replacing module globals."""
    mode = getattr(args, "history_session", "inference")
    if mode == "inference":
        return original
    if mode == "public":
        return public_history_session.PublicHistorySession
    if mode == "public-clip":
        return public_history_memory.PublicBudgetHistorySession
    raise ValueError(f"unknown history session: {mode}")


def validate(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    config: Any,
    arrival: Any,
) -> None:
    """Reject unsupported public protocols before model or manifest I/O."""
    try:
        public_history_session.validate_revision_ratio(
            getattr(args, "revision_ratio", 0.1)
        )
    except ValueError as error:
        parser.error(str(error))
    if getattr(args, "history_session", "inference") == "inference":
        return
    if (
        args.backend not in ("qwen3vl", "qwen35", "internvl3", "livestar_vllm")
        or args.model_kind != "instruct"
        or config.gate.k not in (1, 2, 4)
        or getattr(args, "replay_fires", None)
        or config.gate.max_silence_seconds
        or arrival.cot_mode != "off"
        or arrival.planner_mode != "off"
        or config.memory.retrieval_enabled
    ):
        parser.error(
            "public history requires instruct, top-1/2/4, no retrieval, "
            "replay, CoT, planner or max-silence override"
        )


def annotate(
    record: dict, summary: dict, artifacts: dict, args: argparse.Namespace
) -> None:
    """Audit actual online revisions and expose their delivered transcript."""
    threshold = (
        None if getattr(args, "revision_off", False) else args.revision_ratio
    )
    events = derive_revise.events_of(record)
    lines = revise.fold(events, threshold)
    if args.history_session != "inference":
        traces = [row for row in artifacts["frame_trace.jsonl"] if row["fire"]]
        if len(traces) != len(events):
            raise ValueError("incomplete online history trace")
        line_id = -1
        for fire, event, trace in zip(record["fires"], events, traces):
            is_revision = line_id >= 0 and revise.is_revise(
                event, threshold
            )
            if not is_revision:
                line_id += 1
            if (
                trace["frame_id"] != fire["frame_id"]
                or trace.get("public_line_id") != line_id
                or trace.get("public_revision") is not is_revision
            ):
                raise ValueError("online history differs from token evidence")
        record["public_lines"] = [
            dict(
                source_seconds=line.t_start,
                final_source_seconds=line.t_final,
                caption=line.text,
                n_revisions=line.n_revisions,
            )
            for line in lines
        ]
    record["history_ablation"] = protocol(args)
    summary.update(
        public_lines=len(lines),
        public_revisions=sum(line.n_revisions for line in lines),
    )

    summary["revision_evidence"] = {
        "lcp_scored_fires": sum(event.reason == "scored" for event in events),
        "unscored_fires": sum(
            event.reason not in ("birth", "scored") for event in events
        ),
        "lookup_hits": None,
        "lookup_hit_measurement": "not exposed by pinned runtime; not acceptance rate",
    }
