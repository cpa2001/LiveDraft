"""Write-only statistics and rise tracing for streaming inference."""

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional

from streaming_config import StreamingConfig
from streaming_gate import GateDecision, GateReference, ScoreResult


@dataclass
class SessionStats:
    t_ppl: float = 0.0
    t_gen: float = 0.0
    t_vit: float = 0.0
    decode: int = 0
    silent: int = 0
    delivered: int = 0
    #: fires delivered as a revise, and revise generations whose text came
    #: out identical to the caption they would replace (not delivered).
    revised: int = 0
    revise_unchanged: int = 0
    retrieval: int = 0
    evicted: int = 0
    pruned: int = 0
    identity_breaks: int = 0
    caption_tokens: int = 0
    #: the video's running scale of the gate statistic, copied off the gate at
    #: summary time so an arm can be audited without the (large) rise trace.
    gate_stat_mean: float = 0.0
    gate_stat_sd: float = 0.0
    gate_stat_n: int = 0
    spec_oracle_rows: int = 0
    spec_oracle_eligible: int = 0
    spec_oracle_retrieval: int = 0
    spec_oracle_saved_steps: int = 0
    spec_decode_fired: int = 0
    spec_decode_eligible: int = 0
    spec_decode_context_fallback: int = 0
    spec_decode_cache_fallback: int = 0
    spec_decode_proposed_tokens: int = 0
    spec_decode_accepted_tokens: int = 0
    spec_decode_correction_tokens: int = 0
    spec_decode_bonus_tokens: int = 0
    spec_decode_continuation_tokens: int = 0
    spec_decode_target_steps: int = 0
    spec_recall_eligible: int = 0
    spec_recall_proposed_tokens: int = 0
    spec_recall_accepted_tokens: int = 0
    spec_recall_correction_tokens: int = 0
    spec_recall_bonus_tokens: int = 0
    spec_recall_continuation_tokens: int = 0
    spec_recall_target_steps: int = 0

    def account_caption(self, caption_tokens: int) -> None:
        self.caption_tokens += int(caption_tokens)

    def summary(
        self,
        frames: int,
        seconds: float,
        tree: Any,
        active_clips: int,
        active_tokens: int,
        config: StreamingConfig,
    ) -> Dict[str, Any]:
        """Return the pre-refactor summary schema in its original key order."""
        summary = dict(
            frames=frames,
            seconds=round(seconds, 2),
            fps=round(frames / seconds, 3),
            decode=self.decode,
            silent=self.silent,
            retrieval=self.retrieval,
            tree=tree,
            active_clips=active_clips,
            active_tokens=active_tokens,
            t_ppl=round(self.t_ppl, 2),
            t_gen=round(self.t_gen, 2),
            t_vit=round(self.t_vit, 2),
            gate_k=config.gate.k,
            gate_recall_in_context=config.gate.recall_in_context,
            gate_norm_z=config.gate.norm_z,
            gate_stat_mean=(None if self.gate_stat_n < 1 else round(self.gate_stat_mean, 5)),
            gate_stat_sd=(None if self.gate_stat_n < 2 else round(self.gate_stat_sd, 5)),
            gate_stat_n=self.gate_stat_n,
            evicted=self.evicted,
            pruned=self.pruned,
            caption_tokens=self.caption_tokens,
            delivered=self.delivered,
            revised=self.revised,
            revise_unchanged=self.revise_unchanged,
        )
        if config.spec_decode.enabled:
            summary.update(
                spec_decode=config.spec_decode.mode,
                spec_fired=self.spec_decode_fired,
                spec_eligible=self.spec_decode_eligible,
                spec_context_fallback=self.spec_decode_context_fallback,
                spec_cache_fallback=self.spec_decode_cache_fallback,
                spec_proposed_tokens=self.spec_decode_proposed_tokens,
                spec_accepted_tokens=self.spec_decode_accepted_tokens,
                spec_correction_tokens=self.spec_decode_correction_tokens,
                spec_bonus_tokens=self.spec_decode_bonus_tokens,
                spec_continuation_tokens=self.spec_decode_continuation_tokens,
                spec_target_steps=self.spec_decode_target_steps,
            )
        if config.spec_decode.recall_verify:
            summary.update(
                spec_recall_eligible=self.spec_recall_eligible,
                spec_recall_proposed_tokens=self.spec_recall_proposed_tokens,
                spec_recall_accepted_tokens=self.spec_recall_accepted_tokens,
                spec_recall_correction_tokens=(
                    self.spec_recall_correction_tokens
                ),
                spec_recall_bonus_tokens=self.spec_recall_bonus_tokens,
                spec_recall_continuation_tokens=(
                    self.spec_recall_continuation_tokens
                ),
                spec_recall_target_steps=self.spec_recall_target_steps,
            )
        return summary


@dataclass
class ContextSnapshot:
    """Trace-only context counters, including changes since the last arm."""

    evicted_since_t0: int = 0
    pruned_since_t0: int = 0
    ctx_tokens: int = 0
    ctx_clips: int = 0
    ctx_frames: int = 0

    def reset_reference(self) -> None:
        self.evicted_since_t0 = 0
        self.pruned_since_t0 = 0

    def record_compression(self, evicted: int, pruned: int) -> None:
        self.evicted_since_t0 += int(evicted)
        self.pruned_since_t0 += int(pruned)

    def refresh(self, tokens: int, clips: int, frames: int) -> "ContextSnapshot":
        self.ctx_tokens = int(tokens)
        self.ctx_clips = int(clips)
        self.ctx_frames = int(frames)
        return self


class RiseTraceSink:
    """The single writer for LiveStarPro ``rise.jsonl`` records."""

    def __init__(self, path: Optional[str], failure_policy: str = "raise"):
        if failure_policy not in ("raise", "ignore"):
            raise ValueError("unknown rise trace failure policy: %s" % failure_policy)
        self.path = path
        self.failure_policy = failure_policy

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def write(
        self,
        *,
        video_id: str,
        t: int,
        kind: str,
        fired: bool,
        score: ScoreResult,
        reference: GateReference,
        context: ContextSnapshot,
        decision: Optional[GateDecision] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.path:
            return None
        token_ids = score.token_ids or ()
        token_nll = score.token_nll or ()
        base_nll = reference.token_nll or token_nll
        record = {
            "video_id": video_id,
            "t": int(t),
            "t0": int(reference.t0),
            "fired": bool(fired),
            "kind": kind,
            "ppl": round(float(score.ppl), 5),
            "threshold": (
                round(float(reference.reference_ppl), 5)
                if reference.reference_ppl
                else None
            ),
            "token_ids": [int(value) for value in token_ids],
            "nll": [round(float(value), 5) for value in token_nll],
            "base_nll": [round(float(value), 5) for value in base_nll],
            "j": (
                int(decision.locate_j)
                if decision is not None and decision.fired
                and decision.locate_j is not None
                else None
            ),
            "stat": (
                None
                if decision is None or decision.statistic is None
                else round(float(decision.statistic), 5)
            ),
            # The threshold this frame was actually compared against, and the
            # video's running scale that produced it. Equal to the configured
            # theta with per-video standardisation off or still warming up, so a
            # trace from an unnormalised run reads exactly as before plus a
            # constant column.
            "theta_eff": (
                None
                if decision is None or decision.theta_eff is None
                else round(float(decision.theta_eff), 5)
            ),
            "stat_mean": (
                None
                if decision is None or decision.stat_mean is None
                else round(float(decision.stat_mean), 5)
            ),
            "stat_sd": (
                None
                if decision is None or decision.stat_sd is None
                else round(float(decision.stat_sd), 5)
            ),
            "stat_n": (0 if decision is None else int(decision.stat_n)),
            # 0.0 = the threshold was entirely the configured theta (either
            # standardisation is off, or this is the video's first scored frame).
            "scale_weight": (
                0.0 if decision is None else round(float(decision.scale_weight), 5)
            ),
            "evicted_since_t0": int(context.evicted_since_t0),
            "pruned_since_t0": int(context.pruned_since_t0),
            "ctx_tokens": int(context.ctx_tokens),
            "ctx_clips": int(context.ctx_clips),
            "ctx_frames": int(context.ctx_frames),
        }
        try:
            with open(self.path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError:
            if self.failure_policy == "raise":
                raise
        return record


class SpecOracleSink:
    """Independent writer for one observational row per fired gate decision."""

    def __init__(self, path: Optional[str], failure_policy: str = "raise",
                 append_fn: Any = None):
        if failure_policy not in ("raise", "ignore"):
            raise ValueError(
                "unknown spec oracle failure policy: %s" % failure_policy
            )
        self.path = path
        self.failure_policy = failure_policy
        self.append_fn = append_fn

    @property
    def enabled(self) -> bool:
        return bool(self.path)

    def write(self, **values: Any) -> Optional[Dict[str, Any]]:
        if not self.path:
            return None
        record = {"kind": "spec_oracle"}
        record.update(values)
        required = {
            "video_id",
            "frame",
            "gate_fired",
            "candidate_tokens",
            "context_match",
            "policy_match",
            "phase1_eligible",
            "estimated_sequential_steps_saved",
        }
        missing = sorted(required - set(record))
        if missing:
            raise ValueError(
                "spec oracle record missing required fields: %s"
                % ", ".join(missing)
            )
        try:
            if self.append_fn is not None:
                self.append_fn(self.path, record)
            else:
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            if self.failure_policy == "raise":
                raise
        return record


__all__ = [
    "ContextSnapshot",
    "RiseTraceSink",
    "SessionStats",
    "SpecOracleSink",
]
