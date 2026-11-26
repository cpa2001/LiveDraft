"""Paper Revise policy and temporal evidence fold.

Revise decides whether an evidenced fire appends an utterance or rewrites the
last one using the whole-candidate prefix ratio.

Pure Python, zero IO, no torch. The vLLM driver records temporal evidence
and the offline derive_revise CLI applies this fold without feeding its
view back into streaming state.

Only verified temporal generations supply the whole-candidate prefix ratio.
Ordinary/fallback requests have no ratio and append. Native vLLM evidence is
labelled separately from historical HF gate-forward fusion.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

BIRTH = "birth"
SCORED = "scored"
CONTEXT_MISMATCH = "context_mismatch"
CACHE_FALLBACK = "cache_fallback"
SPEC_DISABLED = "spec_disabled"

REASONS = (BIRTH, SCORED, CONTEXT_MISMATCH, CACHE_FALLBACK, SPEC_DISABLED)

TIMESTAMP_READINGS = ("start", "final")


def temporal_evidence(candidate_ids, result, max_tokens):
    """Full-prefix target decisions from an actual native temporal request.

    A native greedy accepted draft, correction, normal first token and bonus
    are all processed target decisions. Comparing this exact sequence to the
    supplied candidate reconstructs the same contiguous-prefix statistic as
    the historical verifier, including first/bonus tokens. No ordinary or
    fallback request may enter here. This is generation-request verification,
    not historical gate-forward fusion and not the native block acceptance rate.
    """
    metrics = result.get("speculative_decoding") or {}
    candidate = list(candidate_ids)
    if (metrics.get("method") != "temporal_gpu"
            or metrics.get("source_draft_tokens") != len(candidate)
            or not candidate or len(candidate) > 512):
        raise ValueError("full-prefix evidence requires an actual temporal request")
    if max_tokens < 1 or max_tokens > 512:
        raise ValueError("temporal revision evidence requires a 1..512 token budget")
    target = list(result.get("raw_token_ids", result["token_ids"]))
    candidate = candidate[:max_tokens]
    accepted = 0
    for old, new in zip(candidate, target):
        if old != new:
            break
        accepted += 1
    if accepted < len(candidate) and accepted == len(target):
        # A truncated prefix without a mismatch does not establish the ratio.
        raise ValueError("target output ended before candidate verification completed")
    if result.get("finish_reason") not in ("stop", "length"):
        raise ValueError("incomplete temporal generation cannot supply evidence")
    return dict(
        source="vllm_temporal_target_prefix_v1",
        candidate_token_ids=candidate,
        source_candidate_token_ids=list(candidate_ids),
        source_candidate_tokens=len(candidate_ids),
        max_tokens=max_tokens,
        target_token_ids=target,
        candidate_tokens=len(candidate),
        target_match_prefix=accepted,
        target_match_fraction=accepted / len(candidate),
        first_token_generated_normally=True,
        includes_matching_bonus_tokens=True,
        finish_reason=result["finish_reason"],
        native_block_metrics=dict(metrics),
    )


@dataclass(frozen=True)
class FireEvent:
    """One spoken moment, before any revision fold is applied.

    ``ratio`` is the speculative acceptance rate and is present if and only if
    ``reason == SCORED``, i.e. exactly when the caption came out of the temporal
    fusion.
    """

    t: float
    text: str
    reason: str
    ratio: Optional[float] = None


@dataclass
class Utterance:
    """One line as a viewer sees it, after folding its revisions onto it."""

    t_start: float
    t_final: float
    text: str
    n_revisions: int = 0
    ratios: List[float] = field(default_factory=list)


def is_revise(event: FireEvent, ratio_threshold: Optional[float]) -> bool:
    """True when this fire rewrites the line on screen instead of adding one."""
    if ratio_threshold is None:
        return False
    if event.reason != SCORED or event.ratio is None:
        return False
    return float(event.ratio) >= float(ratio_threshold)


def check_event(event: FireEvent) -> None:
    """Reject a fire whose reason and acceptance rate disagree.

    The two must agree or the fold is reading a quantity that is not there:
    a SCORED fire without a rate has nothing to compare against the threshold,
    and a fallback fire carrying one means some path computed a rate on output
    the fusion did not produce.
    """
    if not math.isfinite(event.t) or event.t < 0:
        raise ValueError("fire timestamp must be finite and nonnegative")
    if event.ratio is not None and (not math.isfinite(event.ratio) or not 0 <= event.ratio <= 1):
        raise ValueError("acceptance ratio must be finite and in [0, 1]")
    if event.reason not in REASONS:
        raise ValueError("unknown fire reason: %r" % (event.reason,))
    if event.reason == SCORED and event.ratio is None:
        raise ValueError(
            "a scored fire at t=%d carries no acceptance rate" % event.t
        )
    if event.reason != SCORED and event.ratio is not None:
        raise ValueError(
            "a %s fire at t=%d must not carry an acceptance rate"
            % (event.reason, event.t)
        )


def fold(
    events: Sequence[FireEvent], ratio_threshold: Optional[float]
) -> List[Utterance]:
    """Turn the raw fire stream into what is delivered at this threshold."""
    if ratio_threshold is not None and (not math.isfinite(ratio_threshold) or not 0 <= ratio_threshold <= 1):
        raise ValueError("ratio threshold must be finite and in [0, 1]")
    if any(b.t < a.t for a, b in zip(events, events[1:])):
        raise ValueError("fire timestamps must be monotonic")
    if not events:
        return []
    if events[0].reason != BIRTH:
        raise ValueError("a fire stream must open with a birth")
    utterances = []  # type: List[Utterance]
    for event in events:
        check_event(event)
        if utterances and is_revise(event, ratio_threshold):
            last = utterances[-1]
            last.text = event.text
            last.t_final = event.t
            last.n_revisions += 1
            last.ratios.append(float(event.ratio))
        else:
            utterances.append(
                Utterance(
                    t_start=event.t,
                    t_final=event.t,
                    text=event.text,
                    n_revisions=0,
                    ratios=[],
                )
            )
    return utterances


def to_result(
    utterances: Sequence[Utterance], timestamp: str = "start"
) -> List[Tuple[float, str]]:
    """Project to the (frame, caption) pairs the scorers consume.

    "start" is when the line first appeared on screen, "final" is when its last
    rewrite landed. Both are recorded; the design refuses to pick one.
    """
    if timestamp not in TIMESTAMP_READINGS:
        raise ValueError(
            "timestamp reading must be one of %r, got %r"
            % (TIMESTAMP_READINGS, timestamp)
        )
    key = "t_start" if timestamp == "start" else "t_final"
    return [(getattr(u, key), u.text) for u in utterances]


def as_dicts(utterances: Sequence[Utterance]) -> List[dict]:
    """JSON-ready copies; ratios are copied so callers cannot alias them."""
    return [
        {
            "t_start": u.t_start,
            "t_final": u.t_final,
            "text": u.text,
            "n_revisions": u.n_revisions,
            "ratios": list(u.ratios),
        }
        for u in utterances
    ]
