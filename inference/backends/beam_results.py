"""Pure CPU parsing and validation of vLLM beam results."""

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

DecodeFn = Callable[[Sequence[int]], str]


@dataclass(frozen=True)
class BeamCandidate:
    body_ids: Tuple[int, ...]
    logprobs: Optional[Tuple[float, ...]]
    text: str
    hit_eos: bool
    truncated: bool


def score_confidence(
    candidates: Sequence[BeamCandidate], k: int
) -> Tuple[Optional[float], Optional[str], Optional[Tuple[float, ...]]]:
    """Return max(softmax(mean body logprobs)), validity, and all K probabilities.

    These probabilities are relative to the returned candidates, not calibrated
    probabilities of factual correctness. EOS is excluded from each body score.
    """
    if k <= 1:
        raise ValueError("K must be > 1")
    cands: List[BeamCandidate] = list(candidates)
    if any(cand.truncated for cand in cands):
        return None, "truncated", None
    if any(len(cand.body_ids) == 0 for cand in cands):
        return None, "empty_body", None
    if any(not cand.hit_eos for cand in cands):
        return None, "no_eos", None
    for cand in cands:
        logprobs = cand.logprobs
        if logprobs is None or len(logprobs) != len(cand.body_ids):
            return None, "missing_logprobs", None
        if any(not math.isfinite(float(lp)) for lp in logprobs):
            return None, "non_finite", None
    texts = [cand.text for cand in cands]
    if len(set(texts)) != len(texts):
        return None, "duplicate_text", None
    if len(cands) != k:
        return None, "too_few_unique", None
    scores = [
        sum(float(lp) for lp in cand.logprobs) / float(len(cand.body_ids))
        for cand in cands
    ]
    peak = max(scores)
    weights = [math.exp(score - peak) for score in scores]
    total = sum(weights)
    q = tuple(weight / total for weight in weights)
    return float(max(q)), None, q


_BEAM_FIELD_NAMES = (
    "tokens",
    "logprobs",
    "cum_logprob",
    "cumulative_logprob",
    "cumulative_logprobs",
    "text",
    "finish_reason",
    "stop_reason",
    "orig_prompt",
)


def observed_beam_fields(seq: Any) -> Tuple[str, ...]:
    return tuple(name for name in _BEAM_FIELD_NAMES if hasattr(seq, name))


def _logprob_value(item: Any) -> Optional[float]:
    if item is None:
        return None
    if hasattr(item, "logprob"):
        item = item.logprob
    try:
        return float(item)
    except (TypeError, ValueError):
        return None


def _rows_to_logprobs(rows: Any, generated: Tuple[int, ...]) -> Optional[List[float]]:
    if rows is None:
        return None
    rows = list(rows)
    if len(rows) != len(generated):
        return None
    out: List[float] = []
    for token, row in zip(generated, rows):
        if isinstance(row, dict):
            if int(token) not in row:
                return None
            value = _logprob_value(row[int(token)])
        else:
            value = _logprob_value(row)
        if value is None:
            return None
        out.append(value)
    return out


def _cumulative_to_logprobs(
    series: Any, generated: Tuple[int, ...], eos_ids: set
) -> Optional[List[float]]:
    if series is None:
        return None
    values = [float(x) for x in series]
    if len(values) != len(generated):
        return None
    if not generated or generated[-1] not in eos_ids:
        return None
    per = [values[0]]
    for i in range(1, len(values)):
        per.append(values[i] - values[i - 1])
    return per


def _align_generated_logprobs(
    seq: Any, generated: Tuple[int, ...], eos_ids: set
) -> Optional[List[float]]:
    rows = getattr(seq, "logprobs", None)
    aligned = _rows_to_logprobs(rows, generated)
    if aligned is not None:
        return aligned
    return _cumulative_to_logprobs(
        getattr(seq, "cumulative_logprobs", None), generated, eos_ids
    )


def parse_beam_sequences(
    sequences: Sequence[Any],
    prompt_ids: Sequence[int],
    eos_ids: Sequence[int],
    k: int,
    decode: Optional[DecodeFn] = None,
) -> Tuple[Tuple[BeamCandidate, ...], Optional[str]]:
    """Turn duck-typed beam sequences into EOS-stripped ``BeamCandidate``s.

    ``seq.cum_logprob`` / ``seq.cumulative_logprob`` scalars and length-penalty
    ranking scores are ignored. Per-token ``logprobs`` (list of dicts keyed by
    token id, or floats aligned with generated tokens) are preferred. A
    ``cumulative_logprobs`` series is accepted only after the last generated
    token is a native EOS id so the EOS term can be subtracted.
    """
    prompt = tuple(int(t) for t in prompt_ids)
    eos_set = set(int(t) for t in eos_ids)
    prompt_len = len(prompt)
    candidates: List[BeamCandidate] = []
    for seq in sequences:
        tokens = tuple(int(t) for t in (seq.tokens if hasattr(seq, "tokens") else seq))
        if tokens[:prompt_len] != prompt:
            raise ValueError("beam sequence does not start with the expanded prompt")
        generated = tokens[prompt_len:]
        aligned = _align_generated_logprobs(seq, generated, eos_set)
        if generated and generated[-1] in eos_set:
            hit_eos = True
            truncated = False
            body = generated[:-1]
            logprobs = None if aligned is None else tuple(aligned[:-1])
        elif not generated:
            hit_eos = False
            truncated = False
            body = ()
            logprobs = None if aligned is None else tuple(aligned)
        else:
            hit_eos = False
            truncated = True
            body = generated
            logprobs = None if aligned is None else tuple(aligned)
        if logprobs is not None and len(logprobs) != len(body):
            logprobs = None
        if decode is None:
            text = "\x1f".join(str(int(t)) for t in body)
        else:
            text = decode(body)
        candidates.append(
            BeamCandidate(
                body_ids=tuple(body),
                logprobs=logprobs,
                text=text,
                hit_eos=hit_eos,
                truncated=truncated,
            )
        )
    _confidence, reason, _q = score_confidence(candidates, k)
    return tuple(candidates), reason
