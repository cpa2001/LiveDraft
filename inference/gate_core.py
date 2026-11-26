"""Top-k surprisal-rise verification statistic and word-start localization.

Pure NumPy with zero I/O or PyTorch dependencies.

Parameterised by aggregation width k:

    G_k(t) = mean(k largest r_i(t)) > theta

- k = n (or k <= 0) recovers the sentence-level mean test (perplexity ratio,
  theta = log alpha).
- k = 1 recovers LiveDraft's max test with argmax localization.
"""

from typing import Iterable, Optional, Sequence, Set, Tuple

import numpy as np


def _effective_k(n: int, k: int) -> int:
    """k <= 0 or k >= n both mean 'the whole sentence'."""
    if k <= 0 or k >= n:
        return n
    return k


def _descending_order(rise: np.ndarray) -> np.ndarray:
    """Indices sorted by descending rise; ties broken towards the lower index."""
    return np.argsort(-rise, kind="stable")


def gate_statistic(rise: np.ndarray, k: int) -> float:
    """Mean of the k largest rises."""
    rise = np.asarray(rise, dtype=np.float64)
    n = rise.shape[0]
    if n == 0:
        raise ValueError("gate_statistic on an empty rise vector")
    kk = _effective_k(n, k)
    return float(rise[_descending_order(rise)[:kk]].mean())


def top_k_earliest(rise: np.ndarray, k: int) -> int:
    """Earliest token index among the k largest rises."""
    rise = np.asarray(rise, dtype=np.float64)
    n = rise.shape[0]
    if n == 0:
        raise ValueError("top_k_earliest on an empty rise vector")
    kk = _effective_k(n, k)
    return int(_descending_order(rise)[:kk].min())


def scored_indices(rise: np.ndarray, score_mask: Optional[Sequence[bool]]) -> np.ndarray:
    """Positions the statistic may look at, as indices into the FULL span.

    Exposed because a caller that wants the statistic on every frame -- fired or
    not, which is what a gate-stability study needs -- would otherwise have to
    re-derive the masking rule and could drift from the one the gate applies.
    """
    rise = np.asarray(rise, dtype=np.float64)
    if score_mask is None:
        return np.arange(rise.shape[0])
    keep = np.asarray(score_mask, dtype=bool)
    if keep.shape[0] != rise.shape[0]:
        raise ValueError(
            "score_mask / rise length mismatch: %d vs %d" % (keep.shape[0], rise.shape[0])
        )
    return np.flatnonzero(keep)


def word_start_backtrack(
    token_ids: Sequence[int],
    i: int,
    word_start_ids: Set[int],
    treat_unknown_as_start: Optional[Iterable[int]] = None,
) -> int:
    """Walk left from `i` to the nearest word start.

    Index 0 is always a word start, so this always terminates. Ids listed in
    `treat_unknown_as_start` (special / added tokens that live outside the
    sentencepiece vocab and therefore are in neither set) are treated as word
    starts so the walk cannot run past them.
    """
    extra = set(treat_unknown_as_start or ())
    j = int(i)
    while j > 0 and token_ids[j] not in word_start_ids and token_ids[j] not in extra:
        j -= 1
    return j


def locate_top_k(
    rise: np.ndarray,
    token_ids: Sequence[int],
    k: int,
    word_start_ids: Set[int],
    treat_unknown_as_start: Optional[Iterable[int]] = None,
    score_mask: Optional[Sequence[bool]] = None,
) -> Optional[Tuple[int, int, float]]:
    """Return (i, j, stat) on every scored span, even below the fire threshold.

    i    -- earliest token index among the k largest rises
    j    -- i backtracked to the nearest word start; the forced prefix is ids[:j]
    stat -- the gate statistic

    None only when there is nothing to score. `score_mask` hides positions from
    the statistic and the argmax, but `i` and `j` still index the FULL caption.
    """
    rise = np.asarray(rise, dtype=np.float64)
    if rise.shape[0] != len(token_ids):
        raise ValueError(
            "rise / token_ids length mismatch: %d vs %d" % (rise.shape[0], len(token_ids))
        )
    if rise.shape[0] == 0:
        return None
    idx = scored_indices(rise, score_mask)
    if idx.size == 0:
        return None
    stat = gate_statistic(rise[idx], k)
    i = int(idx[top_k_earliest(rise[idx], k)])
    j = word_start_backtrack(token_ids, i, word_start_ids, treat_unknown_as_start)
    return i, j, stat


def gate_and_locate(
    rise: np.ndarray,
    token_ids: Sequence[int],
    k: int,
    theta: float,
    word_start_ids: Set[int],
    treat_unknown_as_start: Optional[Iterable[int]] = None,
    score_mask: Optional[Sequence[bool]] = None,
) -> Optional[Tuple[int, int, float]]:
    """Return (i, j, stat) if the gate fires, else None.

    Localisation is `locate_top_k`; this wrapper only applies the fire test
    `stat > theta`.

    The case the score mask exists for: the scored span ends with the caption's
    own `<|im_end|>`, so the gate can fire on the model doubting the caption
    should STOP there rather than on anything it says. Measured, that is 21% of
    firings and 61% of every reusable prefix token, and it localises at the last
    position -- handing back the whole caption as a prefix, which is an
    instruction to keep narrating.
    """
    located = locate_top_k(
        rise,
        token_ids,
        k,
        word_start_ids,
        treat_unknown_as_start=treat_unknown_as_start,
        score_mask=score_mask,
    )
    if located is None or not located[2] > theta:
        return None
    return located
