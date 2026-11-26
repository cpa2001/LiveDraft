import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference"))

from gate_core import (  # noqa: E402
    gate_and_locate,
    gate_statistic,
    locate_top_k,
    top_k_earliest,
    word_start_backtrack,
)

# A synthetic 5-token caption. Word-start IDs are {10, 30, 50}; subword continuations are {20, 40}.
TOKENS = [10, 20, 30, 40, 50]
WORD_START = {10, 30, 50}


def test_gate_statistic_k1_is_max():
    rise = np.array([0.1, 5.0, 0.2, 0.3, 0.4])
    assert gate_statistic(rise, 1) == pytest.approx(5.0)


def test_gate_statistic_k_full_is_mean():
    rise = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert gate_statistic(rise, 5) == pytest.approx(3.0)
    assert gate_statistic(rise, 99) == pytest.approx(3.0)   # k >= n also covers full span
    assert gate_statistic(rise, 0) == pytest.approx(3.0)    # k <= 0 also covers full span


def test_gate_statistic_topk_is_mean_of_k_largest():
    rise = np.array([0.0, 4.0, 0.0, 2.0, 0.0])
    assert gate_statistic(rise, 2) == pytest.approx(3.0)


def test_top_k_earliest_k1_is_argmax():
    rise = np.array([0.1, 5.0, 0.2, 0.3, 0.4])
    assert top_k_earliest(rise, 1) == 1


def test_top_k_earliest_k_full_is_zero():
    """When k = n, top-k covers all tokens, so earliest is index 0 (decode from scratch)."""
    rise = np.array([0.1, 5.0, 0.2, 0.3, 0.4])
    assert top_k_earliest(rise, 5) == 0
    assert top_k_earliest(rise, 0) == 0


def test_top_k_earliest_picks_earliest_not_largest():
    rise = np.array([0.0, 3.0, 0.0, 9.0, 0.0])
    assert top_k_earliest(rise, 2) == 1     # top-2 are {3, 1}; earliest is 1


def test_top_k_earliest_ties_break_to_lower_index():
    rise = np.array([2.0, 2.0, 2.0, 0.0, 0.0])
    assert top_k_earliest(rise, 1) == 0


def test_word_start_backtrack_stays_on_word_start():
    assert word_start_backtrack(TOKENS, 2, WORD_START) == 2


def test_word_start_backtrack_walks_left():
    assert word_start_backtrack(TOKENS, 3, WORD_START) == 2


def test_word_start_backtrack_index_zero_is_always_word_start():
    assert word_start_backtrack(TOKENS, 1, WORD_START) == 0
    assert word_start_backtrack([20, 20, 20], 2, WORD_START) == 0


def test_word_start_backtrack_unknown_id_counts_as_word_start():
    """Special tokens outside vocab_size are not in word_start_ids, so treat them as safe boundaries."""
    assert word_start_backtrack([10, 92544, 40], 2, WORD_START, treat_unknown_as_start={92544}) == 1


def test_gate_and_locate_fires_and_locates():
    rise = np.array([0.0, 0.0, 0.0, 6.0, 0.0])
    hit = gate_and_locate(rise, TOKENS, k=1, theta=1.0, word_start_ids=WORD_START)
    assert hit is not None
    i, j, stat = hit
    assert (i, j) == (3, 2)             # triggered at 3, backtracks to word-start 2
    assert stat == pytest.approx(6.0)


def test_gate_and_locate_does_not_fire_below_theta():
    rise = np.array([0.0, 0.0, 0.0, 0.5, 0.0])
    assert gate_and_locate(rise, TOKENS, k=1, theta=1.0, word_start_ids=WORD_START) is None


def test_locate_top_k_returns_argmax_below_theta():
    rise = np.array([0.0, 0.0, 0.0, 0.5, 0.0])
    located = locate_top_k(rise, TOKENS, k=1, word_start_ids=WORD_START)
    assert located is not None
    i, j, stat = located
    assert (i, j) == (3, 2)
    assert stat == pytest.approx(0.5)


def test_gate_is_strictly_greater():
    rise = np.zeros(5)
    assert gate_and_locate(rise, TOKENS, k=1, theta=0.0, word_start_ids=WORD_START) is None


def test_gate_and_locate_k_full_degenerates_to_baseline():
    """k = n: full-sentence mean gate with cutoff 0 (matches LiveStar baseline)."""
    rise = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    hit = gate_and_locate(rise, TOKENS, k=0, theta=0.5, word_start_ids=WORD_START)
    assert hit is not None
    i, j, stat = hit
    assert (i, j) == (0, 0)
    assert stat == pytest.approx(1.0)


def test_gate_and_locate_empty_caption_returns_none():
    assert gate_and_locate(np.array([]), [], k=1, theta=0.0, word_start_ids=WORD_START) is None


def test_gate_and_locate_rejects_length_mismatch():
    with pytest.raises(ValueError):
        gate_and_locate(np.zeros(4), TOKENS, k=1, theta=0.0, word_start_ids=WORD_START)


# --- score_mask: hiding special tokens from the gate ------------------------
#
# The scored span is the caption plus its terminating <|im_end|>, so without a
# mask the gate can fire on the model doubting where the caption STOPS. The mask
# has to hide those positions from the statistic and the argmax while leaving
# them in token_ids, because j indexes the full caption and the forced prefix is
# ids[:j].

def test_mask_hides_a_spiking_final_token():
    rise = np.array([0.1, 0.1, 0.1, 9.0])       # the spike is the last token
    ids = [10, 11, 12, 92542]
    starts = {10, 11, 12}
    unmasked = gate_and_locate(rise, ids, 1, 1.0, starts, treat_unknown_as_start={92542})
    assert unmasked is not None and unmasked[0] == 3
    masked = gate_and_locate(rise, ids, 1, 1.0, starts, treat_unknown_as_start={92542},
                               score_mask=[True, True, True, False])
    assert masked is None, "0.1 is below theta once the spike is hidden"


def test_mask_leaves_j_indexing_the_full_caption():
    rise = np.array([0.1, 5.0, 0.1, 9.0])       # real content spike at 1, end spike at 3
    ids = [10, 11, 12, 92542]
    starts = {10, 11, 12}
    hit = gate_and_locate(rise, ids, 1, 1.0, starts, treat_unknown_as_start={92542},
                            score_mask=[True, True, True, False])
    assert hit is not None
    i, j, stat = hit
    assert i == 1, "argmax must land on the content spike, not the hidden one"
    assert j == 1, "j is an index into the full caption, not into the masked subarray"
    assert stat == pytest.approx(5.0)


def test_mask_none_is_the_old_behaviour():
    rise = np.array([0.2, 0.4, 0.9, 0.3])
    ids = [10, 11, 12, 13]
    starts = {10, 11, 12, 13}
    for k in (1, 2, 4):
        a = gate_and_locate(rise, ids, k, 0.0, starts)
        b = gate_and_locate(rise, ids, k, 0.0, starts, score_mask=[True] * 4)
        assert a == b


def test_k_applies_to_the_scored_positions_not_the_raw_span():
    # 4 tokens, one masked. k=3 must average the 3 largest of the 3 VISIBLE
    # rises, not pad with the hidden one.
    rise = np.array([1.0, 2.0, 3.0, 100.0])
    ids = [10, 11, 12, 92542]
    hit = gate_and_locate(rise, ids, 3, 0.0, {10, 11, 12}, treat_unknown_as_start={92542},
                            score_mask=[True, True, True, False])
    assert hit is not None and hit[2] == pytest.approx(2.0)


def test_all_positions_masked_does_not_fire():
    rise = np.array([9.0, 9.0])
    assert gate_and_locate(rise, [92542, 92543], 1, 0.0, set(),
                             score_mask=[False, False]) is None


def test_mask_length_mismatch_is_an_error():
    with pytest.raises(ValueError, match="score_mask"):
        gate_and_locate(np.array([0.1, 0.2]), [10, 11], 1, 0.0, {10, 11},
                          score_mask=[True])
