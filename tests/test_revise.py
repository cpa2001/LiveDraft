import copy

import pytest

from evaluate.vllm_eval.derive_revise import derive_rows
from revise import FireEvent, fold, temporal_evidence, to_result


def verified(candidate=(1, 2, 3, 4), target=(1, 2, 9), **kw):
    result = dict(token_ids=list(target), finish_reason="stop",
                  speculative_decoding=dict(method="temporal_gpu",
                      source_draft_tokens=len(candidate), num_draft_tokens=3,
                      num_accepted_draft_tokens=1))
    result.update(kw)
    return temporal_evidence(candidate, result, 64)


def test_historical_fold_and_timestamp_semantics():
    fires = [FireEvent(0, "A", "birth"), FireEvent(3, "B", "scored", .171),
             FireEvent(7, "C", "context_mismatch"), FireEvent(11, "D", "scored", 0)]
    original = copy.deepcopy(fires)
    folded = fold(fires, .1)
    assert to_result(folded) == [(0, "B"), (7, "C"), (11, "D")]
    assert to_result(folded, "final") == [(3, "B"), (7, "C"), (11, "D")]
    assert folded[0].n_revisions == 1
    assert fires == original
    assert len(fold(fires, None)) == len(fires)
    assert len(fold(fires, 0)) == 2  # fallback still appends, zero scored revises


@pytest.mark.parametrize("ratio", [-1, 1.01, float("nan"), float("inf")])
def test_bad_threshold_rejected_even_for_empty_input(ratio):
    with pytest.raises(ValueError):
        fold([], ratio)


@pytest.mark.parametrize("reason,ratio", [("scored", None), ("birth", .2), ("unknown", None)])
def test_reason_evidence_must_agree(reason, ratio):
    with pytest.raises(ValueError):
        fold([FireEvent(0, "A", "birth"), FireEvent(1, "B", reason, ratio)], .1)


def test_native_target_prefix_includes_normal_and_bonus_decisions():
    e = verified()
    assert e["target_match_prefix"] == 2
    assert e["target_match_fraction"] == .5
    assert e["target_match_fraction"] != 1 / 3  # native block acceptance
    assert verified(target=(9,))["target_match_fraction"] == 0
    assert verified(target=(1, 2, 3, 4, 5))["target_match_fraction"] == 1


def test_eos_and_generation_budget_are_part_of_candidate():
    assert verified(candidate=(1, 2, 99), target=(1, 2, 99))["target_match_fraction"] == 1
    result = dict(token_ids=[1, 2], finish_reason="length",
                  speculative_decoding=dict(method="temporal_gpu", source_draft_tokens=4))
    e = temporal_evidence((1, 2, 3, 4), result, 2)
    assert e["candidate_tokens"] == 2 and e["target_match_fraction"] == 1
    assert e["source_candidate_tokens"] == 4


@pytest.mark.parametrize("kwargs", [dict(speculative_decoding=None),
    dict(speculative_decoding=dict(method="ngram_gpu", source_draft_tokens=4)),
    dict(finish_reason="abort"), dict(token_ids=[1, 2])])
def test_no_vanilla_or_unverified_prefix_substitution(kwargs):
    with pytest.raises(ValueError):
        verified(**kwargs)


def test_derive_preserves_raw_and_refuses_tampered_evidence():
    evidence = verified()
    rows = [dict(video_id="v", schema="source_seconds_emissions_v1", fires=[
        dict(source_seconds=.25, caption="A", revise_evidence=dict(reason="birth", ratio=None, evidence=None)),
        dict(source_seconds=1.25, caption="B", revise_evidence=dict(reason="scored", ratio=.5, evidence=evidence))])]
    before = copy.deepcopy(rows)
    result = derive_rows(rows, .1)
    assert result[0]["result"] == [(.25, "B")]
    assert result[0]["fires"] == before[0]["fires"] and rows == before
    result[0]["fires"][0]["caption"] = "mutated"
    assert rows == before
    rows[0]["fires"][1]["revise_evidence"]["evidence"]["target_match_fraction"] = .9
    with pytest.raises(ValueError, match="disagree"):
        derive_rows(rows, .1)


def test_derive_ordinary_fires_without_provenance_rejected():
    with pytest.raises(ValueError, match="provenance"):
        derive_rows([dict(fires=[dict(source_seconds=0, caption="A")])], .1)


def test_revise_scorer_counts_views_not_raw_fires_and_preserves_fractions():
    from evaluate.vllm_eval.score_revise import score_records
    gt = {"v": [(0., 1., "first"), (1., 2., "second")]}
    row = dict(video_id="v", schema="livedraft_revise_v1", utterances=[
        dict(t_start=.25, t_final=1.25, text="new")], fires=[
        dict(source_seconds=.25, caption="old"), dict(source_seconds=1.25, caption="new")])
    start = score_records([row], gt, "start")["summary"]
    final = score_records([row], gt, "final")["summary"]
    assert start["n_responses"] == final["n_responses"] == 1
    assert start["TimCover"] == final["TimCover"] == .5
    assert start["TimDiff_released"] == final["TimDiff_released"] == .625
    row["schema"] = "source_seconds_emissions_v1"
    assert score_records([row], gt)["summary"]["TimCover"] == 1.
