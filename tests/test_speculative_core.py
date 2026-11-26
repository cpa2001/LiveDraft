import os
import sys

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from transformers import GenerationConfig, LogitsProcessorList
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor
from transformers.generation.stopping_criteria import (
    EosTokenCriteria, MaxLengthCriteria, MaxTimeCriteria, StoppingCriteriaList,
)

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "inference"))

from speculative_core import (decode_policy_matches, greedy_prefix_oracle,  # noqa: E402
                              make_decode_policy_key, make_prompt_key,
                              processed_greedy_prefix_oracle,
                              prompt_keys_match)


def _logits(rows, vocab=8):
    out = torch.full((len(rows), vocab), -10.0)
    for i, scores in enumerate(rows):
        for token_id, score in scores.items():
            out[i, token_id] = score
    return out


def test_first_token_mismatch_accepts_nothing():
    got = greedy_prefix_oracle([1, 2], _logits([{3: 4.0}, {2: 4.0}]))
    assert got["accepted_tokens"] == 0
    assert got["rejected_at"] == 0
    assert got["rejection_target_id"] == 3
    assert got["all_accepted"] is False


def test_middle_mismatch_accepts_only_contiguous_prefix():
    got = greedy_prefix_oracle(
        [1, 2, 3], _logits([{1: 5.0}, {2: 5.0}, {4: 5.0, 3: 4.0}]))
    assert got["accepted_tokens"] == 2
    assert got["accepted_fraction"] == pytest.approx(2 / 3)
    assert got["rejected_at"] == 2
    assert got["rejection_target_id"] == 4
    assert got["rejection_margin"] == pytest.approx(1.0)


def test_all_tokens_can_be_accepted():
    got = greedy_prefix_oracle(
        [1, 2, 3], _logits([{1: 5.0}, {2: 5.0}, {3: 5.0}]))
    assert got["accepted_tokens"] == 3
    assert got["all_accepted"] is True
    assert got["rejected_at"] is None


def test_repetition_penalty_matches_generation_shadow_semantics():
    # At position 1 raw top-1 repeats token 1.  Vanilla generation penalises
    # that already-generated token, making candidate token 2 the true top-1.
    rows = [{1: 10.0}, {1: 10.0, 2: 8.0}]
    without = greedy_prefix_oracle([1, 2], _logits(rows),
                                    repetition_penalty=1.0)
    with_penalty = greedy_prefix_oracle([1, 2], _logits(rows),
                                         repetition_penalty=2.0)
    assert without["accepted_tokens"] == 1
    assert with_penalty["accepted_tokens"] == 2


def test_accepted_eos_stops_the_candidate():
    got = greedy_prefix_oracle(
        [1, 7], _logits([{1: 5.0}, {7: 5.0}]), eos_token_ids={7})
    assert got["accepted_tokens"] == 2
    assert got["accepted_eos"] is True
    assert got["all_accepted"] is True


def test_empty_candidate_is_well_defined():
    got = greedy_prefix_oracle([], torch.empty((0, 8)))
    assert got["candidate_tokens"] == 0
    assert got["accepted_tokens"] == 0
    assert got["all_accepted"] is True


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        greedy_prefix_oracle([1], torch.empty((2, 8)))


def test_non_positive_repetition_penalty_is_rejected_when_applied():
    with pytest.raises(ValueError, match="strictly positive"):
        greedy_prefix_oracle([1, 2], _logits([{1: 5.0}, {2: 5.0}]),
                             repetition_penalty=0.0)


def test_runtime_oracle_uses_the_actual_processor_and_reports_all_margins():
    rows = [{1: 10.0, 4: 3.0}, {1: 10.0, 2: 8.0}, {3: 7.0, 4: 6.5}]
    processors = LogitsProcessorList([
        RepetitionPenaltyLogitsProcessor(2.0)
    ])
    got = processed_greedy_prefix_oracle(
        [1, 2], _logits(rows[:2]), processors,
        bonus_logits=_logits(rows[2:])[0],
    )

    assert got["target_match_prefix"] == 2
    assert got["processed_target_ids"] == [1, 2]
    assert got["min_accepted_margin"] == pytest.approx(3.0)
    assert got["min_accepted_margin_pos"] == 1
    assert got["bonus_target_id"] == 3
    assert got["bonus_margin"] == pytest.approx(0.5)


def test_runtime_oracle_discards_teacher_forced_decisions_after_mismatch():
    got = processed_greedy_prefix_oracle(
        [1, 2, 3],
        _logits([{1: 5.0}, {4: 5.0}, {3: 5.0}]),
        LogitsProcessorList(),
    )
    assert got["target_match_prefix"] == 1
    assert got["processed_target_ids"] == [1, 4]
    assert got["rejected_at"] == 1
    assert got["rejection_target_id"] == 4


def test_runtime_oracle_uses_vanilla_argmax_tie_breaking(monkeypatch):
    original_topk = torch.topk

    def reverse_topk_indices(values, *args, **kwargs):
        result = original_topk(values, *args, **kwargs)
        return SimpleNamespace(
            values=result.values,
            indices=result.indices.flip(-1),
        )

    monkeypatch.setattr(torch, "topk", reverse_topk_indices)
    logits = torch.tensor([[0.0, 5.0, 5.0, 0.0]])
    vanilla_id = int(torch.argmax(logits, dim=-1)[0])
    got = processed_greedy_prefix_oracle(
        [vanilla_id], logits, LogitsProcessorList()
    )
    assert got["processed_target_ids"] == [vanilla_id]
    assert got["target_match_prefix"] == 1
    assert got["min_accepted_margin"] == 0.0


def test_prompt_key_binds_visual_provenance_separately_from_token_ids():
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.ones_like(ids)
    common = dict(
        session_uid="video-a", prompt_ids=ids, attention_mask=mask,
        frame_ids=[0, 1], num_patches=[1, 1], template_name="internvl2_5",
    )
    gate = make_prompt_key(
        **common, visual_feature_keys=["video-a:0:0", "video-a:1:0"]
    )
    speak = make_prompt_key(
        **common, visual_feature_keys=["video-a:0:0", "video-a:1:1"]
    )
    matched, fields = prompt_keys_match(gate, speak)
    assert matched is False
    assert fields["prompt_ids"] is True
    assert fields["visual_features"] is False
    assert gate.digest != speak.digest


def test_policy_key_accepts_only_the_captured_vanilla_greedy_policy():
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.05,
            bos_token_id=1, eos_token_id=7, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([
            RepetitionPenaltyLogitsProcessor(1.05)
        ]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=32)
        ]),
        input_ids_seq_length=1,
        generation_shadow_ids=torch.tensor([[1]]),
    )
    policy = make_decode_policy_key(capture)
    matched, fields = decode_policy_matches(
        dict(num_beams=1, repetition_penalty=1.05,
             eos_token_id=7, max_new_tokens=32),
        policy,
    )
    assert matched is True and all(fields.values())

    capture.generation_shadow_ids = torch.tensor([[1, 2]])
    mismatched, fields = decode_policy_matches(
        dict(num_beams=1, repetition_penalty=1.05,
             eos_token_id=7, max_new_tokens=32),
        make_decode_policy_key(capture),
    )
    assert mismatched is False
    assert fields["generation_shadow"] is False


def test_policy_key_accepts_a_real_prompt_shadow_not_only_livestars_dummy():
    # Verify decode_policy_matches accepts full-prompt generation shadows
    # (input_ids-routed backends) as well as empty/BOS shadows.
    prompt = list(range(100, 2100))  # synthetic ~2000-token prompt
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.05,
            bos_token_id=1, eos_token_id=None, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([
            RepetitionPenaltyLogitsProcessor(1.05)
        ]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=len(prompt) + 32)
        ]),
        input_ids_seq_length=len(prompt),
        generation_shadow_ids=torch.tensor([prompt]),
    )
    matched, fields = decode_policy_matches(
        dict(num_beams=1, repetition_penalty=1.05, max_new_tokens=32),
        make_decode_policy_key(capture),
    )
    assert matched is True and all(fields.values())

    # A corrupted real-prompt-shaped capture (declared length disagrees with
    # the array's actual length) still fails closed -- the one thing the
    # length-only fallback can verify without knowing the real prompt's
    # content stays enforced regardless of shadow size.
    capture.input_ids_seq_length = len(prompt) - 1
    mismatched, fields = decode_policy_matches(
        dict(num_beams=1, repetition_penalty=1.05, max_new_tokens=32),
        make_decode_policy_key(capture),
    )
    assert mismatched is False
    assert fields["generation_shadow"] is False


def test_policy_key_catches_a_routing_desync_when_prompt_ids_is_supplied():
    # When prompt_ids is supplied, a same-length shadow with mismatched tokens
    # must fail validation.
    prompt = list(range(100, 2100))
    desynced_shadow = [0] * len(prompt)  # right length, wrong content
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.05,
            bos_token_id=1, eos_token_id=None, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([
            RepetitionPenaltyLogitsProcessor(1.05)
        ]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=len(prompt) + 32)
        ]),
        input_ids_seq_length=len(desynced_shadow),
        generation_shadow_ids=torch.tensor([desynced_shadow]),
    )
    requested = dict(num_beams=1, repetition_penalty=1.05, max_new_tokens=32)
    policy = make_decode_policy_key(capture)

    # Without prompt_ids, this desync is invisible (documents the fallback's
    # known limit, not a desired outcome).
    passes_without_prompt_ids, fields = decode_policy_matches(requested, policy)
    assert passes_without_prompt_ids is True
    assert fields["generation_shadow"] is True

    # With prompt_ids, the same desynced capture is caught.
    caught, fields = decode_policy_matches(requested, policy, prompt_ids=prompt)
    assert caught is False
    assert fields["generation_shadow"] is False

    # The genuinely faithful shadow (equal to prompt_ids) still passes, and
    # a tensor prompt_ids (the real call sites' own shape, (1, N)) is
    # accepted the same as a plain list -- streaming_infer.py passes
    # PreparedChatGeneration.input_ids directly, never pre-flattened.
    capture.generation_shadow_ids = torch.tensor([prompt])
    capture.input_ids_seq_length = len(prompt)
    faithful, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture),
        prompt_ids=torch.tensor([prompt], dtype=torch.long),
    )
    assert faithful is True and all(fields.values())

    # LiveStar's trivial placeholder still passes even when prompt_ids is
    # supplied (the real invariant is "one of the shapes a faithful capture
    # can produce", and inputs_embeds-routed real calls faithfully produce
    # the trivial one, not the prompt).
    capture.generation_shadow_ids = torch.zeros((1, 0), dtype=torch.long)
    capture.input_ids_seq_length = 0
    trivial, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture), prompt_ids=prompt,
    )
    assert trivial is True and all(fields.values())


def test_policy_key_catches_a_trivial_shadow_declared_as_input_ids_routing():
    # A capture declaring shadow_routing="input_ids" with an empty/BOS shadow
    # must fail even without prompt_ids.
    prompt = list(range(100, 2100))
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            bos_token_id=1, eos_token_id=None, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=32)
        ]),
        input_ids_seq_length=0,
        generation_shadow_ids=torch.zeros((1, 0), dtype=torch.long),
        shadow_routing="input_ids",
    )
    requested = dict(num_beams=1, max_new_tokens=32)

    # Caught even with no prompt_ids supplied -- the declaration alone is
    # enough to know a trivial shadow is wrong here.
    caught, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture))
    assert caught is False
    assert fields["generation_shadow"] is False

    # Also caught with prompt_ids supplied (the exact-match branch).
    caught, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture), prompt_ids=prompt)
    assert caught is False
    assert fields["generation_shadow"] is False

    # The genuinely faithful shadow (the real prompt) passes, whether or
    # not prompt_ids is supplied to compare it against.
    capture.generation_shadow_ids = torch.tensor([prompt])
    capture.input_ids_seq_length = len(prompt)
    with_prompt_ids, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture), prompt_ids=prompt)
    assert with_prompt_ids is True and all(fields.values())
    without_prompt_ids, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture))
    assert without_prompt_ids is True and all(fields.values())


def test_policy_key_catches_a_non_trivial_shadow_declared_as_inputs_embeds_routing():
    # The other direction of the same desync class: a capture declaring
    # "inputs_embeds" (LiveStar's real routing) whose shadow is not the
    # trivial placeholder must also fail -- the declaration is checked both
    # ways, not merely used to permit a large shadow for the other backend.
    prompt = list(range(100, 2100))
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            bos_token_id=1, eos_token_id=None, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=len(prompt) + 32)
        ]),
        input_ids_seq_length=len(prompt),
        generation_shadow_ids=torch.tensor([prompt]),
        shadow_routing="inputs_embeds",
    )
    requested = dict(num_beams=1, max_new_tokens=32)
    caught, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture))
    assert caught is False
    assert fields["generation_shadow"] is False

    # LiveStar's genuine trivial shadow still passes when declared.
    capture.generation_shadow_ids = torch.tensor([[1]])
    capture.input_ids_seq_length = 1
    ok, fields = decode_policy_matches(
        requested, make_decode_policy_key(capture))
    assert ok is True and all(fields.values())


def test_policy_key_treats_an_unrequested_eos_as_the_models_own_default():
    # When eos_token_id is omitted from the request, allow the model default.
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            bos_token_id=1, eos_token_id=[151645, 151643], max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=32),
            EosTokenCriteria(eos_token_id=[151645, 151643]),
        ]),
        input_ids_seq_length=0,
        generation_shadow_ids=torch.zeros((1, 0), dtype=torch.long),
    )
    matched, fields = decode_policy_matches(
        dict(num_beams=1, max_new_tokens=32),  # no eos_token_id key at all
        make_decode_policy_key(capture),
    )
    assert matched is True and all(fields.values())

    # An eos that is explicitly requested is still checked exactly.
    mismatched, fields = decode_policy_matches(
        dict(num_beams=1, max_new_tokens=32, eos_token_id=7),
        make_decode_policy_key(capture),
    )
    assert mismatched is False
    assert fields["eos"] is False


def test_policy_key_accepts_an_eos_token_criterion_alongside_max_length():
    # Accept both MaxLengthCriteria and EosTokenCriteria together.
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            bos_token_id=1, eos_token_id=7, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=32),
            EosTokenCriteria(eos_token_id=7),
        ]),
        input_ids_seq_length=1,
        generation_shadow_ids=torch.tensor([[1]]),
    )
    matched, fields = decode_policy_matches(
        dict(num_beams=1, eos_token_id=7, max_new_tokens=32),
        make_decode_policy_key(capture),
    )
    assert matched is True and all(fields.values())


def test_policy_key_still_fails_closed_on_an_unexpected_stopping_criterion():
    # The entire justification for widening "stopping" from an exact tuple
    # to an allow-list is that it must still reject anything outside
    # {MaxLengthCriteria, EosTokenCriteria} -- e.g. MaxTimeCriteria, which
    # transformers' own _get_stopping_criteria would only add if max_time
    # were set (never true for this codebase's greedy, budget-bound decode).
    capture = SimpleNamespace(
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            bos_token_id=1, eos_token_id=None, max_new_tokens=32,
        ),
        logits_processor=LogitsProcessorList([]),
        stopping_criteria=StoppingCriteriaList([
            MaxLengthCriteria(max_length=32),
            MaxTimeCriteria(max_time=10.0),
        ]),
        input_ids_seq_length=1,
        generation_shadow_ids=torch.tensor([[1]]),
    )
    mismatched, fields = decode_policy_matches(
        dict(num_beams=1, max_new_tokens=32),
        make_decode_policy_key(capture),
    )
    assert mismatched is False
    assert fields["stopping"] is False
