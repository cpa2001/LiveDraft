"""Compare fused temporal greedy verification against the native sampler."""
import os
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_TEMPORAL_GPU_TESTS") != "1",
    reason="explicit GPU allocation required")


@pytest.fixture(scope="module")
def sampler_components():
    torch = pytest.importorskip("torch")
    from vllm.v1.sample.ops import bad_words
    from vllm.v1.sample.rejection_sampler import RejectionSampler
    from vllm.v1.sample.sampler import Sampler
    if not hasattr(bad_words, "sample_temporal_greedy"):
        pytest.skip("requires the optimized isolated temporal runtime")
    return torch, bad_words.sample_temporal_greedy, RejectionSampler(Sampler("processed_logprobs"))


def sampling_case(torch, vocab, k, accepted, dtype, penalties):
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
    device = torch.device("cuda")
    draft = [2 + i % 4 for i in range(k)]
    meta = SpecDecodeMetadata.make_dummy([draft], device)
    meta.target_logits_indices = torch.arange(k, dtype=torch.int32, device=device)
    meta.bonus_logits_indices = torch.tensor([k], dtype=torch.int32, device=device)
    meta.logits_indices = torch.arange(k + 1, dtype=torch.int32, device=device)
    tensor = lambda values: torch.tensor(values, dtype=torch.float32, device=device)
    sampling = SamplingMetadata(
        temperature=None, all_greedy=True, all_random=False,
        top_p=None, top_k=None, generators={}, max_num_logprobs=None,
        no_penalties=False,
        prompt_token_ids=torch.tensor([[1, 1, 2, 3, vocab]], dtype=torch.int64, device=device),
        repetition_penalties=tensor([penalties[0]]),
        presence_penalties=tensor([penalties[1]]),
        frequency_penalties=tensor([penalties[2]]),
        output_token_ids=[[2, 2, 4, -1]], allowed_token_ids_mask=None,
        bad_words_token_ids={0: [[vocab - 1]]}, logitsprocs=LogitsProcessors(),
        spec_token_ids=[draft])
    torch.manual_seed(19 + accepted)
    logits = torch.randn(k + 1, vocab, device=device, dtype=dtype)
    for row in range(k + 1):
        selected = draft[row] if row < accepted else 9
        logits[row, selected] = 30
        logits[row, vocab - 1] = 100  # The banned token must never win.
    return logits, sampling, meta


@pytest.mark.parametrize("vocab", [17, 2051, 248320])
@pytest.mark.parametrize("k,accepted", [(1, 0), (1, 1), (4, 0), (4, 1), (4, 3), (4, 4)])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("penalties", [(1.05, 0., 0.), (.8, .3, -.2)])
def test_fused_greedy_matches_native(sampler_components, vocab, k, accepted, dtype, penalties):
    torch, fast, reference = sampler_components
    logits, sampling, meta = sampling_case(torch, vocab, k, accepted, getattr(torch, dtype), penalties)
    expected = reference(meta, None, logits.clone(), sampling).sampled_token_ids
    actual = fast(logits.clone(), sampling, meta)
    assert actual is not None
    torch.testing.assert_close(actual.sampled_token_ids, expected, rtol=0, atol=0)


@pytest.mark.parametrize("nan", [False, True])
def test_fused_greedy_ties_choose_first_id(sampler_components, nan):
    torch, fast, reference = sampler_components
    logits, sampling, meta = sampling_case(torch, 2051, 4, 0, torch.float32, (1., 0., 0.))
    logits.zero_()
    if nan:
        logits[:, 1000] = float("nan")
        logits[:, 2000] = float("nan")
    expected = reference(meta, None, logits.clone(), sampling).sampled_token_ids
    actual = fast(logits.clone(), sampling, meta)
    torch.testing.assert_close(actual.sampled_token_ids, expected, rtol=0, atol=0)


@pytest.mark.parametrize("changes", [
    {"all_greedy": False}, {"max_num_logprobs": 0},
    {"bad_words_token_ids": {0: [[2, 3]]}}, {"no_penalties": True},
    {"logitsprocs": NS(non_argmax_invariant=[object()])},
])
def test_unsupported_sampling_policy_uses_native(sampler_components, changes):
    torch, fast, _ = sampler_components
    logits, sampling, meta = sampling_case(torch, 17, 4, 0, torch.float32, (1.05, 0., 0.))
    assert fast(logits, replace(sampling, **changes), meta) is None


def test_penalty_rounding_preserves_near_tie_winners(sampler_components):
    """One-ULP cases expose different division/rounding in fused penalties."""
    torch, fast, reference = sampler_components
    from vllm.v1.sample.ops.penalties import apply_all_penalties
    logits, sampling, meta = sampling_case(torch, 2051, 4, 0, torch.float32, (1.05, 0., 0.))
    for raw_value in [.031, .9, 1.2345, 9.3, -.031, -.9, -1.2345, -9.3]:
        for direction in [-1, 0, 1]:
            logits.fill_(-100)
            logits[:, 2] = raw_value
            processed = apply_all_penalties(
                logits[:1].clone(), sampling.prompt_token_ids,
                sampling.presence_penalties, sampling.frequency_penalties,
                sampling.repetition_penalties, sampling.output_token_ids)
            competitor = processed[0, 2].clone()
            if direction:
                competitor = torch.nextafter(competitor, torch.full_like(
                    competitor, float("inf") if direction > 0 else -float("inf")))
            logits[:, 1025] = competitor
            expected = reference(meta, None, logits.clone(), sampling).sampled_token_ids
            actual = fast(logits.clone(), sampling, meta)
            torch.testing.assert_close(actual.sampled_token_ids, expected, rtol=0, atol=0)
