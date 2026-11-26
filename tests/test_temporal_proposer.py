"""Temporal prefix boundaries; GPU checks require RUN_TEMPORAL_GPU_TESTS=1.

The GPU kernel must return only unconsumed caption IDs after a matching prefix,
and never resume drafting after a rejection. These tests do not load a model.
"""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
proposer = pytest.importorskip("livestar_vllm_service.temporal_proposer")


@pytest.fixture(scope="module")
def qwen3_model_path() -> str:
    """Use only the explicitly configured local tokenizer and config."""
    model: str | None = os.environ.get("QWEN3_MODEL_PATH")
    if not model:
        pytest.skip("set QWEN3_MODEL_PATH to a local model/config directory")
    if not Path(model).is_dir():
        pytest.fail(f"QWEN3_MODEL_PATH is not a directory: {model}")
    return model


@pytest.mark.parametrize(
    "draft,emitted,expected",
    [
        ([1, 2, 3, 4], [1], [2, 3]),
        ([1, 2, 3, 4], [1, 2, 3], [4]),
        ([1, 2, 3], [9], []),
        ([1, 2, 3], [1, 9, 3], []),
        ([1, 2], [1, 2], []),
        ([1], [1, 2], []),
        ([], [1], []),
        ([1, 2], [], []),
    ],
)
def test_prefix_reference(draft, emitted, expected):
    assert proposer.propose_reference(draft, emitted, 2) == expected


def test_native_configuration_keeps_async_and_has_no_draft_model():
    from typing import get_args

    from vllm.config import SchedulerConfig, SpeculativeConfig, VllmConfig
    from vllm.config.speculative import SpeculativeMethod

    if "temporal_gpu" not in get_args(SpeculativeMethod):
        pytest.skip("requires the isolated temporal vLLM patch")
    spec = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=8)
    config = VllmConfig(
        speculative_config=spec,
        scheduler_config=SchedulerConfig(
            max_num_seqs=1,
            async_scheduling=True,
            max_model_len=8192,
            is_encoder_decoder=False,
        ),
    )
    assert config.scheduler_config.async_scheduling is True
    assert spec.draft_model_config is spec.target_model_config
    assert spec.uses_gpu_token_proposer() and not spec.use_ngram_gpu()
    with pytest.raises(ValueError, match="standard rejection"):
        SpeculativeConfig(
            method="temporal_gpu",
            num_speculative_tokens=8,
            rejection_sample_method="synthetic",
        )


@pytest.mark.parametrize(
    "model_type", ["qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"]
)
def test_qwen35_family_is_accepted_by_the_temporal_runtime(model_type):
    """Gameworld serves the MoE and text-only variants, not just qwen3_5.

    The proposer only reads request tokens, so every Qwen3.5 model type takes
    the same drafting path instead of being rejected by name.
    """
    assert proposer.supports_temporal_model(NS(model_type=model_type))


@pytest.mark.parametrize("model_type", ["llama", "qwen3_next", "internvl_chat"])
def test_unlisted_model_is_rejected_by_the_temporal_runtime(model_type):
    hf = NS(model_type=model_type)
    if model_type == "internvl_chat":
        hf = NS(model_type=model_type, get_text_config=lambda: NS(model_type="qwen2"))
    assert not proposer.supports_temporal_model(hf)


def test_qwen3_vl_and_internvl2_stay_supported():
    assert proposer.supports_temporal_model(NS(model_type="qwen3_vl"))
    internvl = NS(model_type="internvl_chat", get_text_config=lambda: NS(model_type="internlm2"))
    assert proposer.supports_temporal_model(internvl)

def test_async_scheduler_counts_verified_drafts_but_rolls_back_reserved_slots(
        qwen3_model_path):
    from vllm.v1.outputs import ModelRunnerOutput

    if "num_verified_draft_tokens" not in ModelRunnerOutput.__dataclass_fields__:
        pytest.skip("requires the isolated temporal vLLM patch")
    # Reuse the pinned vLLM scheduler fixtures; no weights or GPU execution.
    from tests.v1.core.utils import create_requests, create_scheduler

    scheduler = create_scheduler(
        model=qwen3_model_path,
        num_speculative_tokens=4,
        speculative_method="temporal_gpu",
        async_scheduling=True,
        max_num_seqs=1,
        skip_tokenizer_init=False,
        max_model_len=8192,
        per_request_spec_decode_metrics="detailed",
    )
    req = create_requests(1, num_tokens=16, max_tokens=64)[0]
    req.sampling_params.extra_args = {"livestar_temporal_draft": [7, 8, 9, 10, 12, 13]}
    scheduler.add_request(req)
    rid = req.request_id

    def step(ids, verified=None):
        scheduled = scheduler.schedule()
        allocated = len(scheduled.scheduled_spec_decode_tokens.get(rid, ()))
        result = ModelRunnerOutput(
            req_ids=[rid],
            req_id_to_index={rid: 0},
            sampled_token_ids=[ids],
            num_verified_draft_tokens=verified,
        )
        scheduler.update_from_output(scheduled, result)
        assert req.num_output_placeholders == 0
        return allocated

    step([7])
    assert step([8, 9, 10], {rid: 2}) == 4  # 2 real drafts + 2 trimmed slots
    assert step([11], {rid: 0}) == 4  # prefix still matched: slots reserved, none valid
    # Output 11 != draft 12: the GPU proposer never drafts again, so the
    # scheduler stops reserving (no per-step valid-count wait either).
    assert step([14]) == 0
    assert step([15]) == 0
    metrics = req.spec_decode_metrics.to_dict()
    assert metrics["num_draft_tokens"] == 2
    assert metrics["num_accepted_draft_tokens"] == 2
    assert metrics["num_spec_steps"] == 1
    assert metrics["per_step_drafted"] == [2]
    assert req.num_computed_tokens == 22  # prompt + all output except last token


gpu = pytest.mark.skipif(
    os.environ.get("RUN_TEMPORAL_GPU_TESTS") != "1",
    reason="explicit GPU kernel test opt-in required",
)


@gpu
@pytest.mark.parametrize("k", [1, 8, 128])
def test_gpu_prefix_checks_match_reference_across_history_and_current_tokens(k):
    # Long prefixes cross warp boundaries; correction tokens must disable reuse.
    cases = [
        ([7, 8, 9, 10], [], [7]),
        ([7, 8, 9, 10], [7], [8, 9]),
        ([7, 8, 9, 10], [7], [8, 99]),
        ([7, 8, 9, 10], [99, 8], [9]),
        ([7, 8], [], [99]),
        ([7, 8], [], []),
        ([7, 8], [7], [8]),
        ([], [], [7]),
        (list(range(512)), list(range(400)), list(range(400, 409))),
    ]
    n, width, prompt_len = len(cases), 1024, 23
    history = torch.full((n, width), -1, device="cuda", dtype=torch.int32)
    drafts = torch.full((n, 512), -1, device="cuda", dtype=torch.int32)
    sampled = torch.full((n, 129), -1, device="cuda", dtype=torch.int32)
    for i, (draft, prior, current) in enumerate(cases):
        drafts[i, : len(draft)] = torch.tensor(draft, device="cuda", dtype=torch.int32)
        history[i, prompt_len : prompt_len + len(prior)] = torch.tensor(
            prior, device="cuda", dtype=torch.int32
        )
        sampled[i, : len(current)] = torch.tensor(
            current, device="cuda", dtype=torch.int32
        )

    def tensor(xs):
        return torch.tensor(xs, device="cuda", dtype=torch.int32)

    out = torch.empty((n, k), device="cuda", dtype=torch.int32)
    counts = torch.empty(n, device="cuda", dtype=torch.int32)
    proposer._temporal_propose[(n,)](
        history,
        tensor([prompt_len + len(p) for _, p, _ in cases]),
        sampled,
        tensor([len(c) for _, _, c in cases]),
        drafts,
        tensor([prompt_len] * n),
        tensor([len(d) for d, _, _ in cases]),
        out,
        counts,
        HISTORY_WIDTH=width,
        SAMPLE_WIDTH=129,
        DRAFT_WIDTH=512,
        K=k,
        BLOCK=512,
    )
    for i, (draft, prior, current) in enumerate(cases):
        expected = (
            proposer.propose_reference(draft, prior + current, k) if current else []
        )
        assert counts[i].item() == len(expected)
        assert out[i].tolist() == expected + [-1] * (k - len(expected))
        assert (
            history[i, prompt_len : prompt_len + len(prior + current)].tolist()
            == prior + current
        )


@gpu
@pytest.mark.parametrize("model_type", ["qwen3_vl"])
def test_reused_request_id_refreshes_draft_and_prompt_length(model_type):
    def request(ids, prompt_len):
        return NS(
            prompt_token_ids=[1] * prompt_len,
            sampling_params=NS(
                extra_args={proposer.DRAFT_KEY: ids},
                temperature=0,
                prompt_logprobs=None,
            ),
        )

    runner = NS(
        input_batch=NS(req_ids=["same"], vocab_size=100),
        requests={"same": request([7, 8], 20)},
    )
    config = NS(
        speculative_config=NS(num_speculative_tokens=8),
        model_config=NS(hf_config=NS(model_type=model_type)),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        scheduler_config=NS(max_num_seqs=1),
    )
    p = proposer.TemporalProposerGPU(config, torch.device("cuda"), runner)
    p._refresh_drafts()
    runner.requests["same"] = request([3, 4, 5], 10)
    p._refresh_drafts()
    assert p._draft[0, :4].tolist() == [3, 4, 5, -1]
    assert p._prompt[0].item() == 10
    assert p._length[0].item() == 3


@gpu
def test_context_end_trims_drafts_without_losing_the_current_token():
    def tensor(xs):
        return torch.tensor(xs, dtype=torch.int32, device="cuda")

    history = torch.full((1, 32), -1, dtype=torch.int32, device="cuda")
    draft = tensor([[7, 8, 9] + [-1] * 509])
    out, counts = tensor([[-1] * 8]), tensor([0])
    for previous_end, sampled, expected in [(30, 7, [8]), (31, 8, [])]:
        proposer._temporal_propose[(1,)](
            history,
            tensor([previous_end]),
            tensor([[sampled]]),
            tensor([1]),
            draft,
            tensor([30]),
            tensor([3]),
            out,
            counts,
            HISTORY_WIDTH=32,
            SAMPLE_WIDTH=1,
            DRAFT_WIDTH=512,
            K=8,
            BLOCK=512,
        )
        assert counts.item() == len(expected)
        assert out[0].tolist() == expected + [-1] * (8 - len(expected))
    assert history[0, -2:].tolist() == [7, 8]


@gpu
@pytest.mark.parametrize("width", [1, 9, 129])
def test_fused_sample_bookkeeping_matches_native(width):
    n, vocab = 4, 100
    sampled = torch.full((n, width), -1, dtype=torch.int32, device="cuda")
    sampled[0] = torch.arange(width, device="cuda") % vocab
    sampled[1, 0] = 7
    sampled[2, 0] = 8
    history = torch.full((n, 256), 42, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([15, 16, 17, 18], dtype=torch.int32, device="cuda")
    discard = torch.tensor([False, False, True, False], device="cuda")
    batch = NS(num_reqs=n, vocab_size=vocab)
    obj = proposer.TemporalProposerGPU.__new__(proposer.TemporalProposerGPU)
    obj.device = torch.device("cuda")
    actual = obj.update_token_ids_ngram(sampled, batch, history, lengths, discard)
    expected = proposer.NgramProposerGPU.update_token_ids_ngram(
        obj, sampled, batch, history, lengths, discard)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)


def test_temporal_no_draft_scheduler_never_reserves_slots(qwen3_model_path):
    from typing import get_args

    from vllm.config.speculative import SpeculativeMethod
    if "temporal_gpu" not in get_args(SpeculativeMethod):
        pytest.skip("requires the isolated temporal patch")
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    scheduler = create_scheduler(
        model=qwen3_model_path,
        num_speculative_tokens=4, speculative_method="temporal_gpu",
        async_scheduling=True, max_num_seqs=1, skip_tokenizer_init=False,
        max_model_len=8192, per_request_spec_decode_metrics="detailed")
    req = create_requests(1, num_tokens=16, max_tokens=64)[0]
    scheduler.add_request(req)
    for token in [7, 8, 9]:
        scheduled = scheduler.schedule()
        assert not scheduled.scheduled_spec_decode_tokens
        assert not req.spec_token_ids
        scheduler.update_from_output(scheduled, ModelRunnerOutput(
            req_ids=[req.request_id], req_id_to_index={req.request_id: 0},
            sampled_token_ids=[[token]]))
    assert req.spec_decode_metrics.to_dict()["num_draft_tokens"] == 0


def test_fully_cached_temporal_prefill_has_no_fake_drafts(qwen3_model_path):
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    scheduler = create_scheduler(
        model=qwen3_model_path,
        num_speculative_tokens=8, speculative_method="temporal_gpu",
        async_scheduling=True, max_num_seqs=1, skip_tokenizer_init=False,
        max_model_len=8192, enable_prefix_caching=True, block_size=16)
    for i in range(2):
        req = create_requests(1, num_tokens=17, max_tokens=1, block_size=16)[0]
        req.request_id = "cache-" + str(i)
        scheduler.add_request(req)
        scheduled = scheduler.schedule()
        if i:
            assert scheduled.num_scheduled_tokens[req.request_id] == 1
            assert scheduled.scheduled_new_reqs[0].num_computed_tokens == 16
        assert not scheduled.scheduled_spec_decode_tokens
        scheduler.update_from_output(scheduled, ModelRunnerOutput(
            req_ids=[req.request_id], req_id_to_index={req.request_id: 0},
            sampled_token_ids=[[7]]))


def test_short_decode_graph_restores_exact_one_token_full_graph():
    """K>0 rounds capture sizes to K+1; a no-draft step must still replay FULL(1)."""
    from vllm.config import CUDAGraphMode
    from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

    k = 8
    compilation = NS(max_cudagraph_capture_size=k + 1, cudagraph_capture_sizes=[k + 1],
                     compile_sizes=[])
    config = NS(compilation_config=compilation, lora_config=None,
                scheduler_config=NS(max_num_seqs=1), num_speculative_tokens=k)
    dispatcher = object.__new__(CudagraphDispatcher)
    dispatcher.vllm_config, dispatcher.compilation_config = config, compilation
    dispatcher.uniform_decode_query_len, dispatcher.specialize_lora_count = k + 1, False
    dispatcher.keys_initialized = False
    dispatcher.cudagraph_keys = {CUDAGraphMode.PIECEWISE: set(), CUDAGraphMode.FULL: set()}
    dispatcher.initialize_cudagraph_keys(CUDAGraphMode.FULL_AND_PIECEWISE, k + 1)
    native = dispatcher.dispatch(1, uniform_decode=False)
    assert native[0] == CUDAGraphMode.PIECEWISE and native[1].num_tokens == k + 1

    owner = NS(k=k)
    proposer.TemporalProposerGPU.add_short_decode_graphs(
        owner, dispatcher, all_attention_supports_full=False)
    assert dispatcher.dispatch(1, uniform_decode=False) == native  # unsupported: unchanged
    proposer.TemporalProposerGPU.add_short_decode_graphs(
        owner, dispatcher, all_attention_supports_full=True)
    mode, desc = dispatcher.dispatch(1, uniform_decode=False)
    assert (mode, desc.num_tokens, desc.num_reqs) == (CUDAGraphMode.FULL, 1, 1)
    mode, desc = dispatcher.dispatch(k + 1, uniform_decode=True)
    assert (mode, desc.num_tokens, desc.uniform) == (CUDAGraphMode.FULL, k + 1, True)
    mode, desc = dispatcher.dispatch(4, uniform_decode=False)  # partial verify block
    assert (mode, desc.num_tokens) == (CUDAGraphMode.PIECEWISE, k + 1)
    captures = dict(dispatcher.get_capture_descs())
    assert all(d.num_tokens != 1 for d in captures[CUDAGraphMode.PIECEWISE])
    assert sorted(d.num_tokens for d in captures[CUDAGraphMode.FULL]) == [1, k + 1]


@pytest.mark.parametrize(
    "tokens,min_n,max_n,expected",
    [
        ([1, 2, 3, 9, 1, 2], 2, 4, [3, 9, 1]),       # latest earlier "1 2" -> its continuation
        ([1, 2, 3, 1, 2, 4, 1, 2], 2, 4, [4, 1, 2]),  # latest occurrence wins over earliest
        ([5, 1, 2, 3, 7, 0, 2, 3], 2, 4, [7, 0, 2]),  # longest n first ("2 3", not "3")
        ([1, 2, 3, 4], 2, 4, []),                    # no earlier occurrence
        ([3, 3], 1, 1, [3]),                         # continuation may run into the suffix
        ([7], 1, 4, []),                             # nothing to look up
        ([1, 2, 1, 2], 2, 2, [1, 2]),
    ],
)
def test_lookup_reference(tokens, min_n, max_n, expected):
    assert proposer.lookup_reference(tokens, 3, min_n, max_n) == expected


def test_lookup_configuration_and_bounds():
    from typing import get_args

    from vllm.config import SpeculativeConfig
    from vllm.config.speculative import SpeculativeMethod

    if "temporal_gpu" not in get_args(SpeculativeMethod):
        pytest.skip("requires the isolated temporal vLLM patch")
    # Prefix mode ignores prompt_lookup_* (vLLM's own test helper always sets them).
    prefix = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=8,
                               prompt_lookup_min=1, prompt_lookup_max=8)
    assert not prefix.uses_temporal_lookup()
    default = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=8, temporal_lookup=True)
    assert default.uses_temporal_lookup()
    assert (default.prompt_lookup_min, default.prompt_lookup_max) == (2, 4)
    one = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=8, temporal_lookup=True,
                            prompt_lookup_max=3)
    assert (one.prompt_lookup_min, one.prompt_lookup_max) == (3, 3)
    with pytest.raises(ValueError, match="lookup requires"):
        SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=8, temporal_lookup=True,
                          prompt_lookup_max=17)
    with pytest.raises(ValueError, match="requires method temporal_gpu"):
        SpeculativeConfig(method="ngram_gpu", num_speculative_tokens=8, temporal_lookup=True)


def test_lookup_scheduler_reserves_generation_slots_but_not_scoring_slots(
        qwen3_model_path):
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.v1.outputs import ModelRunnerOutput

    def scheduler():
        s = create_scheduler(
            model=qwen3_model_path, num_speculative_tokens=4,
            speculative_method="temporal_gpu",
            async_scheduling=True, max_num_seqs=1, skip_tokenizer_init=False,
            max_model_len=8192, per_request_spec_decode_metrics="detailed")
        spec = s.vllm_config.speculative_config
        if not hasattr(spec, "uses_temporal_lookup"):
            pytest.skip("requires the isolated temporal lookup patch")
        spec.temporal_lookup, spec.prompt_lookup_min, spec.prompt_lookup_max = True, 2, 4
        return s

    def run(s, req, outputs):
        s.add_request(req)
        rid, reserved = req.request_id, []
        for ids in outputs:
            scheduled = s.schedule()
            reserved.append(len(scheduled.scheduled_spec_decode_tokens.get(rid, ())))
            s.update_from_output(scheduled, ModelRunnerOutput(
                req_ids=[rid], req_id_to_index={rid: 0}, sampled_token_ids=[ids]))
        return reserved

    # create_requests shares one SamplingParams object across a batch.
    greedy = create_requests(1, num_tokens=16, max_tokens=64)[0]
    sampled = create_requests(1, num_tokens=16, max_tokens=64)[0]
    greedy.sampling_params.temperature = 0
    # After prefill every greedy step keeps all K slots; nothing trims them.
    assert run(scheduler(), greedy, ([7], [8], [9, 10, 11], [12])) == [0, 4, 4, 4]
    metrics = greedy.spec_decode_metrics.to_dict()
    assert metrics["num_draft_tokens"] == 12 and metrics["num_accepted_draft_tokens"] == 2
    sampled.sampling_params.temperature = 0.6
    assert run(scheduler(), sampled, ([7], [8], [9])) == [0, 4, 4]
    score = create_requests(1, num_tokens=16, max_tokens=64)[0]
    score.sampling_params.prompt_logprobs = 0
    assert run(scheduler(), score, ([7], [8], [9])) == [0, 0, 0]


@gpu
@pytest.mark.parametrize("k", [1, 8])
@pytest.mark.parametrize("min_n,max_n", [(1, 4), (2, 4), (3, 6)])
def test_gpu_lookup_matches_reference_and_pads_with_last_token(k, min_n, max_n):
    import random

    rng = random.Random(min_n * 100 + max_n * 10 + k)
    cases = []
    for length in (1, 2, 5, 40, 700, 2500, 4000):  # crosses the 1024-position scan blocks
        base = [rng.randrange(20) for _ in range(length)]
        if length > 10:  # plant an earlier copy of the trailing tokens
            tail = base[-6:]
            at = rng.randrange(0, length - 12)
            base[at:at + 6] = tail
        cases.append(base)
    width, sample_width = 4096 + 16, 9
    n = len(cases)
    history = torch.full((n, width), -1, device="cuda", dtype=torch.int32)
    sampled = torch.full((n, sample_width), -1, device="cuda", dtype=torch.int32)
    lengths, counts = [], []
    for i, seq in enumerate(cases):
        new = seq[-min(3, len(seq)):]  # last tokens arrive as this step's samples
        old = seq[: len(seq) - len(new)]
        if old:
            history[i, : len(old)] = torch.tensor(old, device="cuda", dtype=torch.int32)
        sampled[i, : len(new)] = torch.tensor(new, device="cuda", dtype=torch.int32)
        lengths.append(len(old)); counts.append(len(new))
    t = lambda xs: torch.tensor(xs, device="cuda", dtype=torch.int32)  # noqa: E731
    out = torch.empty((n, k), device="cuda", dtype=torch.int32)
    valid = torch.empty(n, device="cuda", dtype=torch.int32)
    proposer._temporal_lookup[(n,)](
        history, t(lengths), sampled, t(counts), out, valid,
        HISTORY_WIDTH=width, SAMPLE_WIDTH=sample_width, SAMPLE_BLOCK=16,
        K=k, K_BLOCK=triton_next_pow2(k), MIN_N=min_n, MAX_N=max_n, BLOCK=proposer.LOOKUP_BLOCK)
    for i, seq in enumerate(cases):
        expected = proposer.lookup_reference(seq, k, min_n, max_n)
        assert valid[i].item() == len(expected)
        assert out[i].tolist() == expected + [seq[-1]] * (k - len(expected))
        assert history[i, : len(seq)].tolist() == seq


def triton_next_pow2(x):
    return 1 << (x - 1).bit_length()


def _reference_bad_words_row(logits, bad_words_ids, past):
    """vLLM's original per-word masking (one slice fill per word)."""
    for ids in bad_words_ids:
        if len(ids) > len(past) + 1:
            continue
        prefix = ids[:-1]
        if (past[-len(prefix):] if prefix else []) == prefix:
            logits[ids[-1]] = float("-inf")


def test_vectorized_bad_words_match_per_word_masking():
    import random

    from vllm.v1.sample.ops import bad_words
    if not hasattr(bad_words, "_single_token_index"):
        pytest.skip("requires the isolated temporal patch")
    rng = random.Random(0)
    for _ in range(200):
        vocab, rows = 40, rng.randint(1, 4)
        words = {i: [[rng.randrange(vocab) for _ in range(rng.choice([1, 1, 2, 3]))]
                     for _ in range(rng.randint(0, 6))] for i in range(rows) if rng.random() < 0.8}
        drafts = [rng.randint(0, 4) for _ in range(rows)]
        n = max(sum(drafts), rows)
        past = [[rng.randrange(vocab) for _ in range(rng.randint(0, 5))] for _ in range(n)]
        logits = torch.randn(n, vocab)
        expected = logits.clone()
        start = 0
        for i, d in enumerate(drafts):
            for p in range(start, start + d):
                if i in words:
                    _reference_bad_words_row(expected[p], words[i], past[p])
            start += d
        bad_words.apply_bad_words_with_drafts(logits, words, past, drafts)
        assert torch.equal(logits, expected)
        logits = torch.randn(rows, vocab)
        expected = logits.clone()
        for i, ids in words.items():
            _reference_bad_words_row(expected[i], ids, past[i])
        bad_words.apply_bad_words(logits, words, past[:rows])
        assert torch.equal(logits, expected)
