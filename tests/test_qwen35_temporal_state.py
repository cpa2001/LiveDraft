"""Pinned-runtime regressions for GDN fallback and short-prefill graph dispatch."""

import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("vllm")


@pytest.fixture(scope="module")
def qwen35_model_path() -> str:
    """Use only the explicitly configured local Qwen3.5 config."""
    model: str | None = os.environ.get("QWEN35_MODEL_PATH")
    if not model:
        pytest.skip("set QWEN35_MODEL_PATH to a local model/config directory")
    if not Path(model).is_dir():
        pytest.fail(f"QWEN35_MODEL_PATH is not a directory: {model}")
    return model


def _runner_methods() -> dict:
    """Use installed methods with their actual module globals and decorators."""
    vllm = pytest.importorskip("vllm")
    path = Path(vllm.__file__).parent / "v1/worker/gpu_model_runner.py"
    if "temporal_hybrid_prefill" not in path.read_text():
        pytest.skip("requires the updated isolated temporal runtime")
    from vllm.v1.worker import gpu_model_runner

    cls = gpu_model_runner.GPUModelRunner
    names = {"_is_uniform_decode", "_determine_batch_execution_and_padding",
             "_temporal_gdn_stable_decode"}
    return {name: getattr(cls, name) for name in names if hasattr(cls, name)}


@pytest.mark.parametrize("computed,prompt,forced,expect_full", [
    (0, 5, None, False),       # Initial prefill has the K+1 verification shape.
    (544, 549, None, False),   # The same hazard after a prefix-cache hit.
    (544, 544, None, True),    # An actual decode can still use FULL.
    (0, 5, True, True),        # Explicit graph capture must remain possible.
])
@pytest.mark.parametrize("graph_mode", ["FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"])
def test_gdn_prefill_never_uses_verification_graph(
        computed, prompt, forced, expect_full, graph_mode, monkeypatch):
    import numpy as np
    import torch
    from vllm.config import CUDAGraphMode
    from vllm.v1 import cudagraph_dispatcher
    from vllm.v1.worker import gpu_input_batch
    methods = _runner_methods()
    calls = []

    # Use the real batch schema: a fake namespace can hide renamed fields.
    monkeypatch.setattr(gpu_input_batch, "PIN_MEMORY", False)
    batch = gpu_input_batch.InputBatch(
        max_num_reqs=1, max_model_len=1024, max_num_batched_tokens=1024,
        device=torch.device("cpu"), vocab_size=128,
        block_sizes=[], kernel_block_sizes=[], max_num_blocks_per_req=[])
    batch.num_computed_tokens_cpu[0] = computed
    batch.num_prompt_tokens[0] = prompt

    # Exercise real key selection: prefill must not select the FULL decode key.
    mode = CUDAGraphMode[graph_mode]
    dispatcher = cudagraph_dispatcher.CudagraphDispatcher(NS(
        num_speculative_tokens=4,
        lora_config=None,
        scheduler_config=NS(max_num_seqs=1),
        compilation_config=NS(
            cudagraph_mode=mode,
            is_attention_compiled_piecewise=lambda: True,
            max_cudagraph_capture_size=5,
            cudagraph_capture_sizes=[5],
            compile_sizes=[],
        ),
    ))
    dispatcher.initialize_cudagraph_keys(mode, uniform_decode_query_len=5)

    def dispatch(**kwargs) -> tuple:
        calls.append(kwargs)
        return dispatcher.dispatch(**kwargs)

    runner = NS(
        _is_uniform_decode=methods["_is_uniform_decode"],
        uniform_decode_query_len=5,
        model_config=NS(is_hybrid=True, is_encoder_decoder=False),
        speculative_config=NS(method="temporal_gpu"),
        input_batch=batch,
        _pad_for_sequence_parallelism=lambda n: n,
        cudagraph_dispatcher=NS(dispatch=dispatch),
        compilation_config=NS(pass_config=NS(enable_sp=False)),
        vllm_config=NS(parallel_config=NS(data_parallel_size=1),
                       observability_config=NS(cudagraph_metrics=False)),
    )
    result = methods["_determine_batch_execution_and_padding"](
        runner, 5, 1, np.array([5]), 5, False, force_uniform_decode=forced)
    expected_mode = CUDAGraphMode.FULL if expect_full else mode.mixed_mode()
    assert result[0] == expected_mode
    assert calls[0]["uniform_decode"] == expect_full


@pytest.mark.skipif(os.environ.get("RUN_TEMPORAL_GPU_TESTS") != "1",
                    reason="explicit GPU allocation required")
@pytest.mark.parametrize("accepted", [1, 2, 4, 5])
def test_zero_draft_gdn_decode_retains_accepted_state_index(
        accepted, qwen35_model_path):
    torch = pytest.importorskip("torch")
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata, create_vllm_config
    from vllm.config import SpeculativeConfig
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.kv_cache_interface import MambaSpec

    if getattr(GDNAttentionMetadataBuilder, "temporal_state_version", 0) != 1:
        pytest.skip("requires the updated isolated temporal runtime")

    config = create_vllm_config(
        model_name=qwen35_model_path, block_size=16, max_num_seqs=1)
    config.speculative_config = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=4)
    device = torch.device("cuda")
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(block_size=16, shapes=((16, 64),), dtypes=(torch.float16,)),
        layer_names=["layer.0"], vllm_config=config, device=device)
    common = create_common_attn_metadata(BatchSpec(seq_lens=[80], query_lens=[1]), 16, device)
    common.is_prefilling = torch.tensor([False])
    meta = builder.build(0, common,
        num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32, device=device),
        num_decode_draft_tokens_cpu=torch.tensor([0], dtype=torch.int32))
    assert meta.num_spec_decodes == 1 and meta.num_decodes == 0
    assert meta.num_accepted_tokens.tolist() == [accepted]
    assert meta.spec_state_indices_tensor.shape == (1, 5)
    assert meta.spec_query_start_loc.tolist() == [0, 1]


@pytest.fixture(scope="module")
def temporal_gdn_builder(qwen35_model_path):
    if os.environ.get("RUN_TEMPORAL_GPU_TESTS") != "1":
        pytest.skip("explicit GPU allocation required")
    import torch
    from tests.v1.attention.utils import create_vllm_config
    from vllm.config import SpeculativeConfig
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.kv_cache_interface import MambaSpec

    if not hasattr(GDNAttentionMetadataBuilder, "_build_temporal_decode_metadata"):
        pytest.skip("requires the optimized isolated temporal runtime")
    config = create_vllm_config(
        model_name=qwen35_model_path, block_size=16, max_num_seqs=1)
    config.speculative_config = SpeculativeConfig(method="temporal_gpu", num_speculative_tokens=4)
    return GDNAttentionMetadataBuilder(
        kv_cache_spec=MambaSpec(block_size=16, shapes=((16, 64),),
                               dtypes=(torch.float16,), num_speculative_blocks=4),
        layer_names=["layer.0"], vllm_config=config, device=torch.device("cuda"))


@pytest.mark.parametrize("mode", ["align", "none", "all"])
@pytest.mark.parametrize("query_tokens", [1, 2, 4, 5])
@pytest.mark.parametrize("accepted", [1, 2, 4, 5])
def test_temporal_gdn_fused_metadata_matches_generic(
        temporal_gdn_builder, mode, query_tokens, accepted, monkeypatch):
    """All GDN consumers see the same state slots, counts and token indices."""
    from dataclasses import fields
    import torch
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

    builder = temporal_gdn_builder
    monkeypatch.setattr(builder.vllm_config.cache_config, "mamba_cache_mode", mode)
    device = torch.device("cuda")
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[80], query_lens=[query_tokens]), 16, device)
    # Align mode gathers 5 states starting at block 4. Give it real speculative
    # capacity; the generic attention test helper allocates prompt blocks only.
    common.block_table_tensor = torch.arange(1, 10, dtype=torch.int32, device=device).reshape(1, 9)
    common.is_prefilling = torch.tensor([False])
    accepted_gpu = torch.tensor([accepted], dtype=torch.int32, device=device)
    draft_cpu = torch.tensor([query_tokens - 1], dtype=torch.int32)

    def snapshot(meta):
        return {f.name: (getattr(meta, f.name).clone() if isinstance(getattr(meta, f.name), torch.Tensor)
                        else getattr(meta, f.name)) for f in fields(meta)}

    optimized = snapshot(builder.build(0, common, accepted_gpu, draft_cpu))
    monkeypatch.setattr(builder, "_build_temporal_decode_metadata", lambda *args: None)
    reference = snapshot(builder.build(0, common, accepted_gpu, draft_cpu))
    for name in reference:
        if isinstance(reference[name], torch.Tensor):
            torch.testing.assert_close(optimized[name], reference[name], rtol=0, atol=0)
        else:
            assert optimized[name] == reference[name], name


def test_temporal_gdn_fused_metadata_excludes_prefill(temporal_gdn_builder):
    import torch
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

    builder = temporal_gdn_builder
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[5], query_lens=[5]), 16, torch.device("cuda"))
    assert builder._build_temporal_decode_metadata(
        common, torch.ones(1, dtype=torch.int32, device="cuda"),
        torch.tensor([-1], dtype=torch.int32)) is None


def test_temporal_gdn_eager_keeps_generic_metadata(temporal_gdn_builder, monkeypatch):
    import torch
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

    builder = temporal_gdn_builder
    # --enforce-eager allocates no graph metadata capacity in the pinned runtime.
    monkeypatch.setattr(builder, "decode_cudagraph_max_bs", 0)
    monkeypatch.setattr(builder, "use_full_cuda_graph", False)
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[80], query_lens=[5]), 16, torch.device("cuda"))
    common.block_table_tensor = torch.arange(1, 10, dtype=torch.int32, device="cuda").reshape(1, 9)
    accepted = torch.tensor([3], dtype=torch.int32, device="cuda")
    drafts = torch.tensor([4], dtype=torch.int32)
    assert builder._build_temporal_decode_metadata(common, accepted, drafts) is None
    metadata = builder.build(0, common, accepted, drafts)
    assert metadata.num_accepted_tokens.tolist() == [3]
    assert metadata.spec_query_start_loc.tolist() == [0, 5]


@pytest.mark.parametrize("computed,prompt,state,query,expected", [
    (100, 80, 0, 5, True),
    (80, 80, 0, 5, True),    # First decode after a completed prefill.
    (520, 80, 0, 5, True),
    (530, 80, 0, 5, False),  # Optimistic interval can reach the next block.
    (544, 80, 0, 5, False),
    (550, 80, 1, 5, False),  # Actual count might still be in the old block.
    (560, 80, 1, 5, True),
    (100, 110, 0, 5, False), # Prefill, including short cached tails.
    (544, 549, 0, 5, False),
    (5, 5, 0, 5, False),
    (100, 80, None, 5, False),
    (100, 80, 0, 6, False),
])
def test_temporal_gdn_async_interval_is_conservative(
        computed, prompt, state, query, expected, monkeypatch):
    import numpy as np
    import torch
    from vllm.v1.worker import gpu_input_batch

    method = _runner_methods().get("_temporal_gdn_stable_decode")
    if method is None:
        pytest.skip("requires the asynchronous GDN optimization")
    monkeypatch.setattr(gpu_input_batch, "PIN_MEMORY", False)
    batch = gpu_input_batch.InputBatch(
        max_num_reqs=1, max_model_len=1024, max_num_batched_tokens=1024,
        device=torch.device("cpu"), vocab_size=128,
        block_sizes=[], kernel_block_sizes=[], max_num_blocks_per_req=[])
    batch.req_ids.append("req")
    batch.req_id_to_index["req"] = 0
    batch.prev_req_id_to_index = {"req": 0}
    batch.num_computed_tokens_cpu[0] = computed
    batch.num_prompt_tokens[0] = prompt
    runner = NS(
        use_async_spec_decode=True, max_num_reqs=1,
        speculative_config=NS(method="temporal_gpu", num_speculative_tokens=4),
        model_config=NS(hf_config=NS(model_type="qwen3_5")),
        cache_config=NS(mamba_cache_mode="align"), input_batch=batch,
        mamba_state_idx={} if state is None else {"req": state},
        _get_mamba_bufs=lambda: NS(preprocess=NS(mamba_spec=NS(block_size=544))),
    )
    assert method(runner, np.array([query])) == expected
    batch.prev_req_id_to_index = {"finished": 0}
    assert method(runner, np.array([query])) is False
