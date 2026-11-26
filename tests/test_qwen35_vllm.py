"""CPU contracts for the Qwen3.5 vLLM engine factory and prompt IDs."""
import argparse
import os
import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "inference")]

MODEL_PATH = Path(os.environ.get("LIVEDRAFT_TEST_QWEN35_MODEL", "/nonexistent-livedraft-model"))


@pytest.fixture(scope="module")
def processor():
    pytest.importorskip("transformers")
    if not MODEL_PATH.exists():
        pytest.skip("Qwen3.5-9B tokenizer unavailable")
    try:
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(str(MODEL_PATH), local_files_only=True)
    except Exception as exc:
        pytest.skip("Qwen3.5 processor unavailable: %s" % exc)


@pytest.fixture
def engine(processor):
    from backends.qwen35_prompt import policy_from_processor
    from backends.qwen3vl_prompt import TokenizerShim
    from backends.qwen3vl_vllm import Qwen35Engine

    engine = object.__new__(Qwen35Engine)
    engine.processor = processor
    engine.answer_policy = policy_from_processor(processor)
    engine.tokenizer = TokenizerShim(processor, policy=engine.answer_policy)
    engine.model_kind = "qwen35"
    engine.max_model_len = 8192
    engine.prefix_cache = True
    engine.SamplingParams = SimpleNamespace
    engine.max_pixels = 262144
    return engine


def test_qwen35_prepare_uses_official_empty_prefix_and_rejects_thinking(engine):
    from backends.qwen3vl_vllm import ImageFrame
    from backends.qwen35_prompt import OFFICIAL_EMPTY_THINK_SUFFIX

    frame = ImageFrame(None, "f", (2, 2))
    prompt = engine.prepare([], "Frame-1: <image>\n", (frame,))
    text = engine.tokenizer.decode(prompt.token_ids)
    assert text.endswith(OFFICIAL_EMPTY_THINK_SUFFIX.rstrip("\n")) or text.endswith(
        OFFICIAL_EMPTY_THINK_SUFFIX)
    assert text.endswith("<think>\n\n</think>\n\n") or "<think>\n\n</think>\n\n" in text
    with pytest.raises(ValueError, match="does not accept thought"):
        engine.prepare([], "<image>\n", [frame], thought_ids=[1])
    with pytest.raises(ValueError, match="does not accept thought"):
        engine.prepare([], "<image>\n", [frame], native_thinking=True)


def test_qwen35_score_span_and_original_id_continuation(engine):
    from backends.qwen3vl_prompt import TURN_END
    from backends.qwen3vl_vllm import ImageFrame

    caption = "A hand moves."
    frame = ImageFrame(None, "frame", (2, 2))
    scored = engine.prepare([], "Frame: <image>\n", [frame], caption=caption)
    start, end = scored.answer_span
    assert engine.tokenizer.decode(scored.expected_ids[start:end]) == caption
    assert scored.expected_ids[end] == engine.tokenizer.convert_tokens_to_ids(TURN_END)

    empty = engine.prepare_ids([], "Frame: <image>\n", [frame], label_ids=())
    labels = tuple(engine.tokenizer(caption).input_ids)
    continued = engine.prepare_ids([], "Frame: <image>\n", [frame], label_ids=labels)
    assert empty.token_ids == continued.token_ids[:len(empty.token_ids)]
    assert continued.token_ids[len(empty.token_ids):] == labels
    assert continued.expected_ids[len(empty.expected_ids):] == labels


def test_qwen35_factory_and_fingerprint_kwargs(processor, monkeypatch):
    from backends.qwen3vl_vllm import Qwen35Engine, build_qwen_vllm_engine
    from backends.qwen35_prompt import (
        generation_prefix_text, policy_from_processor, template_fingerprint_text,
    )

    created = {}

    def fake_init(self, model_path, **kwargs):
        created.update(model_path=model_path, kwargs=kwargs)

    monkeypatch.setattr(Qwen35Engine, "__init__", fake_init)
    engine = build_qwen_vllm_engine("/ckpt", model_kind="qwen35", max_pixels=262144)
    assert isinstance(engine, Qwen35Engine)
    assert created["model_path"] == "/ckpt"
    default = template_fingerprint_text(processor)
    generation = generation_prefix_text(processor)
    assert generation.endswith("<think>\n\n</think>\n\n")
    assert default != generation
    assert policy_from_processor(processor).enable_thinking is False
    assert hashlib.sha256(generation.encode("utf-8")).hexdigest()


def test_vllm_driver_registers_qwen35_without_mixing_qwen3vl():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import BACKEND_PROVENANCE, VLLM_BACKENDS, provenance

    assert "qwen35" in VLLM_BACKENDS
    assert "inference/backends/qwen35_prompt.py" in BACKEND_PROVENANCE["qwen35"]
    assert "inference/backends/qwen35_prompt.py" not in BACKEND_PROVENANCE["qwen3vl"]
    engine = SimpleNamespace(
        settings={"model_kind": "qwen35"},
        server_info={},
        base_url="http://127.0.0.1:8000",
    )
    rec = provenance(engine, "qwen35")
    assert "inference/backends/qwen35_prompt.py" in rec["source_sha256"]
    assert "inference/backends/qwen3vl_vllm.py" in rec["source_sha256"]


def test_qwen35_rejects_silent_cot():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import reject_instruct_cot
    from streaming_config import (
        StreamingProfile, add_arrival_arguments, add_streaming_arguments,
        apply_pro_preset, arrival_config_from_args,
    )

    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    args = parser.parse_args([
        "--backend", "qwen35", "--clock", "virtual",
        "--frame-manifest", "unused", "--cot-mode", "consume",
        "--cost-profile", "unused.json",
    ])
    apply_pro_preset(args)
    ac = arrival_config_from_args(args)
    with pytest.raises(SystemExit):
        reject_instruct_cot(parser, args, ac)


def _identity_args(**extra):
    from streaming_config import GateConfig, MemoryConfig, SpecDecodeConfig, SpecOracleConfig

    fields = dict(backend="qwen35", pro=False, gate_theta=None, gate_alpha=None)
    fields.update(extra)
    args = SimpleNamespace(**fields)
    config = SimpleNamespace(
        memory=MemoryConfig(
            l_max=2520, sigma=0.75, beta=0.3, beam_k=3, max_recall=2, recall_min_gap=0,
            tshm_enabled=True, retrieval_enabled=False, kv_enabled=True,
            viscache_enabled=True, recall_verbatim=False),
        spec_decode=SpecDecodeConfig(mode="off"),
        spec_oracle=SpecOracleConfig(path=None),
        gate=GateConfig(
            alpha=1.06, k=1, theta=1.0, exclude_special=True, num_runs=1,
            recall_in_context=False),
    )
    ac = SimpleNamespace(planner_mode="off", clock="virtual")
    return args, config, ac


def test_vllm_eval_accepts_mean_ppl_with_explicit_gate_alpha():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import require_vllm_eval_identity
    from streaming_config import GateConfig

    parser = argparse.ArgumentParser()
    args, config, ac = _identity_args(gate_alpha=1.15)
    config.gate = GateConfig(
        alpha=1.15, k=0, theta=math.log(1.15), exclude_special=True, num_runs=1,
        recall_in_context=False)
    require_vllm_eval_identity(parser, args, config, ac)


def test_vllm_eval_rejects_mean_ppl_without_explicit_knob():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import require_vllm_eval_identity
    from streaming_config import GateConfig

    parser = argparse.ArgumentParser()
    args, config, ac = _identity_args()
    config.gate = GateConfig(
        alpha=1.06, k=0, theta=math.log(1.06), exclude_special=True, num_runs=1,
        recall_in_context=False)
    with pytest.raises(SystemExit):
        require_vllm_eval_identity(parser, args, config, ac)


def test_vllm_eval_still_accepts_top1_theta():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import require_vllm_eval_identity

    parser = argparse.ArgumentParser()
    args, config, ac = _identity_args(gate_theta=1.0)
    require_vllm_eval_identity(parser, args, config, ac)


@pytest.mark.parametrize("cot_mode", ["off", "consume"])
def test_qwen35_temporal_driver_requires_non_thinking(cot_mode):
    from evaluate.vllm_eval.eval_qwen3vl_vllm import require_vllm_eval_identity

    parser = argparse.ArgumentParser()
    args, config, ac = _identity_args(gate_theta=1.0, vllm_spec_decode="temporal")
    ac.cot_mode = cot_mode
    if cot_mode == "off":
        require_vllm_eval_identity(parser, args, config, ac)
    else:
        with pytest.raises(SystemExit):
            require_vllm_eval_identity(parser, args, config, ac)


def test_origin_prompt_matches_shipping_task_prompt():
    from streaming_infer import TASK_PROMPT

    text = Path("evaluate/prompts/qwen3vl_origin.txt").read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    assert text == TASK_PROMPT
