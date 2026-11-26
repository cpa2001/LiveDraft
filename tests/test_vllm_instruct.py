"""CPU contracts for Instruct on the vLLM arrival path; no engine load."""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "inference")]

pytest.importorskip("transformers")
try:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (  # noqa: F401
        smart_resize,
    )
except ModuleNotFoundError:
    pytest.skip(
        "transformers.models.qwen2_vl unavailable (lyrav transformers 4.37.2)",
        allow_module_level=True,
    )

from backends.qwen3vl_prompt import TokenizerShim, TURN_END
from backends.qwen3vl_vllm import QwenInstructEngine, ImageFrame
from streaming_config import (StreamingProfile, add_streaming_arguments, add_arrival_arguments,
    apply_pro_preset, streaming_config_from_args, arrival_config_from_args)
from streaming_arrival import FrameArrival
from evaluate.vllm_eval.eval_qwen3vl_vllm import run_video


@pytest.fixture(scope="module")
def processor():
    pytest.importorskip("transformers")
    from transformers import AutoProcessor
    path = Path(os.environ.get("LIVEDRAFT_TEST_QWEN3VL_MODEL", "/nonexistent-livedraft-model"))
    if not path.exists():
        pytest.skip("local Instruct tokenizer unavailable")
    return AutoProcessor.from_pretrained(str(path), local_files_only=True)


@pytest.fixture
def engine(processor, request):
    kind = getattr(request, "param", "instruct")
    if kind == "qwen35":
        from transformers import AutoProcessor
        from backends.qwen3vl_vllm import Qwen35Engine
        from backends.qwen35_prompt import policy_from_processor
        path = Path(os.environ.get("LIVEDRAFT_TEST_QWEN35_MODEL", "/nonexistent-livedraft-model"))
        if not path.exists():
            pytest.skip("local Qwen3.5 tokenizer unavailable")
        processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        engine = object.__new__(Qwen35Engine)
        engine.tokenizer = TokenizerShim(processor, policy=policy_from_processor(processor))
    else:
        engine = object.__new__(QwenInstructEngine)
        engine.tokenizer = TokenizerShim(processor)
    engine.processor = processor
    engine.answer_policy = engine.tokenizer.answer_policy
    engine.model_kind = kind
    engine.max_model_len = 8192
    engine.prefix_cache = True
    engine.SamplingParams = SimpleNamespace
    return engine


def test_instruct_answer_prefix_has_no_thinking_closure(engine):
    prompt = engine.prepare([], "Frame-1: <image>\n", (ImageFrame(None, "f", (2, 2)),))
    text = engine.tokenizer.decode(prompt.token_ids)
    assert text.endswith("assistant\n")
    assert "<think>" not in text
    assert "</think>" not in text


def test_instruct_vllm_score_span_is_caption_only(engine):
    caption = "A hand moves."
    frame = ImageFrame(None, "frame", (2, 2))
    prompt = engine.prepare([("Frame: <image>\n", caption)], "Frame: <image>\n",
                            [frame], caption=caption, self_check=True)
    start, end = prompt.answer_span
    assert engine.tokenizer.decode(prompt.expected_ids[start:end]) == caption
    assert engine.answer_policy.include_turn_end is True
    assert prompt.expected_ids[end] == engine.tokenizer.convert_tokens_to_ids(TURN_END)
    assert prompt.frames == (frame, frame)


def test_instruct_engine_rejects_thought_ids(engine):
    frame = ImageFrame(None, "latest", (2, 2))
    ids = engine.tokenizer("Got it, let's see.").input_ids
    with pytest.raises(ValueError, match="Instruct engine does not accept thought_ids"):
        engine.prepare([], "<image>\n", [frame], thought_ids=ids)
    with pytest.raises(ValueError, match="Instruct engine does not accept thought_ids"):
        engine.prepare([], "<image>\n", [frame], native_thinking=True)


@pytest.mark.parametrize("temporal", [False, True])
@pytest.mark.parametrize("engine", ["instruct", "qwen35"], indirect=True)
def test_instruct_caption_fire_omits_empty_thought_ids(engine, tmp_path, temporal):
    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    parser.set_defaults(backend="qwen35" if engine.model_kind == "qwen35" else "qwen3vl",
                        no_retrieval=True, kv=True, l_max=2520,
                        gate_k=1, gate_exclude_special=True, gate_theta=4)
    args = parser.parse_args(["--clock", "virtual", "--frame-manifest", "unused"])
    args.max_new_tokens, args.dump_planner_snapshots = 64, True
    args.vllm_spec_decode = "temporal" if temporal else "off"
    engine.server_info = {"capabilities": {"temporal_spec_v1": True}}
    args.out_dir = str(tmp_path)
    apply_pro_preset(args)
    config, ac = streaming_config_from_args(args), arrival_config_from_args(args)
    image = Image.new("RGB", (224, 224))
    path = tmp_path / "frame.jpg"
    image.save(path)
    engine.max_pixels = 262144
    frame = engine.load_frame(path)
    arrivals = [FrameArrival("video", "f%d" % i, str(path), frame.key, float(i), float(i),
                             float(i), 0., 3., 1., 1., i) for i in range(3)]
    engine.calls = []
    seen = []
    original = engine.prepare
    def prepare(*a, **kw):
        seen.append(kw)
        return original(*a, **kw)
    engine.prepare = prepare
    answer_ids = engine.tokenizer("A hand moves.").input_ids
    draft_calls = []
    def score(prompt):
        a, b = prompt.answer_span
        engine.calls.append(dict(kind="score", cached_tokens=0,
                                 prompt_tokens=len(prompt.expected_ids), output_tokens=1))
        return dict(ppl=1.1, token_ids=list(prompt.expected_ids[a:b]),
                    token_nll=[0.1] * (b - a), cache_fallback=False)
    def generate(prompt, max_tokens, **kwargs):
        draft_calls.append(kwargs)
        engine.calls.append(dict(kind="answer", cached_tokens=0,
                                 prompt_tokens=len(prompt.expected_ids), output_tokens=len(answer_ids)))
        return dict(text="A hand moves.", token_ids=answer_ids, finish_reason="stop",
                    speculative_decoding=dict(method="temporal_gpu", source_draft_tokens=len(answer_ids))
                    if kwargs.get("temporal_draft_ids") else None)
    engine.score, engine.generate = score, generate
    record, summary, artifacts = run_video(engine, args, config, ac, "video", arrivals,
                                           "manifest", {0, 2}, None)
    assert [r["frame_id"] for r in record["fires"]] == ["f0", "f2"]
    assert summary["fires"] == 2
    assert all("thought_ids" not in kw for kw in seen)
    assert draft_calls == ([{}, {"temporal_draft_ids": tuple(answer_ids)}]
                           if temporal else [{}, {}])
    if temporal:
        assert record["fires"][0]["revise_evidence"]["reason"] == "birth"
        assert record["fires"][1]["revise_evidence"]["ratio"] == 1.0
        # Reusing a transport for another video must not leak its last draft.
        draft_calls.clear()
        run_video(engine, args, config, ac, "video", arrivals, "manifest", {0, 2}, None)
        assert draft_calls[0] == {}


@pytest.mark.parametrize("engine", ["instruct", "qwen35"], indirect=True)
def test_temporal_draft_is_metadata_not_a_forced_prompt_prefix(engine):
    from backends.vllm_http import GenerateOutput, CompletionOutput, SamplingParams
    engine.SamplingParams = SamplingParams
    engine.calls = []
    engine.server_info = {"capabilities": {"temporal_spec_v1": True}}
    engine.served_model = None
    engine.send_image_paths = True
    prompt = engine.prepare([], "Describe the action.", [])
    ids = engine.tokenizer("A hand moves.").input_ids
    seen = []
    metrics = {"num_draft_tokens": 4, "num_accepted_draft_tokens": 2}

    def generate(body):
        seen.append(body)
        return GenerateOutput(prompt.expected_ids, 0, None,
            [CompletionOutput(ids, "stop")], speculative_decoding=metrics)

    engine.transport = SimpleNamespace(generate=generate)
    engine.generate(prompt, 32)
    result = engine.generate(prompt, 32, temporal_draft_ids=ids)
    assert seen[0]["token_ids"] == seen[1]["token_ids"] == list(prompt.token_ids)
    assert seen[0]["sampling"] == seen[1]["sampling"]
    assert "temporal_draft_ids" not in seen[0]
    assert seen[1]["temporal_draft_ids"] == ids
    assert result["speculative_decoding"] == metrics
    assert engine.calls[-1]["speculative_decoding"] == metrics
    engine.server_info = {"capabilities": {}}
    with pytest.raises(ValueError, match="temporal_spec_v1"):
        engine.generate(prompt, 32, temporal_draft_ids=ids)


def test_instruct_cot_is_rejected():
    from evaluate.vllm_eval.eval_qwen3vl_vllm import reject_instruct_cot
    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    args = parser.parse_args(["--clock", "virtual", "--frame-manifest", "unused",
                                "--cot-mode", "consume", "--cost-profile", "unused.json"])
    args.model_kind = "instruct"
    apply_pro_preset(args)
    ac = arrival_config_from_args(args)
    with pytest.raises(SystemExit):
        reject_instruct_cot(parser, args, ac)
    args.model_kind = "thinking"
    reject_instruct_cot(parser, args, ac)
    args.model_kind = "instruct"
    args.cot_mode = "off"
    ac = arrival_config_from_args(args)
    reject_instruct_cot(parser, args, ac)


def _enough_token_ids(engine, text, n):
    ids = []
    encoded = engine.tokenizer(text).input_ids
    if not encoded:
        raise ValueError("tokenizer returned no ids for %r" % (text,))
    while len(ids) < n:
        ids.extend(encoded)
    return tuple(ids[:n])


def test_prefix_continuation_backend_contract(engine):
    frame = ImageFrame(None, "frame", (2, 2))
    question = "Frame: <image>\n"
    L = 64
    calls = []

    def fake_generate_raw(prompt, max_tokens, kind="answer"):
        calls.append(dict(prompt=prompt, max_tokens=max_tokens, kind=kind))
        return dict(
            body_ids=(11, 12),
            hit_eos=True,
            finish_reason="stop",
            stop_reason=None,
            text="x",
            token_ids=(11, 12, 13),
        )

    engine.generate_raw = fake_generate_raw

    empty = engine.prepare_ids([], question, [frame], label_ids=())
    remaining = L
    engine.generate_raw(empty, remaining)
    assert remaining == L
    assert calls[-1]["max_tokens"] == L
    assert empty.answer_span[1] - empty.answer_span[0] == 0
    assert empty.raw_label_span[1] - empty.raw_label_span[0] == 0

    body = _enough_token_ids(engine, "A hand moves.", 20)
    C = body[:8]
    C16 = body[:16]
    B = body[16:20]
    assert len(C) == 8 and len(C16) == 16 and len(B) == 4
    with_c = engine.prepare_ids([], question, [frame], label_ids=C)
    assert empty.token_ids == with_c.token_ids[: len(empty.token_ids)]
    assert empty.expected_ids == with_c.expected_ids[: len(empty.expected_ids)]
    assert with_c.token_ids[len(empty.token_ids) :] == C
    assert with_c.expected_ids[len(empty.expected_ids) :] == C
    assert len(with_c.token_ids) == len(empty.token_ids) + len(C)
    remaining = L - len(C)
    engine.generate_raw(with_c, remaining)
    assert remaining == L - len(C)
    assert calls[-1]["max_tokens"] == L - len(C)
    remaining16 = L - len(C16)
    engine.generate_raw(
        engine.prepare_ids([], question, [frame], label_ids=C16), remaining16
    )
    assert calls[-1]["max_tokens"] == L - len(C16)

    assert all(c["max_tokens"] >= 1 for c in calls)

    original_generate = QwenInstructEngine.generate_raw.__get__(engine, QwenInstructEngine)
    with pytest.raises(ValueError, match="generation budget"):
        original_generate(empty, 0)

    engine.max_model_len = len(empty.expected_ids) + 2
    overflow_c = C + C
    with pytest.raises(ValueError, match="context limit"):
        engine.prepare_ids([], question, [frame], label_ids=overflow_c)
    engine.max_model_len = 8192

    target = C + B
    scored = engine.prepare_ids([], question, [frame], label_ids=target)
    start, end = scored.answer_span
    assert scored.expected_ids[start:end] == target
    assert end - start == len(target)
    eos = set(engine.answer_policy.eos_token_ids)
    assert not any(tok in eos for tok in scored.expected_ids[start:end])
    raw_start, raw_end = scored.raw_label_span
    assert scored.token_ids[raw_start:raw_end] == target


def test_prepare_ids_self_check_duplicates_frames_not_markers(engine):
    frame = ImageFrame(None, "current", (2, 2))
    question = "Now: <image>\n"
    labels = tuple(engine.tokenizer("caption text").input_ids[:3])
    plain = engine.prepare_ids([], question, [frame], label_ids=labels, self_check=False)
    assert plain.frames == (frame,)
    with pytest.raises(ValueError, match="image markers"):
        engine.prepare_ids([], question, [frame], label_ids=labels, self_check=True)

    history = [("Past: <image>\n", "A past caption.")]
    # Two image markers already exist (history + question). Duplicating the
    # frame makes counts match. Duplicating a marker as well would raise.
    matched = engine.prepare_ids(
        history, question, [frame], label_ids=labels, self_check=True
    )
    assert matched.frames == (frame, frame)
    assert engine.tokenizer.decode(matched.token_ids).count("Now:") == 1


def test_caption_sampling_for_qwen3_matches_official_defaults():
    from backends.qwen3vl_vllm import caption_sampling_for

    greedy = caption_sampling_for("greedy")
    assert greedy["temperature"] == 0.0
    assert greedy["repetition_penalty"] == 1.05
    assert greedy["presence_penalty"] == 0.0
    qwen3 = caption_sampling_for("qwen3", seed=0)
    assert qwen3["temperature"] == 0.7
    assert qwen3["top_p"] == 0.8
    assert qwen3["top_k"] == 20
    assert qwen3["repetition_penalty"] == 1.0
    assert qwen3["presence_penalty"] == 1.5
    assert qwen3["seed"] == 0


def test_generate_raw_qwen3_sampling_is_not_greedy(engine):
    from backends.qwen3vl_vllm import QWEN3_CAPTION_SAMPLING

    frame = ImageFrame(None, "frame", (2, 2))
    prompt = engine.prepare_ids([], "Frame: <image>\n", [frame], label_ids=())
    captured = []

    class CaptureParams:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.__dict__.update(kwargs)

    engine.SamplingParams = CaptureParams
    engine.caption_sampling = dict(QWEN3_CAPTION_SAMPLING)
    engine.transport = SimpleNamespace(generate=lambda payload: SimpleNamespace(
        prompt_token_ids=list(prompt.expected_ids),
        outputs=[SimpleNamespace(token_ids=[101], finish_reason="stop", stop_reason=None)],
        num_cached_tokens=0,
    ))
    engine._png_cache = {}
    engine.served_model = None
    engine.calls = []
    QwenInstructEngine.generate_raw(engine, prompt, 8)
    assert captured
    params = captured[-1]
    assert params["temperature"] == 0.7
    assert params["top_p"] == 0.8
    assert params["top_k"] == 20
    assert params["repetition_penalty"] == 1.0
    assert params["presence_penalty"] == 1.5
    assert params["seed"] == 0
    assert params["max_tokens"] == 8


def test_generate_raw_can_return_the_nll_of_each_generated_token(engine):
    from backends.vllm_http import Logprob

    frame = ImageFrame(None, "frame", (2, 2))
    prompt = engine.prepare_ids([], "Frame: <image>\n", [frame], label_ids=())
    native = next(iter(engine.answer_policy.eos_token_ids))
    captured = []

    class CaptureParams:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.__dict__.update(kwargs)

    engine.SamplingParams = CaptureParams
    engine.transport = SimpleNamespace(generate=lambda payload: SimpleNamespace(
        prompt_token_ids=list(prompt.expected_ids),
        outputs=[SimpleNamespace(token_ids=[101, 102, native], finish_reason="stop", stop_reason=native,
                                 logprobs=[{101: Logprob(-0.5)}, {102: Logprob(-1.5), 7: Logprob(-0.2)},
                                           {native: Logprob(-0.1)}])],
        num_cached_tokens=0,
    ))
    engine._png_cache = {}
    engine.served_model = None
    engine.calls = []
    result = QwenInstructEngine.generate_raw(engine, prompt, 8, token_logprobs=True, repetition_penalty=1.0)
    assert captured[-1]["logprobs"] == 0 and captured[-1]["repetition_penalty"] == 1.0
    assert result["body_ids"] == [101, 102]
    assert result["token_nll"] == pytest.approx([0.5, 1.5])
    plain = QwenInstructEngine.generate_raw(engine, prompt, 8)
    assert "logprobs" not in captured[-1] and "token_nll" not in plain


def test_generate_raw_hit_eos_requires_native_eos_id(engine):
    frame = ImageFrame(None, "frame", (2, 2))
    prompt = engine.prepare_ids([], "Frame: <image>\n", [frame], label_ids=())
    eos = set(engine.answer_policy.eos_token_ids)
    other_stop = 0
    while other_stop in eos:
        other_stop += 1
    engine.calls = []
    output = SimpleNamespace(
        prompt_token_ids=list(prompt.expected_ids),
        outputs=[
            SimpleNamespace(
                token_ids=[101, 102, other_stop],
                finish_reason="stop",
                stop_reason=other_stop,
            )
        ],
        num_cached_tokens=0,
    )
    engine.transport = SimpleNamespace(generate=lambda payload: output)
    engine._png_cache = {}
    engine.served_model = None
    result = QwenInstructEngine.generate_raw(engine, prompt, 8)
    assert result["finish_reason"] == "stop"
    assert result["hit_eos"] is False
    assert result["body_ids"] == [101, 102, other_stop]

    native = next(iter(eos))
    output.outputs[0] = SimpleNamespace(
        token_ids=[101, 102, native],
        finish_reason="stop",
        stop_reason=native,
    )
    result = QwenInstructEngine.generate_raw(engine, prompt, 8)
    assert result["hit_eos"] is True
    assert result["body_ids"] == [101, 102]
    assert native not in result["body_ids"]
