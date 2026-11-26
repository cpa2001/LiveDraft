"""Qwen Thinking/Instruct requests over a resident vLLM HTTP service.

The arrival adapter owns streaming state. This module prepares CPU prompts and
calls the LiveStar endpoint plugin; it does not construct a local LLM.
"""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import math
from pathlib import Path
import time

from PIL import Image

import backends.vllm_http

from .qwen3vl_frames import frame_grid, MIN_PIXELS, MERGE_SIZE
from .qwen3vl_prompt import TokenizerShim, build_texts, expand_image_pads, locate_answer_span
from .vllm_http import (
    CONNECT_HINT, EngineCache, ExperimentLock, MultimodalRequestMixin,
    SamplingParams, VLLMHttpClient,
)


GREEDY_CAPTION_SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.05,
    "presence_penalty": 0.0,
    "seed": None,
}
QWEN3_CAPTION_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
    "presence_penalty": 1.5,
    "seed": 0,
}


def caption_sampling_for(name, seed=0):
    name = "greedy" if name in (None, "", "greedy") else str(name)
    if name == "greedy":
        return dict(GREEDY_CAPTION_SAMPLING)
    if name == "qwen3":
        cfg = dict(QWEN3_CAPTION_SAMPLING)
        cfg["seed"] = int(seed)
        return cfg
    raise ValueError("unknown caption sampling: " + str(name))



@dataclass(frozen=True)
class ImageFrame:
    image: object
    key: str
    grid: tuple
    path: str = None


@dataclass(frozen=True)
class EnginePrompt:
    token_ids: tuple
    expected_ids: tuple
    frames: tuple
    answer_span: object = None
    raw_label_span: object = None


def caption_nll(output, prompt):
    """Return every target logprob, or None when a cache hit hid target rows."""
    if tuple(output.prompt_token_ids) != prompt.expected_ids:
        raise ValueError("vLLM changed the prepared multimodal token sequence")
    start, end = prompt.answer_span
    # A cached hidden state does not reconstruct its target logprob. In
    # particular, old vLLM versions can expose uninitialised cached rows.
    # Validate computation coverage, not just plausible dictionary contents.
    cached = getattr(output, "num_cached_tokens", None)
    if cached is None:
        return None
    if start <= cached:
        return None
    rows = output.prompt_logprobs
    if rows is None:
        return None
    # vLLM's newer GPU runner returns [None, suffix logprobs...] after
    # a cache hit, whereas older runners used a full-length container.
    offset = len(prompt.expected_ids) - len(rows)
    if offset not in (0, cached):
        return None
    result = []
    for pos in range(start, end):
        token = prompt.expected_ids[pos]
        row = rows[pos - offset]
        if row is None or token not in row:
            return None
        nll = -float(row[token].logprob)
        if not math.isfinite(nll):
            raise ValueError("non-finite caption NLL")
        result.append(nll)
    return result


def build_qwen_vllm_engine(model_path, model_kind="thinking", **kwargs):
    if model_kind == "thinking":
        return QwenThinkingEngine(model_path, **kwargs)
    if model_kind == "instruct":
        return QwenInstructEngine(model_path, **kwargs)
    if model_kind == "qwen35":
        return Qwen35Engine(model_path, **kwargs)
    raise ValueError("unknown model_kind: %s" % model_kind)


class QwenVLLMEngine(MultimodalRequestMixin):
    def __init__(self, model_path, model_kind="thinking", max_pixels=262144,
                 transport=None, base_url=None, served_model=None, timeout=600,
                 expect_max_model_len=None, expect_gpu_memory_utilization=None,
                 expect_no_prefix_cache=False, expect_enforce_eager=False):
        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        if model_kind == "qwen35":
            from .qwen35_prompt import (
                checkpoint_identity, generation_prefix_text, policy_from_processor,
                template_fingerprint_text,
            )
            policy = policy_from_processor(self.processor)
            self.tokenizer = TokenizerShim(self.processor, policy=policy)
        else:
            self.tokenizer = TokenizerShim(self.processor)
        self.answer_policy = self.tokenizer.answer_policy
        self.model_kind = model_kind
        if model_kind == "thinking" and self.answer_policy.mode != "closed_think_prefix":
            raise ValueError("the vLLM adapter requires Qwen3-VL Thinking")
        if model_kind == "instruct" and self.answer_policy.mode != "instruct":
            raise ValueError("Instruct engine requires an Instruct chat template")
        if model_kind == "qwen35" and self.answer_policy.mode != "official_empty_think":
            raise ValueError("Qwen3.5 engine requires the official empty-thinking prefix")
        if not self.answer_policy.eos_token_ids:
            raise ValueError("answer policy is missing frozen EOS ids")
        self.max_pixels = max_pixels
        self.max_model_len = 8192
        self.prefix_cache = True
        self.SamplingParams = SamplingParams
        self.caption_sampling = dict(GREEDY_CAPTION_SAMPLING)
        self.close_id = self.tokenizer.convert_tokens_to_ids("</think>")
        self.calls = []
        self.served_model = served_model
        self.base_url = base_url
        self._sent_mm_uuids = set()
        if model_kind == "qwen35":
            template = template_fingerprint_text(self.processor)
            generation = generation_prefix_text(self.processor)
        else:
            template = self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
                tokenize=False, add_generation_prompt=True)
            generation = template
        self.local_template_sha256 = hashlib.sha256(template.encode("utf-8")).hexdigest()
        self.generation_prefix_sha256 = hashlib.sha256(generation.encode("utf-8")).hexdigest()
        self.settings = dict(model_path=str(Path(model_path).resolve()), max_pixels=max_pixels,
                             max_model_len=self.max_model_len, prefix_cache=self.prefix_cache,
                             dtype="bfloat16", model_kind=model_kind,
                             chat_template_sha256=self.local_template_sha256,
                             eos_token_ids=list(self.answer_policy.eos_token_ids),
                             answer_policy_mode=self.answer_policy.mode,
                             transport="livestar_http", transport_schema=1)
        if model_kind == "qwen35":
            self.settings.update(
                generation_prefix_sha256=self.generation_prefix_sha256,
                thinking_policy=dict(
                    allowed=self.answer_policy.thinking_allowed,
                    template_has_thinking=self.answer_policy.template_has_thinking,
                    enable_thinking=self.answer_policy.enable_thinking,
                    mode=self.answer_policy.mode,
                ),
                checkpoint=checkpoint_identity(model_path, self.processor),
            )
        if transport is not None:
            self.transport = transport
            info = getattr(transport, "info", None)
        else:
            if not base_url:
                raise ConnectionError("missing --vllm-base-url. " + CONNECT_HINT)
            self.transport = VLLMHttpClient(base_url, timeout=timeout)
            info = self.transport.connect()
        if info:
            self._apply_info(info, expect_max_model_len, expect_gpu_memory_utilization,
                             expect_no_prefix_cache, expect_enforce_eager)
        self.server_info = info or {}
        self.server_instance_id = (info or {}).get("server_instance_id") or "local-test"
        self.session_lock = ExperimentLock(self.server_instance_id)
        self.cache = EngineCache(self.transport, on_mm_clear=self._forget_mm)

    def load_frame(self, path, expected_sha256=None):
        payload = Path(path).read_bytes()
        key = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and key != expected_sha256:
            raise ValueError("frame identity changed: " + str(path))
        with Image.open(BytesIO(payload)) as image:
            image = image.convert("RGB")
        grid = frame_grid(image.height, image.width, self.max_pixels)
        return ImageFrame(image, key, grid, path=str(Path(path).resolve()))

    def prepare(self, history, question, frames, caption=None, self_check=False,
                thought_ids=(), native_thinking=False):
        frames = tuple(frames)
        if self_check:
            frames += (frames[-1],)
        if (native_thinking or thought_ids) and self.model_kind != "thinking":
            raise ValueError("Instruct engine does not accept thought_ids")
        purpose = "planner" if native_thinking else "answer"
        prefix, full = build_texts(self.processor, history, question, caption,
                                  self.answer_policy, purpose)
        grids = [frame.grid for frame in frames]
        # Check marker/image parity before handing an input to the engine.
        expanded_prefix = expand_image_pads(prefix, grids, MERGE_SIZE)
        expanded_full = expand_image_pads(full, grids, MERGE_SIZE)
        token_ids = self.tokenizer(full).input_ids
        expected = self.tokenizer(expanded_full).input_ids
        span = None
        if caption is not None:
            if thought_ids or native_thinking:
                raise ValueError("gate scoring must use the empty thinking prefix")
            span = locate_answer_span(self.tokenizer, self.tokenizer(expanded_prefix).input_ids,
                                      expected, caption, include_turn_end=False)
        if thought_ids:
            thought_ids = tuple(int(t) for t in thought_ids)
            forbidden = set(self.answer_policy.eos_token_ids + self.answer_policy.suppressed_token_ids)
            if any(t in forbidden for t in thought_ids):
                raise ValueError("structural token in transferred thinking")
            text = self.tokenizer.decode(thought_ids)
            if any(t in forbidden for t in self.tokenizer(text).input_ids):
                raise ValueError("structural spelling in transferred thinking")
            if native_thinking:
                token_ids += list(thought_ids)
                expected += list(thought_ids)
            else:
                tail = self.tokenizer("<think>\n\n</think>\n\n").input_ids
                if token_ids[-len(tail):] != tail or expected[-len(tail):] != tail:
                    raise ValueError("empty-thinking token boundary changed")
                suffix = (self.tokenizer("<think>\n").input_ids + list(thought_ids)
                          + self.tokenizer("\n</think>\n\n").input_ids)
                token_ids = token_ids[:-len(tail)] + suffix
                expected = expected[:-len(tail)] + suffix
        if len(expected) >= self.max_model_len:
            raise ValueError("prepared prompt exceeds the engine context limit")
        return EnginePrompt(tuple(token_ids), tuple(expected), frames, span)

    def _apply_info(self, info, expect_max_model_len=None, expect_gpu_memory_utilization=None,
                    expect_no_prefix_cache=False, expect_enforce_eager=False):
        model = info.get("model") or {}
        server_template = model.get("chat_template_sha256")
        if server_template and server_template != self.local_template_sha256:
            raise ValueError("server chat template does not match local processor")
        server_generation = model.get("generation_prefix_sha256")
        local_generation = getattr(self, "generation_prefix_sha256", None)
        if server_generation and local_generation and server_generation != local_generation:
            raise ValueError("server generation prefix does not match local enable_thinking policy")
        size = ((model.get("mm_processor_kwargs") or {}).get("size") or {})
        if "longest_edge" in size and int(size["longest_edge"]) != int(self.max_pixels):
            raise ValueError("client --max-pixels does not match server MM processor")
        if expect_max_model_len is not None and model.get("max_model_len") != expect_max_model_len:
            raise ValueError("server max_model_len differs from --engine-max-model-len")
        if expect_gpu_memory_utilization is not None:
            got = model.get("gpu_memory_utilization")
            if got is not None and abs(float(got) - float(expect_gpu_memory_utilization)) > 1e-6:
                raise ValueError("server gpu_memory_utilization differs")
        if expect_no_prefix_cache and model.get("prefix_cache"):
            raise ValueError("server has prefix cache enabled")
        if expect_enforce_eager and not model.get("enforce_eager"):
            raise ValueError("server enforce_eager is off")
        names = model.get("served_name")
        if self.served_model and names:
            names = [names] if isinstance(names, str) else list(names)
            if self.served_model not in names:
                raise ValueError("served model name does not match --vllm-model")
        server_eos = [int(t) for t in (model.get("eos_token_ids") or [])]
        local_eos = {int(t) for t in self.answer_policy.eos_token_ids}
        # Official serve info may advertise only tokenizer.eos_token_id
        # (151645). Instruct policy also stops on <|endoftext|> (151643);
        # generate() already sends the full local stop set. Reject unknown
        # server ids, not a reported subset.
        if server_eos and set(server_eos) - local_eos:
            raise ValueError("server EOS ids do not match the local tokenizer")
        self.max_model_len = int(model.get("max_model_len") or self.max_model_len)
        self.prefix_cache = bool(model.get("prefix_cache", True))
        self.settings.update(
            max_model_len=self.max_model_len, prefix_cache=self.prefix_cache,
            gpu_memory_utilization=model.get("gpu_memory_utilization"),
            enforce_eager=model.get("enforce_eager"),
            dtype=model.get("dtype") or "bfloat16",
            engine_fingerprint=info.get("engine_fingerprint"),
        )

    def prepare_ids(self, history, question, frames, label_ids, self_check=False):
        """Append exact label token ids after the Instruct/Thinking generation prefix."""
        frames = tuple(frames)
        if self_check:
            if not frames:
                raise ValueError("self-check needs a current frame to duplicate")
            frames += (frames[-1],)
        prefix, _ = build_texts(self.processor, history, question, None,
                                 self.answer_policy, "answer")
        grids = [frame.grid for frame in frames]
        if frames:
            expanded_prefix = expand_image_pads(prefix, grids, MERGE_SIZE)
        else:
            if "<|image_pad|>" in prefix:
                raise ValueError("text-only request still contains image pads")
            expanded_prefix = prefix
        raw = list(self.tokenizer(prefix).input_ids)
        expected = list(self.tokenizer(expanded_prefix).input_ids)
        labels = tuple(int(t) for t in label_ids)
        raw_span = (len(raw), len(raw) + len(labels))
        expanded_span = (len(expected), len(expected) + len(labels))
        raw.extend(labels)
        expected.extend(labels)
        if len(expected) >= self.max_model_len:
            raise ValueError("prepared prompt exceeds the engine context limit")
        prompt = EnginePrompt(tuple(raw), tuple(expected), frames, expanded_span, raw_span)
        return prompt

    def _run(self, prompt, params, kind):
        output, call = self._send_mm(prompt, kind, self.transport.generate, params)
        if tuple(output.prompt_token_ids) != prompt.expected_ids:
            raise ValueError("vLLM multimodal expansion differs from the HF protocol")
        output_tokens = len(output.outputs[0].token_ids) if getattr(output, "outputs", None) else None
        cached = getattr(output, "num_cached_tokens", None)
        call.update(prompt_tokens=len(prompt.expected_ids), cached_tokens=cached,
                    output_tokens=output_tokens)
        spec = getattr(output, "speculative_decoding", None)
        if spec is not None:
            call["speculative_decoding"] = spec
        self.calls.append(call)
        return output

    def score(self, prompt):
        if prompt.answer_span is None:
            raise ValueError("score requires a caption span")
        start = time.perf_counter()
        params = self.SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0,
                                     skip_reading_prefix_cache=not self.prefix_cache)
        if backends.vllm_http.supports_local_prompt_logprobs(self.transport):
            params.prompt_logprobs_start, params.prompt_logprobs_end = (
                prompt.answer_span
            )
        output = self._run(prompt, params, "score")
        nll = caption_nll(output, prompt)
        fallback = nll is None
        if fallback:
            # Repeated identical scores may cache part/all of the labels.
            # Pay a fresh score; never silently shorten the gate's target span.
            params.skip_reading_prefix_cache = True
            params.prompt_logprobs_start = None
            params.prompt_logprobs_end = None
            output = self._run(prompt, params, "score_cache_fallback")
            nll = caption_nll(output, prompt)
        if nll is None:
            raise RuntimeError("fresh vLLM scoring did not return every caption logprob")
        a, b = prompt.answer_span
        return dict(token_ids=list(prompt.expected_ids[a:b]), token_nll=nll,
                    ppl=math.exp(sum(nll) / len(nll)), cache_fallback=fallback,
                    seconds=time.perf_counter() - start)

    def generate(self, prompt, max_tokens=64, thinking=False, temporal_draft_ids=None):
        if max_tokens < 1 or len(prompt.expected_ids) + max_tokens > self.max_model_len:
            raise ValueError("generation budget exceeds the engine context limit")
        suppressed = set(self.answer_policy.suppressed_token_ids)
        stops = list(self.answer_policy.eos_token_ids)
        if thinking:
            # Match the native HF thinking policy: unexpected controls are
            # diagnosed, not silently replaced by a different next token.
            suppressed.clear()
            stops.append(self.close_id)
        params = self.SamplingParams(temperature=0, max_tokens=max_tokens,
                                     skip_reading_prefix_cache=not self.prefix_cache,
                                     repetition_penalty=1.05, stop_token_ids=stops,
                                     bad_words=[self.tokenizer.decode([t]) for t in sorted(suppressed)],
                                     skip_special_tokens=False)
        if temporal_draft_ids is not None:
            if thinking or self.model_kind not in ("instruct", "qwen35"):
                raise ValueError("temporal decoding requires Qwen3-VL Instruct or non-thinking Qwen3.5")
            if not self.server_info.get("capabilities", {}).get("temporal_spec_v1"):
                raise ValueError("server does not support temporal_spec_v1")
            draft = tuple(temporal_draft_ids)
            if not 1 <= len(draft) <= 512 or any(type(t) is not int or t < 0 for t in draft):
                raise ValueError("temporal draft must contain 1..512 token IDs")
            params.temporal_draft_ids = draft
        output = self._run(prompt, params, "think" if thinking else "answer")
        result = output.outputs[0]
        ids = list(result.token_ids)
        if thinking:
            forbidden = set(self.answer_policy.suppressed_token_ids) - {self.close_id}
            if any(t in forbidden for t in ids):
                raise ValueError("invalid thinking control")
            closed = bool(ids and ids[-1] == self.close_id)
            if ids and ids[-1] in self.answer_policy.eos_token_ids:
                raise ValueError("EOS before thinking closure")
            body = ids[:-1] if closed else ids
            text = self.tokenizer.decode(body)
        else:
            closed = False
            body = ids
            text = self.answer_policy.decode_answer(self.tokenizer, ids)
        result_data = dict(text=text, token_ids=ids, body_ids=body, natural_close=closed,
                    finish_reason=result.finish_reason, stop_reason=result.stop_reason,
                    cached_tokens=getattr(output, "num_cached_tokens", 0))
        if temporal_draft_ids is not None:
            result_data["speculative_decoding"] = getattr(output, "speculative_decoding", None)
            if result_data["speculative_decoding"] is None:
                raise RuntimeError("temporal response is missing acceptance evidence")
        return result_data

    def generate_raw(self, prompt, max_tokens, kind="answer", token_logprobs=False,
                     repetition_penalty=None):
        """``token_logprobs``: also return ``token_nll``, the NLL of each body token as sampled.
        ``repetition_penalty`` overrides the caption sampling's."""
        if max_tokens < 1 or len(prompt.expected_ids) + max_tokens > self.max_model_len:
            raise ValueError("generation budget exceeds the engine context limit")
        suppressed = set(self.answer_policy.suppressed_token_ids)
        stops = list(self.answer_policy.eos_token_ids)
        sampling = getattr(self, "caption_sampling", None) or GREEDY_CAPTION_SAMPLING
        if repetition_penalty is None:
            repetition_penalty = sampling.get("repetition_penalty", 1.05)
        extra = dict(logprobs=0) if token_logprobs else {}
        params = self.SamplingParams(
            temperature=float(sampling.get("temperature", 0)),
            max_tokens=max_tokens,
            skip_reading_prefix_cache=not self.prefix_cache,
            repetition_penalty=float(repetition_penalty),
            stop_token_ids=stops,
            bad_words=[self.tokenizer.decode([t]) for t in sorted(suppressed)],
            skip_special_tokens=False,
            top_p=float(sampling.get("top_p", 1.0)),
            top_k=int(sampling.get("top_k", -1)),
            presence_penalty=float(sampling.get("presence_penalty", 0.0)),
            seed=sampling.get("seed"),
            **extra,
        )
        output = self._run(prompt, params, kind)
        result = output.outputs[0]
        ids = list(result.token_ids)
        eos = set(self.answer_policy.eos_token_ids)
        hit_eos = bool(ids and ids[-1] in eos)
        body = ids[:-1] if hit_eos else ids
        forbidden = set(self.answer_policy.suppressed_token_ids)
        if any(t in forbidden for t in body):
            raise ValueError("structural token in generated body")
        try:
            text = self.tokenizer.decode(body, skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
        except TypeError:
            text = self.tokenizer.decode(body, skip_special_tokens=False)
        out = dict(text=text, token_ids=ids, body_ids=body, hit_eos=hit_eos,
                   finish_reason=result.finish_reason, stop_reason=result.stop_reason,
                   cached_tokens=getattr(output, "num_cached_tokens", 0))
        if token_logprobs:
            rows = getattr(result, "logprobs", None)
            if rows is None or len(rows) < len(body):
                raise ValueError("vLLM returned no logprob for some generated token")
            out["token_nll"] = [-float(row[token].logprob) for token, row in zip(body, rows)]
        return out

    def beam_search(self, prompt, beam_width, max_tokens, *, repetition_penalty=1.0,
                    presence_penalty=0.0):
        if repetition_penalty != 1.0:
            raise ValueError("beam currently supports repetition_penalty=1.0 only")
        if not -2.0 <= presence_penalty <= 2.0:
            raise ValueError("beam presence_penalty must be between -2 and 2")
        if presence_penalty and not self.server_info.get('capabilities', {}).get('beam_presence_penalty'):
            raise ValueError("service does not support beam presence_penalty; update the plugin "
                             "and serve with --logprobs-mode processed_logprobs")
        def send(body):
            payload = dict(body)
            payload.update(beam_width=beam_width, max_tokens=max_tokens, temperature=0.0,
                           length_penalty=1.0, ignore_eos=False, include_stop_str_in_output=True)
            if presence_penalty:
                payload.update(repetition_penalty=repetition_penalty,
                               presence_penalty=presence_penalty)
            return self.transport.beam_search(payload)

        (sequences, prompt_ids), call = self._send_mm(prompt, "beam", send)
        if prompt_ids != prompt.expected_ids:
            raise ValueError("vLLM multimodal expansion differs from the HF protocol")
        prompt_len = len(prompt.expected_ids)
        parsed = []
        for seq in sequences:
            tokens = tuple(int(t) for t in (seq.tokens if hasattr(seq, "tokens") else seq))
            if tokens[:prompt_len] != prompt.expected_ids:
                raise ValueError("beam sequence does not start with the expanded prompt")
            parsed.append(seq)
        call.update(prompt_tokens=prompt_len, cached_tokens=None, output_tokens=None,
                    beam_width=beam_width)
        if presence_penalty:
            call.update(repetition_penalty=repetition_penalty, presence_penalty=presence_penalty)
        self.calls.append(call)
        return parsed, call["seconds"]

    def parse_beam_sequences(self, sequences, prompt, k):
        """Adapter: vLLM sequences → ``BeamCandidate`` (EOS excluded)."""
        from .beam_results import parse_beam_sequences as parse

        def decode(ids):
            try:
                return self.tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            except TypeError:
                return self.tokenizer.decode(ids, skip_special_tokens=False)

        return parse(
            sequences,
            prompt.expected_ids,
            self.answer_policy.eos_token_ids,
            k,
            decode=decode,
        )

    def reset_cache(self, multimodal=False):
        self.cache.clear("reset_cache", multimodal=multimodal)
        if multimodal:
            self._forget_mm()


class QwenThinkingEngine(QwenVLLMEngine):
    def __init__(self, model_path, **kwargs):
        kwargs.setdefault("model_kind", "thinking")
        super().__init__(model_path, **kwargs)


class QwenInstructEngine(QwenVLLMEngine):
    def __init__(self, model_path, **kwargs):
        kwargs.setdefault("model_kind", "instruct")
        super().__init__(model_path, **kwargs)


class Qwen35Engine(QwenVLLMEngine):
    def __init__(self, model_path, **kwargs):
        kwargs.setdefault("model_kind", "qwen35")
        super().__init__(model_path, **kwargs)
