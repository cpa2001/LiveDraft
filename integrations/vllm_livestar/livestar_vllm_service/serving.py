from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
import uuid
from pathlib import Path
from urllib.parse import unquote, urlparse

from fastapi import HTTPException, Request
from PIL import Image
from vllm.entrypoints.chat_utils import AsyncMultiModalItemTracker
from vllm.entrypoints.generate.beam_search.online import BeamSearchOnlineMixin
from vllm.inputs import TokensPrompt
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.utils.async_utils import collect_from_async_generator

from . import PLUGIN_NAME, PLUGIN_VERSION, SCHEMA_VERSION
from .protocol import BeamSearchRequest, CacheClearRequest, GenerateRequest, require_schema
from .temporal_proposer import QWEN3_5_FAMILY_TYPES, supports_temporal_model


def _local_image_path(raw):
    if raw.startswith("file:"):
        parsed = urlparse(raw)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            raise HTTPException(status_code=400, detail="image path must be a local file")
        path = Path(unquote(parsed.path))
    elif raw.startswith(("http://", "https://", "data:")):
        return None
    else:
        path = Path(raw)
    path = path.expanduser().resolve()
    if not path.is_file():
        raise HTTPException(status_code=400, detail="image path is not a file")
    return path


def _bind_image(parser, image):
    raw = image.path or image.data_url
    if not raw:
        parser.parse_image(None, image.uuid)
        return
    path = _local_image_path(raw)
    if path is None:
        parser.parse_image(raw, image.uuid)
        return
    try:
        with Image.open(path) as loaded:
            parsed = loaded.convert("RGB")
            parsed.load()
    except OSError as exc:
        raise HTTPException(status_code=400, detail="cannot read image path") from exc
    parser.parse_image_pil(parsed, image.uuid)


class RequestTracker:
    def __init__(self, inner):
        self._inner = inner
        self.ids = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def generate(self, prompt, sampling_params, request_id, **kwargs):
        self.ids.append(request_id)
        return self._inner.generate(prompt, sampling_params, request_id, **kwargs)

    async def abort_all(self):
        if self.ids:
            await self._inner.abort(list(self.ids))


class _BeamAdapter(BeamSearchOnlineMixin):
    def __init__(self, renderer, engine_client):
        self.renderer = renderer
        self.engine_client = engine_client


class _PresencePenaltyTracker(RequestTracker):
    """Carry generated-token presence across native beam's one-token requests.

    Each native beam step moves its generated suffix into the next prompt, so
    SamplingParams.presence_penalty alone would see an empty output history.
    A per-beam logit bias implements the same subtraction before softmax.
    This requires processed_logprobs so native beam ranks penalized scores.
    """

    def __init__(self, inner, prompt_length, presence_penalty):
        super().__init__(inner)
        self.prompt_length = prompt_length
        self.presence_penalty = presence_penalty

    def generate(self, prompt, sampling_params, request_id, **kwargs):
        decoder = prompt['decoder_prompt'] if prompt['type'] == 'enc_dec' else prompt
        seen = set(decoder['prompt_token_ids'][self.prompt_length:])
        params = sampling_params.clone()
        params.logit_bias = {int(t): -self.presence_penalty for t in seen} or None
        params.repetition_penalty = 1.0
        params.presence_penalty = 0.0  # accounted for by the carried suffix above
        return super().generate(prompt, params, request_id, **kwargs)


class _SharedExclusive:
    """Requests share it; a cache clear holds it alone.

    vLLM resets the prefix cache only when no block is in use, so a clear waits for the requests
    in flight, and requests that arrive while it waits queue behind it.
    """

    def __init__(self):
        self._cond = asyncio.Condition()
        self._shared = 0
        self._exclusive = False
        self._waiting = 0

    @contextlib.asynccontextmanager
    async def shared(self):
        async with self._cond:
            await self._cond.wait_for(lambda: not self._exclusive and not self._waiting)
            self._shared += 1
        try:
            yield
        finally:
            async with self._cond:
                self._shared -= 1
                self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def exclusive(self):
        async with self._cond:
            self._waiting += 1
            try:
                await self._cond.wait_for(lambda: not self._exclusive and not self._shared)
            finally:
                self._waiting -= 1
                self._cond.notify_all()
            self._exclusive = True
        try:
            yield
        finally:
            async with self._cond:
                self._exclusive = False
                self._cond.notify_all()


class LiveStarServing:
    def __init__(self, engine_client, renderer, identity):
        self.engine_client = engine_client
        self.renderer = renderer
        self.identity = identity
        # Generate and beam requests run together; a cache clear runs alone.
        self.lock = _SharedExclusive()
        self.faulted = False
        self.clears = 0

    @classmethod
    async def create(cls, engine_client, state, args):
        online = getattr(state, "online_renderer", None)
        renderer = getattr(online, "renderer", None) or getattr(engine_client, "renderer", None)
        if renderer is None:
            raise RuntimeError("LiveStar plugin needs the official renderer")
        identity = _build_identity(engine_client, renderer, args)
        return cls(engine_client, renderer, identity)

    def info(self):
        return self.identity

    async def generate(self, request: GenerateRequest, raw_request: Request | None = None):
        async with self.lock.shared():
            self._reject_if_faulted()
            return await self._generate(request, raw_request)

    async def gated_generate(self, request, raw_request: Request | None = None):
        from .gated_generation import gated_generate
        # One shared lease covers both branches, including a score-cache retry.
        # Do not recursively acquire shared(): a queued clear would deadlock.
        async with self.lock.shared():
            self._reject_if_faulted()
            return await gated_generate(self, request, raw_request)

    async def _generate(self, request: GenerateRequest, raw_request: Request | None = None,
                        *, prompt_logprobs_suffix: list[int] | None = None):
        require_schema(request.schema_version)
        if (
            request.sampling.prompt_logprobs_start is not None
            or request.sampling.prompt_logprobs_end is not None
            or prompt_logprobs_suffix is not None
        ) and not self.identity.get("capabilities", {}).get(
            "local_prompt_logprobs_v1"
        ):
            raise HTTPException(
                status_code=400, detail="local prompt logprobs unavailable"
            )
        if request.temporal_draft_ids is not None:
            if not self.identity.get("capabilities", {}).get("temporal_spec_v1"):
                raise HTTPException(status_code=400, detail="server does not support temporal_spec_v1")
            if request.sampling.temperature != 0 or request.sampling.prompt_logprobs is not None:
                raise HTTPException(status_code=400, detail="temporal decoding requires greedy generation")
            vocab_size = self.engine_client.vllm_config.model_config.get_vocab_size()
            if any(t < 0 or t >= vocab_size for t in request.temporal_draft_ids):
                raise HTTPException(status_code=400, detail="temporal draft token outside vocabulary")
        engine_input = await self._render(request.token_ids, request.images)
        sampling_spec = request.sampling
        if prompt_logprobs_suffix is not None:
            # Images can expand a placeholder into many tokens. Bind the score
            # range only after rendering, in the engine's final coordinates.
            # Keep the caller's request intact for the full-score fallback.
            expanded_ids = _prompt_ids(engine_input, None)
            start = len(expanded_ids) - len(prompt_logprobs_suffix)
            if (sampling_spec.prompt_logprobs is None or not prompt_logprobs_suffix
                    or start < 1 or expanded_ids[start:] != prompt_logprobs_suffix):
                raise ValueError('gate target suffix changed during multimodal rendering')
            sampling_spec = sampling_spec.model_copy(update=dict(
                prompt_logprobs_start=start, prompt_logprobs_end=len(expanded_ids)))
        sampling = _sampling_params(sampling_spec)
        if request.temporal_draft_ids is not None:
            sampling.extra_args = {"livestar_temporal_draft": request.temporal_draft_ids}
        tracker = RequestTracker(self.engine_client)
        watch = asyncio.create_task(self._watch(raw_request, tracker, request.request_id))
        try:
            outputs = await collect_from_async_generator(
                tracker.generate(engine_input, sampling, request.request_id))
        except asyncio.CancelledError:
            await tracker.abort_all()
            await self.engine_client.abort(request.request_id)
            raise
        finally:
            watch.cancel()
        final = outputs[-1] if outputs else None
        if final is None:
            raise HTTPException(status_code=500, detail="empty generate result")
        payload = _generate_payload(request.request_id, self.identity, engine_input, final)
        if sampling_spec.prompt_logprobs_start is not None:
            payload.update(prompt_logprobs_start=sampling_spec.prompt_logprobs_start,
                           prompt_logprobs_end=sampling_spec.prompt_logprobs_end)
        if self.identity.get("capabilities", {}).get("temporal_spec_v1"):
            choice = final.outputs[0]
            metrics = getattr(choice, "spec_decode_metrics", None)
            if metrics is None:
                raise HTTPException(status_code=500, detail="temporal acceptance metrics unavailable")
            payload["speculative_decoding"] = dict(
                metrics.to_dict(), method="temporal_gpu",
                source_draft_tokens=len(request.temporal_draft_ids or ()),
            )
        return payload

    async def beam_search(self, request: BeamSearchRequest, raw_request: Request | None = None):
        require_schema(request.schema_version)
        if request.include_stop_str_in_output is False:
            raise HTTPException(status_code=400, detail="include_stop_str_in_output must stay true")
        if request.presence_penalty and self.identity['model'].get('logprobs_mode') != 'processed_logprobs':
            raise HTTPException(status_code=400, detail=(
                'beam presence_penalty requires --logprobs-mode processed_logprobs; '
                'raw logprobs would silently rank unpenalized candidates'))
        async with self.lock.shared():
            self._reject_if_faulted()
            engine_input = await self._render(request.token_ids, request.images)
            params = BeamSearchParams(
                beam_width=request.beam_width,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                length_penalty=request.length_penalty,
                ignore_eos=request.ignore_eos,
                include_stop_str_in_output=True,
            )
            if request.presence_penalty:
                decoder = engine_input['decoder_prompt'] if engine_input['type'] == 'enc_dec' else engine_input
                tracker = _PresencePenaltyTracker(
                    self.engine_client, len(decoder['prompt_token_ids']), request.presence_penalty)
            else:
                tracker = RequestTracker(self.engine_client)
            adapter = _BeamAdapter(self.renderer, tracker)
            watch = asyncio.create_task(self._watch(raw_request, tracker, request.request_id))
            last = None
            try:
                async for output in adapter.beam_search(engine_input, request.request_id, params):
                    last = output
            except asyncio.CancelledError:
                await tracker.abort_all()
                await self.engine_client.abort(request.request_id)
                raise
            finally:
                watch.cancel()
            if last is None:
                raise HTTPException(status_code=500, detail="empty beam result")
            return _beam_payload(request.request_id, self.identity, engine_input, last)

    async def clear_cache(self, request: CacheClearRequest):
        require_schema(request.schema_version)
        async with self.lock.exclusive():
            started = time.perf_counter()
            prefix_ok = await self.engine_client.reset_prefix_cache()
            mm_called = False
            mm_done = False
            success = bool(prefix_ok)
            if prefix_ok and request.multimodal:
                mm_called = True
                try:
                    await self.engine_client.reset_mm_cache()
                    mm_done = True
                except Exception:
                    success = False
            elif not prefix_ok:
                success = False
            if success:
                self.clears += 1
                self.faulted = False
            else:
                self.faulted = True
            return {
                "schema_version": SCHEMA_VERSION,
                "request_id": request.request_id,
                "server_instance_id": self.identity["server_instance_id"],
                "reason": request.reason,
                "prefix_reset_result": bool(prefix_ok),
                "multimodal_called": mm_called,
                "multimodal_completed": mm_done,
                "success": success,
                "count": self.clears,
                "elapsed_seconds": time.perf_counter() - started,
            }

    def _reject_if_faulted(self):
        if self.faulted:
            raise HTTPException(
                status_code=409,
                detail="cache isolation fault; clear cache before another job",
            )

    async def _render(self, token_ids, images):
        model_config = self.engine_client.model_config
        tracker = AsyncMultiModalItemTracker(model_config)
        parser = tracker.create_parser()
        for image in images:
            _bind_image(parser, image)
        mm_data, mm_uuids = await tracker.resolve_items()
        prompt = TokensPrompt(prompt_token_ids=list(token_ids))
        if mm_data:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids:
            prompt["multi_modal_uuids"] = mm_uuids
        rendered = await self.renderer.render_cmpl_async([prompt])
        return rendered[0]

    async def _watch(self, raw_request, tracker, request_id):
        if raw_request is None:
            return
        try:
            while True:
                if await raw_request.is_disconnected():
                    await tracker.abort_all()
                    await self.engine_client.abort(request_id)
                    return
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return


def _sampling_params(spec):
    range_params: dict[str, int] = {}
    for name in ("prompt_logprobs_start", "prompt_logprobs_end"):
        value: int | None = getattr(spec, name, None)
        if value is not None:
            range_params[name] = value
    return SamplingParams(
        # Scores need no text. This also protects legacy runtimes whose cached
        # prompt rows could contain uninitialized tokenizer IDs.
        detokenize=spec.prompt_logprobs is None,
        temperature=spec.temperature,
        max_tokens=spec.max_tokens,
        prompt_logprobs=spec.prompt_logprobs,
        skip_reading_prefix_cache=spec.skip_reading_prefix_cache,
        repetition_penalty=spec.repetition_penalty,
        stop_token_ids=list(spec.stop_token_ids or []),
        bad_words=list(spec.bad_words or []),
        skip_special_tokens=spec.skip_special_tokens,
        top_p=spec.top_p,
        top_k=spec.top_k,
        presence_penalty=spec.presence_penalty,
        seed=spec.seed,
        logprobs=spec.logprobs,
        **range_params,
    )


def _prompt_ids(engine_input, output):
    if output is not None and output.prompt_token_ids:
        return list(output.prompt_token_ids)
    if engine_input.get("type") == "enc_dec":
        return list(engine_input["decoder_prompt"]["prompt_token_ids"])
    return list(engine_input.get("prompt_token_ids") or [])


def _dump_logprob_rows(rows):
    if rows is None:
        return None
    dumped = []
    for row in rows:
        if row is None:
            dumped.append(None)
            continue
        item = {}
        for token, value in row.items():
            logprob = getattr(value, "logprob", value)
            item[str(int(token))] = {"logprob": None if logprob is None else float(logprob)}
        dumped.append(item)
    return dumped


def _generate_payload(request_id, identity, engine_input, output):
    choice = output.outputs[0] if output.outputs else None
    cached = output.num_cached_tokens
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "server_instance_id": identity["server_instance_id"],
        "prompt_token_ids": _prompt_ids(engine_input, output),
        "num_cached_tokens": cached,
        "prompt_logprobs": _dump_logprob_rows(output.prompt_logprobs),
        "outputs": [{
            "token_ids": list(choice.token_ids) if choice is not None else [],
            "finish_reason": getattr(choice, "finish_reason", None),
            "stop_reason": getattr(choice, "stop_reason", None),
            "logprobs": _dump_logprob_rows(getattr(choice, "logprobs", None)),
        }],
    }


def _beam_payload(request_id, identity, engine_input, output):
    return {
        "schema_version": SCHEMA_VERSION,
        "request_id": request_id,
        "server_instance_id": identity["server_instance_id"],
        "prompt_token_ids": _prompt_ids(engine_input, output),
        "outputs": [{
            "token_ids": list(choice.token_ids),
            "logprobs": _dump_logprob_rows(choice.logprobs),
            "finish_reason": choice.finish_reason,
            "stop_reason": choice.stop_reason,
        } for choice in (output.outputs or [])],
    }


def _build_identity(engine_client, renderer, args):
    import importlib.metadata

    import torch
    import vllm

    vllm_config = engine_client.vllm_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    scheduler = vllm_config.scheduler_config
    parallel = vllm_config.parallel_config
    model_path = str(getattr(args, "model", None) or model_config.model)
    served = getattr(args, "served_model_name", None) or getattr(model_config, "served_model_name", None)
    mm_kwargs = getattr(args, "mm_processor_kwargs", None) or {}
    if not mm_kwargs:
        mm_kwargs = getattr(getattr(model_config, "multimodal_config", None), "mm_processor_kwargs", {}) or {}
    template_sha = _template_fingerprint(model_path)
    eos_ids = _eos_ids(renderer, model_path)
    prefix_cache = bool(getattr(cache_config, "enable_prefix_caching", False))
    enforce_eager = bool(getattr(args, "enforce_eager", False))
    seed = getattr(args, "seed", None)
    max_model_len = int(model_config.max_model_len)
    dtype = str(getattr(model_config, "dtype", "bfloat16"))
    gpu_util = getattr(cache_config, "gpu_memory_utilization", None)
    logprobs_mode = getattr(model_config, "logprobs_mode", "raw_logprobs")
    spec = getattr(vllm_config, "speculative_config", None)
    temporal = bool(spec is not None and spec.method == "temporal_gpu")
    spec_identity = {
        "method": spec.method if spec else None,
        "num_speculative_tokens": spec.num_speculative_tokens if spec else 0,
        "async_scheduling": getattr(scheduler, "async_scheduling", None),
    }
    if temporal and getattr(spec, "temporal_lookup", False):
        spec_identity["temporal_lookup"] = [spec.prompt_lookup_min, spec.prompt_lookup_max]
    hf = model_config.hf_config
    if temporal and not supports_temporal_model(hf):
        raise RuntimeError(
            "temporal_spec_v1 supports Qwen3-VL, Qwen3.5 and InternVL3/InternLM2; "
            f"got {getattr(hf, 'model_type', None)}"
        )
    if temporal and vllm_config.observability_config.per_request_spec_decode_metrics == "none":
        raise RuntimeError("temporal_spec_v1 requires per-request speculative decoding metrics")
    source_root = Path(vllm.__file__).resolve().parent
    native_digest = hashlib.sha256()
    native_sources = [
        "config/speculative.py",
        "config/vllm.py",
        "v1/outputs.py",
        "v1/core/sched/async_scheduler.py",
        "v1/worker/gpu_model_runner.py",
        "v1/core/sched/scheduler.py",
        "model_executor/models/qwen3_vl.py",
        "v1/sample/ops/bad_words.py",
        "sampling_params.py",
        "v1/core/kv_cache_manager.py",
        "v1/request.py",
        "v1/engine/input_processor.py",
        "v1/engine/logprobs.py",
        "entrypoints/openai/chat_completion/protocol.py",
    ]
    if getattr(hf, "model_type", None) in QWEN3_5_FAMILY_TYPES:
        native_sources.extend([
            "model_executor/models/qwen3_5.py",
            "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
            "v1/attention/backends/gdn_attn.py",
            "v1/worker/mamba_utils.py",
        ])
    for name in native_sources:
        native_digest.update((source_root / name).read_bytes())
    native_sha256 = native_digest.hexdigest()
    stable = {
        "model": model_path,
        "dtype": dtype,
        "quantization": getattr(model_config, "quantization", None),
        "max_model_len": max_model_len,
        "mm_processor_kwargs": mm_kwargs,
        "prefix_cache": prefix_cache,
        "enforce_eager": enforce_eager,
        "seed": seed,
        "plugin_version": PLUGIN_VERSION,
        "logprobs_mode": logprobs_mode,
        "speculative_decoding": spec_identity,
        "native_source_sha256": native_sha256,
    }
    fingerprint = hashlib.sha256(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()
    gpu = None
    if torch.cuda.is_available():
        gpu = {"name": torch.cuda.get_device_name(0)}
    return {
        "schema_version": SCHEMA_VERSION,
        "plugin": {
            "name": PLUGIN_NAME,
            "version": PLUGIN_VERSION,
            "source_sha256": _source_hash(),
        },
        "server_instance_id": uuid.uuid4().hex,
        "engine_fingerprint": fingerprint,
        "capabilities": {
            "top1_gated_generate_v1": True,
            "generate": True,
            "beam_search": True,
            "beam_presence_penalty": logprobs_mode == "processed_logprobs",
            "cache_clear": True,
            "prompt_logprobs": True,
            "local_prompt_logprobs_v1": (
                hasattr(SamplingParams, "prompt_logprobs_start")
                and not vllm_config.use_v2_model_runner
                and vllm_config.kv_transfer_config is None
                and not cache_config.kv_sharing_fast_prefill
                and logprobs_mode in ("raw_logprobs", "processed_logprobs")
            ),
            "exact_token_ids": True,
            "skip_reading_prefix_cache": True,
            "mm_uuids": True,
            "mm_uuid_only": True,
            "concurrent_requests": True,
            "temporal_spec_v1": temporal,
        },
        "model": {
            "path": model_path,
            "served_name": served,
            "dtype": dtype,
        "quantization": getattr(model_config, "quantization", None),
            "logprobs_mode": logprobs_mode,
            "max_model_len": max_model_len,
            "chat_template_sha256": template_sha,
            "generation_prefix_sha256": _generation_prefix_fingerprint(
                model_path
            ),
            "eos_token_ids": eos_ids,
            "mm_processor_kwargs": mm_kwargs,
            "limit_mm_per_prompt": getattr(args, "limit_mm_per_prompt", None),
            "prefix_cache": prefix_cache,
            "enforce_eager": enforce_eager,
            "gpu_memory_utilization": gpu_util,
            "max_num_seqs": getattr(scheduler, "max_num_seqs", None),
            "tensor_parallel_size": getattr(
                parallel, "tensor_parallel_size", None
            ),
            "data_parallel_size": getattr(parallel, "data_parallel_size", None),
            "seed": seed,
            "speculative_decoding": spec_identity,
        },
        "versions": {
            "vllm": _pkg_version("vllm"),
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
        },
        "gpu": gpu,
        "runtime": {
            "vllm_source": str(source_root),
            "native_source_sha256": native_sha256,
            "native_source_files": native_sources,
            "cudagraph_mode": str(
                vllm_config.compilation_config.cudagraph_mode
            ),
        },
    }


def _pkg_version(name):
    import importlib.metadata
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _template_fingerprint(model_path):
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        template = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
            tokenize=False, add_generation_prompt=True)
        return hashlib.sha256(template.encode("utf-8")).hexdigest()
    except Exception:
        return None


def _generation_prefix_fingerprint(model_path):
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        template = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return hashlib.sha256(template.encode("utf-8")).hexdigest()
    except Exception:
        return None


def _eos_ids(renderer, model_path=None):
    ids = []
    try:
        tokenizer = renderer.get_tokenizer()
        eos = getattr(tokenizer, "eos_token_id", None)
        if eos is not None:
            ids.append(int(eos))
        raw = getattr(getattr(tokenizer, "generation_config", None), "eos_token_id", None)
        if raw is None:
            raw = getattr(getattr(getattr(tokenizer, "tokenizer", None),
                                  "generation_config", None), "eos_token_id", None)
        if raw is not None:
            ids.extend(int(v) for v in ([raw] if isinstance(raw, int) else raw))
    except Exception:
        pass
    if model_path:
        try:
            raw = json.loads((Path(model_path) / "generation_config.json").read_text()).get("eos_token_id")
            if raw is not None:
                ids.extend(int(v) for v in ([raw] if isinstance(raw, int) else raw))
        except Exception:
            pass
    seen = set()
    out = []
    for token in ids:
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _source_hash():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("plugin.py", "protocol.py", "serving.py", "temporal_proposer.py",
                 "gated_generation.py"):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()
