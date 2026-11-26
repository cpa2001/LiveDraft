"""HTTP client for the LiveStar vLLM plugin. No vLLM import."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import socket
import time
import uuid
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SCHEMA_VERSION = 1
DEFAULT_BASE_URL = "http://127.0.0.1:8002"
CONNECT_HINT = (
    "vLLM LiveStar plugin is not reachable. Start it with: "
    "bash shell/scripts/qwen3vl_vllm_service.sh serve <model> "
    "[official vllm serve args]"
)
REQUIRED_CAPABILITIES = ("generate", "beam_search", "cache_clear")


@dataclass
class SamplingParams:
    temperature=0.0
    max_tokens=16
    prompt_logprobs=None
    skip_reading_prefix_cache=False
    repetition_penalty=1.0
    stop_token_ids=None
    bad_words=None
    skip_special_tokens=True
    top_p=1.0
    top_k=-1
    presence_penalty=0.0
    seed=None
    logprobs=None
    prompt_logprobs_start: int | None = None
    prompt_logprobs_end: int | None = None

    def __init__(
        self,
        temperature=0.0,
        max_tokens=16,
        prompt_logprobs=None,
        skip_reading_prefix_cache=False,
        repetition_penalty=1.0,
        stop_token_ids=None,
        bad_words=None,
        skip_special_tokens=True,
        top_p=1.0,
        top_k=-1,
        presence_penalty=0.0,
        seed=None,
        logprobs=None,
        prompt_logprobs_start: int | None = None,
        prompt_logprobs_end: int | None = None,
        **extra,
    ):
        if extra:
            raise TypeError("unrecognized sampling fields: %s" % sorted(extra))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_logprobs = prompt_logprobs
        self.skip_reading_prefix_cache = skip_reading_prefix_cache
        self.repetition_penalty = repetition_penalty
        self.stop_token_ids = stop_token_ids
        self.bad_words = bad_words
        self.skip_special_tokens = skip_special_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.logprobs = logprobs
        self.prompt_logprobs_start = prompt_logprobs_start
        self.prompt_logprobs_end = prompt_logprobs_end


@dataclass
class Logprob:
    logprob = 0.0

    def __init__(self, logprob):
        self.logprob = logprob


@dataclass
class CompletionOutput:
    token_ids = None
    finish_reason = None
    stop_reason = None
    logprobs = None

    def __init__(self, token_ids, finish_reason=None, stop_reason=None, logprobs=None):
        self.token_ids = list(token_ids)
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason
        self.logprobs = logprobs


class GenerateOutput:
    def __init__(self, prompt_token_ids, num_cached_tokens, prompt_logprobs, outputs,
                 request_id=None, server_instance_id=None, speculative_decoding=None):
        self.prompt_token_ids = list(prompt_token_ids)
        self.num_cached_tokens = num_cached_tokens
        self.prompt_logprobs = prompt_logprobs
        self.outputs = outputs
        self.request_id = request_id
        self.server_instance_id = server_instance_id
        self.speculative_decoding = speculative_decoding


class BeamSequence:
    def __init__(self, tokens, logprobs=None, finish_reason=None, stop_reason=None):
        self.tokens = list(tokens)
        self.logprobs = logprobs
        self.finish_reason = finish_reason
        self.stop_reason = stop_reason


def restore_logprob_rows(rows):
    if rows is None:
        return None
    restored = []
    for row in rows:
        if row is None:
            restored.append(None)
            continue
        converted = {}
        for key, value in row.items():
            token = int(key)
            if isinstance(value, dict):
                logprob = value.get("logprob")
            else:
                logprob = getattr(value, "logprob", value)
            if logprob is None:
                converted[token] = None
            else:
                converted[token] = Logprob(float(logprob))
        restored.append(converted)
    return restored


def sampling_to_dict(params):
    out = {
        "temperature": getattr(params, "temperature", 0.0),
        "max_tokens": getattr(params, "max_tokens", 16),
        "prompt_logprobs": getattr(params, "prompt_logprobs", None),
        "skip_reading_prefix_cache": bool(getattr(params, "skip_reading_prefix_cache", False)),
        "repetition_penalty": getattr(params, "repetition_penalty", 1.0),
        "stop_token_ids": list(getattr(params, "stop_token_ids", None) or []),
        "bad_words": list(getattr(params, "bad_words", None) or []),
        "skip_special_tokens": getattr(params, "skip_special_tokens", True),
        "top_p": getattr(params, "top_p", 1.0),
        "top_k": getattr(params, "top_k", -1),
        "presence_penalty": getattr(params, "presence_penalty", 0.0),
        "seed": getattr(params, "seed", None),
    }
    # Sent only when asked: plugins before the field reject unknown sampling keys.
    if getattr(params, "logprobs", None) is not None:
        out["logprobs"] = params.logprobs
    for name in ("prompt_logprobs_start", "prompt_logprobs_end"):
        value: int | None = getattr(params, name, None)
        if value is not None:
            out[name] = value
    return out


class MultimodalRequestMixin:
    """Shared HTTP request mechanics for multimodal backend engines.

    Backend classes still own prompt construction, token expansion checks and
    model-specific scoring and generation.  This mixin only tracks image UUIDs
    accepted by the service, builds the transport payload, and retries a UUID
    cache miss with image paths.  It intentionally depends on the small frame
    protocol used by both backends instead of either model's prompt types.
    """

    def _forget_mm(self):
        self._sent_uuids().clear()

    def _sent_uuids(self):
        sent = getattr(self, "_sent_mm_uuids", None)
        if sent is None:
            self._sent_mm_uuids = set()
            sent = self._sent_mm_uuids
        return sent

    def _mm_uuid_only(self):
        capabilities = (getattr(self, "server_info", None) or {}).get(
            "capabilities"
        ) or {}
        return bool(capabilities.get("mm_uuid_only"))

    def _image_parts(self, frames, force_bytes=False):
        sent = self._sent_uuids()
        allow_omit = self._mm_uuid_only() and not force_bytes
        provided = set()
        images = []
        n_bytes = 0
        n_uuid = 0
        for frame in frames:
            path = getattr(frame, "path", None)
            if getattr(frame, "image", None) is None and not path:
                continue
            key = frame.key
            if allow_omit and (key in sent or key in provided):
                images.append({"uuid": key})
                n_uuid += 1
                continue
            if not path:
                raise ValueError("image frame is missing a filesystem path")
            images.append({"uuid": key, "path": path})
            provided.add(key)
            n_bytes += 1
        omitted = tuple(part["uuid"] for part in images if "path" not in part)
        return images, n_bytes, n_uuid, omitted

    def _payload(self, prompt, params=None, force_bytes=False):
        body, _, _, _ = self._build_body(prompt, params, force_bytes)
        return body

    def _build_body(self, prompt, params=None, force_bytes=False):
        images, n_bytes, n_uuid, omitted = self._image_parts(
            prompt.frames, force_bytes=force_bytes
        )
        body = dict(
            schema_version=1,
            request_id=uuid.uuid4().hex,
            token_ids=list(prompt.token_ids),
            images=images,
        )
        if self.served_model:
            body["model"] = self.served_model
        if params is not None:
            body["sampling"] = sampling_to_dict(params)
            draft = getattr(params, "temporal_draft_ids", None)
            if draft is not None:
                body["temporal_draft_ids"] = list(draft)
        return body, n_bytes, n_uuid, omitted

    @staticmethod
    def _is_mm_cache_miss(exc):
        text = str(exc)
        return "Cache miss" in text and "data is not provided" in text

    def _send_mm(self, prompt, kind, send, params=None):
        started = time.perf_counter()
        force_bytes = False
        fallback = False
        body = None
        n_bytes = 0
        n_uuid = 0
        result = None
        for attempt in range(2):
            body, n_bytes, n_uuid, omitted = self._build_body(
                prompt, params, force_bytes
            )
            try:
                result = send(body)
                break
            except RuntimeError as exc:
                if attempt == 0 and omitted and self._is_mm_cache_miss(exc):
                    for key in omitted:
                        self._sent_uuids().discard(key)
                    force_bytes = True
                    fallback = True
                    continue
                raise
        self._sent_uuids().update(part["uuid"] for part in body["images"])
        seconds = time.perf_counter() - started
        return result, dict(
            kind=kind,
            seconds=seconds,
            images_with_bytes=n_bytes,
            images_uuid_only=n_uuid,
            mm_cache_fallback=fallback,
        )


def supports_local_prompt_logprobs(transport: object) -> bool:
    """Return whether this connected service supports bounded prompt scores."""
    info: object = getattr(transport, "info", None)
    return (
        isinstance(info, dict)
        and info.get("capabilities", {}).get("local_prompt_logprobs_v1") is True
    )


def parse_generate_response(data):
    cached = data["num_cached_tokens"] if "num_cached_tokens" in data else None
    outputs = []
    for item in data.get("outputs") or []:
        outputs.append(CompletionOutput(
            item.get("token_ids") or [],
            finish_reason=item.get("finish_reason"),
            stop_reason=item.get("stop_reason"),
            logprobs=restore_logprob_rows(item.get("logprobs")),
        ))
    return GenerateOutput(
        data["prompt_token_ids"], cached, restore_logprob_rows(data.get("prompt_logprobs")),
        outputs, request_id=data.get("request_id"),
        server_instance_id=data.get("server_instance_id"),
        speculative_decoding=data.get("speculative_decoding"))


def parse_beam_response(data):
    prompt_ids = tuple(int(t) for t in data["prompt_token_ids"])
    sequences = []
    for item in data.get("outputs") or data.get("sequences") or []:
        generated = [int(t) for t in item.get("token_ids") or []]
        sequences.append(BeamSequence(
            list(prompt_ids) + generated,
            logprobs=restore_logprob_rows(item.get("logprobs")),
            finish_reason=item.get("finish_reason"),
            stop_reason=item.get("stop_reason"),
        ))
    return sequences, prompt_ids


class VLLMHttpClient:
    def __init__(self, base_url, timeout=600, api_key=None):
        self.base_url = str(base_url).rstrip("/")
        self.timeout = timeout
        self.api_key = api_key or os.environ.get("VLLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.info = None

    def connect(self):
        try:
            self._request("GET", "/health")
        except Exception as exc:
            raise ConnectionError(CONNECT_HINT) from exc
        try:
            info = self._request("GET", "/v1/livestar/info")
        except ConnectionError:
            raise
        except Exception as exc:
            raise ConnectionError("LiveStar plugin missing at %s. %s" % (self.base_url, CONNECT_HINT)) from exc
        if not isinstance(info, dict) or info.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported livestar schema")
        capabilities = info.get("capabilities") or {}
        for name in REQUIRED_CAPABILITIES:
            if not capabilities.get(name):
                raise ValueError("plugin missing capability %s" % name)
        self.info = info
        return info

    def generate(self, payload):
        return parse_generate_response(self._request("POST", "/v1/livestar/generate", payload))

    def beam_search(self, payload):
        return parse_beam_response(self._request("POST", "/v1/livestar/beam_search", payload))

    def gated_generate(self, payload):
        if not self.info.get('capabilities', {}).get('top1_gated_generate_v1'):
            raise RuntimeError('server lacks top1_gated_generate_v1')
        return self._request('POST', '/v1/livestar/gated_generate', payload)

    def clear_cache(self, reason="explicit", multimodal=True):
        return self._request("POST", "/v1/livestar/cache/clear", {
            "schema_version": SCHEMA_VERSION,
            "request_id": uuid.uuid4().hex,
            "reason": reason,
            "multimodal": multimodal,
        })

    def _request(self, method, path, body=None):
        url = self.base_url + path
        headers = {"Accept": "application/json"}
        data = None
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                if not raw:
                    return {}
                return json.loads(raw.decode("utf-8"))
        except HTTPError as exc:
            payload = exc.read()
            detail = payload.decode("utf-8", "replace") if payload else str(exc)
            if exc.code == 404 and path == "/v1/livestar/info":
                raise ConnectionError("LiveStar plugin missing at %s. %s" % (self.base_url, CONNECT_HINT))
            raise RuntimeError("HTTP %s %s: %s" % (exc.code, path, detail)) from exc
        except (URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, socket.timeout) or isinstance(exc, (TimeoutError, socket.timeout)):
                raise TimeoutError("request timed out; GPU work may still be running") from exc
            raise ConnectionError(CONNECT_HINT) from exc


class EngineCache:
    def __init__(self, transport, log_path=None, on_mm_clear=None):
        self.transport = transport
        self.log_path = Path(log_path) if log_path else None
        self.on_mm_clear = on_mm_clear
        self.clears = 0

    def clear(self, reason="explicit", multimodal=True):
        row = self.transport.clear_cache(reason=reason, multimodal=multimodal)
        if not row.get("success"):
            raise RuntimeError("vLLM refused to clear its prefix KV cache")
        self.clears += 1
        if multimodal and self.on_mm_clear is not None:
            self.on_mm_clear()
        if self.log_path is not None:
            with self.log_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        return row


class ExperimentLock:
    def __init__(self, instance_id):
        self.instance_id = instance_id
        self.path = "/tmp/livestar-vllm-%s.lock" % instance_id
        self._fp = None
        self._depth = 0

    def acquire(self):
        if self._depth:
            self._depth += 1
            return True
        self._fp = open(self.path, "w")
        fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
        self._depth = 1
        return True

    def try_acquire(self):
        if self._depth:
            self._depth += 1
            return True
        self._fp = open(self.path, "w")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._fp.close()
            self._fp = None
            return False
        self._depth = 1
        return True

    def release(self):
        if not self._depth:
            return
        self._depth -= 1
        if self._depth:
            return
        fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
        self._fp.close()
        self._fp = None


@contextmanager
def experiment(engine, reason="job"):
    lock = getattr(engine, "session_lock", None)
    acquired = False
    if lock is not None:
        lock.acquire()
        acquired = True
    try:
        engine.cache.clear("before:" + reason)
        yield engine
    finally:
        try:
            engine.cache.clear("after:" + reason)
        finally:
            if acquired:
                lock.release()
