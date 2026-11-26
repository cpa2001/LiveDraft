"""HTTP decoupling contracts only. Do not treat this as a full vLLM suite."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference")]

import backends.vllm_http

from backends.qwen3vl_vllm import EnginePrompt, caption_nll
from backends.vllm_http import (
    EngineCache,
    ExperimentLock,
    VLLMHttpClient,
    restore_logprob_rows,
)


def test_client_sources_stay_http_only():
    backend = (ROOT / "inference" / "backends" / "qwen3vl_vllm.py").read_text()
    assert "from vllm" not in backend and "import vllm" not in backend
    serve = (ROOT / "shell" / "scripts" / "qwen3vl_vllm_service.sh").read_text()
    assert 'bin/vllm" serve "$@"' in serve
    assert "qwen3vl_vllm_service.py" not in serve.split('if [[ "${1:-}" == "serve" ]]')[1].split("fi")[0]


def test_caption_nll_restores_json_keys_and_rejects_missing_cache_count():
    prompt = EnginePrompt((1, 2, 3, 4, 5), (1, 2, 3, 4, 5), (), (2, 4))
    restored = restore_logprob_rows(
        json.loads(json.dumps([{str(t): {"logprob": -0.25}} for t in prompt.expected_ids])))
    output = SimpleNamespace(prompt_token_ids=list(prompt.expected_ids), prompt_logprobs=restored)
    output.num_cached_tokens = 0
    assert caption_nll(output, prompt) == [0.25, 0.25]
    del output.num_cached_tokens
    assert caption_nll(output, prompt) is None
    output.num_cached_tokens = None
    assert caption_nll(output, prompt) is None


def test_optional_score_range_is_not_sent_to_legacy_plugins() -> None:
    """Default sampling remains compatible with extra=forbid old servers."""
    params = backends.vllm_http.SamplingParams(prompt_logprobs=0)
    assert "prompt_logprobs_start" not in backends.vllm_http.sampling_to_dict(
        params
    )
    params.prompt_logprobs_start = 3
    params.prompt_logprobs_end = 5
    payload = backends.vllm_http.sampling_to_dict(params)
    assert payload["prompt_logprobs_start"] == 3
    assert payload["prompt_logprobs_end"] == 5


def test_dead_port_connect_is_a_connection_error_with_serve_hint():
    with pytest.raises(ConnectionError, match="qwen3vl_vllm_service.sh serve"):
        VLLMHttpClient("http://127.0.0.1:1", timeout=0.2).connect()


class _InfoHandler(BaseHTTPRequestHandler):
    info = None

    def log_message(self, *_args):
        return

    def do_GET(self):
        payload = {"status": "ok"} if self.path == "/health" else (
            self.info if self.path == "/v1/livestar/info" else {"error": self.path})
        code = 200 if self.path in ("/health", "/v1/livestar/info") else 404
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        payload = {
            "schema_version": 1, "success": False,
            "prefix_reset_result": False, "reason": "between",
        } if self.path == "/v1/livestar/cache/clear" else {}
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200 if payload else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _serve(info):
    _InfoHandler.info = info
    server = HTTPServer(("127.0.0.1", 0), _InfoHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.daemon = True
    thread.start()
    return server, "http://127.0.0.1:%d" % server.server_address[1]


def test_missing_plugin_capability_fails_on_connect():
    server, url = _serve({"schema_version": 1, "capabilities": {"generate": True}})
    try:
        with pytest.raises(ValueError, match="capability"):
            VLLMHttpClient(url, timeout=1).connect()
    finally:
        server.shutdown()


def test_cache_clear_refuses_prefix_false():
    server, url = _serve({
        "schema_version": 1,
        "server_instance_id": "inst-a",
        "engine_fingerprint": "fp",
        "capabilities": {"generate": True, "beam_search": True, "cache_clear": True},
        "model": {"max_model_len": 8192, "prefix_cache": True, "served_name": "m"},
    })
    try:
        client = VLLMHttpClient(url, timeout=1)
        client.connect()
        with pytest.raises(RuntimeError, match="refused"):
            EngineCache(client).clear("between")
    finally:
        server.shutdown()


def test_experiment_lock_is_keyed_by_instance_id():
    first, second = ExperimentLock("same-id"), ExperimentLock("same-id")
    assert first.path == second.path
    first.acquire()
    try:
        assert second.try_acquire() is False
    finally:
        first.release()
    assert second.try_acquire() is True
    second.release()


def test_sampling_to_dict_sends_bool_skip_cache():
    from backends.vllm_http import SamplingParams, sampling_to_dict

    params = SamplingParams()
    assert params.skip_reading_prefix_cache is False
    assert sampling_to_dict(params)["skip_reading_prefix_cache"] is False
    assert sampling_to_dict(SamplingParams(skip_reading_prefix_cache=True))["skip_reading_prefix_cache"] is True


def test_sampling_to_dict_sends_logprobs_only_when_asked():
    from backends.vllm_http import SamplingParams, sampling_to_dict

    # Plugins before the field reject unknown sampling keys, so an unset field is not sent.
    assert "logprobs" not in sampling_to_dict(SamplingParams())
    assert sampling_to_dict(SamplingParams(logprobs=0))["logprobs"] == 0


def test_apply_info_accepts_server_eos_subset():
    from backends.qwen3vl_vllm import QwenVLLMEngine

    engine = SimpleNamespace(
        answer_policy=SimpleNamespace(eos_token_ids=(151645, 151643)),
        served_model="livestar-qwen3vl-instruct",
        max_pixels=262144,
        max_model_len=8192,
        prefix_cache=True,
        settings={},
    )
    QwenVLLMEngine._apply_info(engine, {
        "model": {
            "eos_token_ids": [151645],
            "served_name": ["livestar-qwen3vl-instruct"],
            "max_model_len": 8192,
        },
    })
    with pytest.raises(ValueError, match="EOS"):
        QwenVLLMEngine._apply_info(engine, {
            "model": {
                "eos_token_ids": [151645, 99],
                "served_name": ["livestar-qwen3vl-instruct"],
            },
        })


def test_beam_client_concatenates_prompt_and_generated_ids():
    from backends.vllm_http import parse_beam_response
    sequences, prompt_ids = parse_beam_response({
        "prompt_token_ids": [1, 2, 3],
        "outputs": [{"token_ids": [9, 0], "logprobs": [{"9": {"logprob": -0.1}, "0": {"logprob": -0.2}}]}],
    })
    assert prompt_ids == (1, 2, 3)
    assert list(sequences[0].tokens) == [1, 2, 3, 9, 0]
    assert 9 in sequences[0].logprobs[0]


def _mm_engine(uuid_only=True):
    from backends.qwen3vl_vllm import QwenVLLMEngine

    engine = object.__new__(QwenVLLMEngine)
    engine._sent_mm_uuids = set()
    engine.server_info = {"capabilities": {"mm_uuid_only": True}} if uuid_only else {}
    engine.served_model = None
    engine.calls = []
    return engine


def _mm_prompt(*keys):
    from backends.qwen3vl_vllm import EnginePrompt, ImageFrame

    frames = tuple(ImageFrame(object(), key, (2, 2), path="/tmp/frame.jpg") for key in keys)
    return EnginePrompt((1, 2), (1, 2), frames)


def test_payload_omits_bytes_for_known_uuid_when_capability_on():
    engine = _mm_engine()
    first = engine._payload(_mm_prompt("k1", "k1"))
    assert first["images"][0]["path"] == "/tmp/frame.jpg"
    assert "data_url" not in first["images"][0]
    assert "path" not in first["images"][1]
    engine._sent_uuids().add("k1")
    second = engine._payload(_mm_prompt("k1"))
    assert second["images"] == [{"uuid": "k1"}]
    always = _mm_engine(uuid_only=False)
    always._sent_uuids().add("k1")
    body = always._payload(_mm_prompt("k1"))
    assert body["images"][0]["path"] == "/tmp/frame.jpg"


def test_mm_clear_forgets_uuids_prefix_clear_does_not():
    forgotten = []

    class Transport:
        def clear_cache(self, reason, multimodal):
            return {"success": True}

    cache = EngineCache(Transport(), on_mm_clear=lambda: forgotten.append(True))
    cache.clear("prefix", multimodal=False)
    assert forgotten == []
    cache.clear("mm", multimodal=True)
    assert forgotten == [True]
    engine = _mm_engine()
    engine._sent_uuids().add("k1")
    engine._forget_mm()
    body = engine._payload(_mm_prompt("k1"))
    assert body["images"][0]["path"] == "/tmp/frame.jpg"


def test_run_retries_mm_cache_miss_with_bytes():
    from backends.qwen3vl_vllm import QwenVLLMEngine
    from backends.vllm_http import SamplingParams

    engine = _mm_engine()
    engine._sent_uuids().add("k1")
    seen = []

    def generate(body):
        seen.append(body)
        if "path" not in body["images"][0]:
            raise RuntimeError(
                "HTTP 500 /v1/livestar/generate: "
                "Cache miss for image at index 0 but data is not provided."
            )
        return SimpleNamespace(
            prompt_token_ids=[1, 2], num_cached_tokens=0,
            outputs=[SimpleNamespace(token_ids=[9])],
        )

    engine.transport = SimpleNamespace(generate=generate)
    QwenVLLMEngine._run(engine, _mm_prompt("k1"), SamplingParams(max_tokens=1), "score")
    assert len(seen) == 2
    assert "path" not in seen[0]["images"][0]
    assert seen[1]["images"][0]["path"] == "/tmp/frame.jpg"
    assert engine.calls[-1]["mm_cache_fallback"] is True
    assert engine.calls[-1]["images_with_bytes"] == 1
