"""The LiveStar vLLM plugin admits requests together; a cache clear still runs alone.

vLLM resets the prefix cache only when no block is in use (``BlockPool.reset_prefix_cache``), so a
clear must wait for the requests in flight and hold back the ones that arrive meanwhile. The
engine client here is a stand-in with the same contract; no model is loaded.
"""
import asyncio
from types import SimpleNamespace

import pytest

serving = pytest.importorskip("livestar_vllm_service.serving")
from livestar_vllm_service import SCHEMA_VERSION  # noqa: E402
from livestar_vllm_service import protocol
from livestar_vllm_service.protocol import CacheClearRequest, GenerateRequest  # noqa: E402


class _EngineClient:
    """Each request runs until the test releases it; a reset fails while any request is running."""

    def __init__(self, reset_ok=True):
        self.running = 0
        self.started = []
        self.resets = []
        self.reset_ok = reset_ok
        self._release = {}

    def release(self, request_id):
        self._release.setdefault(request_id, asyncio.Event()).set()

    def generate(self, prompt, sampling_params, request_id, **kwargs):
        async def run():
            self.running += 1
            self.started.append(request_id)
            try:
                gate = self._release.setdefault(request_id, asyncio.Event())
                await asyncio.wait_for(gate.wait(), 2.0)
                yield SimpleNamespace(outputs=[], num_cached_tokens=0, prompt_logprobs=None,
                                      prompt_token_ids=list(prompt["prompt_token_ids"]))
            finally:
                self.running -= 1
        return run()

    async def abort(self, request_ids):
        return None

    async def reset_prefix_cache(self):
        self.resets.append(self.running)
        return self.reset_ok and self.running == 0

    async def reset_mm_cache(self):
        return None


def _serving(engine):
    srv = serving.LiveStarServing(engine, renderer=None,
                                  identity={"server_instance_id": "test", "model": {}})

    async def render(token_ids, images):
        return {"type": "token", "prompt_token_ids": list(token_ids)}

    srv._render = render
    return srv


def _request(request_id):
    return GenerateRequest(schema_version=SCHEMA_VERSION, request_id=request_id, token_ids=[1, 2],
                           sampling={"skip_reading_prefix_cache": False})


def _clear():
    return CacheClearRequest(schema_version=SCHEMA_VERSION, request_id="clear", reason="test")


async def _until(predicate, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


def test_generate_requests_run_at_the_same_time():
    async def main():
        engine = _EngineClient()
        srv = _serving(engine)
        tasks = [asyncio.create_task(srv.generate(_request(r))) for r in ("a", "b")]
        await _until(lambda: engine.running == 2)
        engine.release("a")
        engine.release("b")
        results = await asyncio.gather(*tasks)
        assert [r["request_id"] for r in results] == ["a", "b"]

    asyncio.run(main())


def test_a_cache_clear_waits_for_requests_in_flight_and_holds_back_new_ones():
    async def main():
        engine = _EngineClient()
        srv = _serving(engine)
        first = asyncio.create_task(srv.generate(_request("a")))
        await _until(lambda: engine.running == 1)
        clear = asyncio.create_task(srv.clear_cache(_clear()))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(srv.generate(_request("b")))
        await asyncio.sleep(0.05)
        assert engine.resets == [] and engine.started == ["a"]
        engine.release("a")
        result = await clear
        assert result["success"] and engine.resets == [0]
        await _until(lambda: engine.started == ["a", "b"])
        engine.release("b")
        await asyncio.gather(first, second)

    asyncio.run(main())


def test_a_failed_cache_clear_still_refuses_later_requests():
    async def main():
        engine = _EngineClient(reset_ok=False)
        srv = _serving(engine)
        assert (await srv.clear_cache(_clear()))["success"] is False
        with pytest.raises(serving.HTTPException) as err:
            await srv.generate(_request("a"))
        assert err.value.status_code == 409

    asyncio.run(main())


def test_score_requests_skip_detokenization():
    from livestar_vllm_service.protocol import SamplingSpec
    assert serving._sampling_params(SamplingSpec(skip_reading_prefix_cache=False, prompt_logprobs=0)).detokenize is False
    assert serving._sampling_params(SamplingSpec(skip_reading_prefix_cache=False)).detokenize is True


def test_local_score_range_preserves_cache_read_control() -> None:
    """The endpoint must pass target positions and explicit cache policy."""
    spec = protocol.SamplingSpec(
        prompt_logprobs=0,
        prompt_logprobs_start=5,
        prompt_logprobs_end=9,
        skip_reading_prefix_cache=False,
    )
    params = serving._sampling_params(spec)
    assert (params.prompt_logprobs_start, params.prompt_logprobs_end) == (5, 9)
    assert not params.skip_reading_prefix_cache
    assert not params.detokenize


def test_generate_passes_the_number_of_output_logprobs_to_vllm():
    from livestar_vllm_service.protocol import SamplingSpec
    assert serving._sampling_params(SamplingSpec(skip_reading_prefix_cache=False)).logprobs is None
    assert serving._sampling_params(SamplingSpec(skip_reading_prefix_cache=False, logprobs=0)).logprobs == 0


@pytest.mark.parametrize("draft", [[], [True], [1.5], ["1"], [1] * 513])
def test_temporal_protocol_rejects_invalid_drafts(draft):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        GenerateRequest(schema_version=SCHEMA_VERSION, request_id="t", token_ids=[1],
            sampling={"skip_reading_prefix_cache": False}, temporal_draft_ids=draft)


@pytest.mark.parametrize("capable,temperature,logprobs,draft", [
    (False, 0, None, [1]), (True, .7, None, [1]),
    (True, 0, 0, [1]), (True, 0, None, [-1]), (True, 0, None, [100]),
])
def test_temporal_refuses_unsupported_requests_before_engine_submission(
        capable, temperature, logprobs, draft):
    engine = _EngineClient()
    engine.vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 100))
    srv = _serving(engine)
    srv.identity["capabilities"] = {"temporal_spec_v1": capable}
    request = GenerateRequest(schema_version=SCHEMA_VERSION, request_id="t", token_ids=[1],
        sampling={"skip_reading_prefix_cache": False, "temperature": temperature,
                  "prompt_logprobs": logprobs}, temporal_draft_ids=draft)
    with pytest.raises(serving.HTTPException) as exc:
        asyncio.run(srv.generate(request))
    assert exc.value.status_code == 400 and engine.started == []


def test_temporal_native_metadata_and_acceptance_survive_the_endpoint():
    from vllm.v1.metrics.stats import RequestSpecDecodeMetrics
    from backends.vllm_http import parse_generate_response
    metrics = RequestSpecDecodeMetrics.new(4)
    metrics.observe(3, 2, detailed=True)
    seen = []

    async def generate(prompt, params, request_id, **kwargs):
        seen.append((prompt, params))
        yield SimpleNamespace(prompt_token_ids=[1, 2], num_cached_tokens=0,
            prompt_logprobs=None, outputs=[SimpleNamespace(token_ids=[3, 4, 9],
                finish_reason="stop", stop_reason=9, logprobs=None, spec_decode_metrics=metrics)])

    engine = _EngineClient()
    engine.generate = generate
    engine.vllm_config = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: 100))
    srv = _serving(engine)
    srv.identity["capabilities"] = {"temporal_spec_v1": True}
    request = _request("t")
    request.temporal_draft_ids = [3, 4, 5]
    parsed = parse_generate_response(asyncio.run(srv.generate(request)))
    assert seen[0][0]["prompt_token_ids"] == [1, 2]
    assert seen[0][1].extra_args == {"livestar_temporal_draft": [3, 4, 5]}
    assert parsed.outputs[0].token_ids == [3, 4, 9]
    assert parsed.speculative_decoding["num_accepted_draft_tokens"] == 2
    assert parsed.speculative_decoding["num_draft_tokens"] == 3
    assert "target_match_fraction" not in parsed.speculative_decoding


@pytest.mark.parametrize("model_type", [
    "qwen3_vl", "internvl_chat", "qwen3_5", "qwen3_5_text",
    "qwen3_5_moe", "qwen3_5_moe_text",
])
def test_temporal_capability_requires_supported_model_and_native_metrics(
    monkeypatch, model_type
):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(serving, "_template_fingerprint", lambda _: "template")
    monkeypatch.setattr(serving, "_generation_prefix_fingerprint", lambda _: "prefix")
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="local",
            max_model_len=8192,
            hf_config=SimpleNamespace(
                model_type=model_type,
                get_text_config=lambda: SimpleNamespace(model_type="internlm2"),
            ),
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True, kv_sharing_fast_prefill=False
        ),
        use_v2_model_runner=False,
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(async_scheduling=True, max_num_seqs=1),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, data_parallel_size=1
        ),
        compilation_config=SimpleNamespace(cudagraph_mode="FULL_AND_PIECEWISE"),
        observability_config=SimpleNamespace(
            per_request_spec_decode_metrics="detailed"
        ),
        speculative_config=None,
    )
    client, args = SimpleNamespace(vllm_config=config), SimpleNamespace(model="local")
    plain = serving._build_identity(client, None, args)
    assert plain["capabilities"]["temporal_spec_v1"] is False
    config.speculative_config = SimpleNamespace(method="temporal_gpu", num_speculative_tokens=8)
    temporal = serving._build_identity(client, None, args)
    assert temporal["capabilities"]["temporal_spec_v1"] is True
    assert temporal["model"]["speculative_decoding"]["async_scheduling"] is True
    assert plain["engine_fingerprint"] != temporal["engine_fingerprint"]
    assert len(temporal["runtime"]["native_source_sha256"]) == 64
    for unsupported in ("unsupported", "llama", "qwen3_next"):
        config.model_config.hf_config.model_type = unsupported
        with pytest.raises(RuntimeError, match="Qwen3-VL"):
            serving._build_identity(client, None, args)
    config.model_config.hf_config.model_type = model_type
    config.observability_config.per_request_spec_decode_metrics = "none"
    with pytest.raises(RuntimeError, match="per-request"):
        serving._build_identity(client, None, args)
