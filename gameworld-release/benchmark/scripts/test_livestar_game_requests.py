"""Real local tokenizer rendering and end-to-end HTTP-client transaction contracts."""
import asyncio
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
LS = ROOT.parent
sys.path[:0] = [str(ROOT), str(LS), str(LS/'inference'), str(LS/'integrations/vllm_livestar')]
from backends.qwen3vl_vllm import EnginePrompt, QwenVLLMEngine
from backends.vllm_http import SamplingParams
from runtime.livestar_game_context import GameSTM
from runtime.livestar_game_requests import gated_action
from runtime.native_decoding import prepare_request
from runtime.native_frame_cache import append_native_labels
from livestar_vllm_service.gated_generation import gated_generate
from livestar_vllm_service.protocol import GatedGenerateRequest


@pytest.mark.parametrize('reference_nll', [(1, .5), (-1e6, -1e6)])
def test_client_and_service_share_prompt_but_never_old_output_generation_suffix(reference_nll):
    records = []
    class Service:
        identity = dict(server_instance_id='test')
        async def _generate(self, req, raw=None):
            records.append(req)
            score = req.sampling.prompt_logprobs is not None
            rows = [None, None, {'7': {'logprob': -3}}, {'8': {'logprob': -.5}}] if score else None
            return dict(request_id=req.request_id, prompt_token_ids=req.token_ids, num_cached_tokens=0,
                prompt_logprobs=rows, outputs=[dict(token_ids=[9, 99], finish_reason='stop')])
    engine = QwenVLLMEngine.__new__(QwenVLLMEngine)
    engine.server_info = dict(server_instance_id='test', capabilities={})
    engine.max_model_len, engine.prefix_cache, engine.served_model = 100, True, 'test'
    engine.answer_policy, engine.calls = NS(eos_token_ids=[99]), []
    engine.SamplingParams = SamplingParams
    engine.transport = NS(gated_generate=lambda payload: asyncio.run(
        gated_generate(Service(), GatedGenerateRequest(**payload))))
    prompt = EnginePrompt((1, 2), (1, 2), ())
    result = gated_action(engine, prompt, dict(ids=(7, 8), nll=reference_nll, indices=[0, 1]), 1, 10)
    assert [r.token_ids for r in records] == [[1, 2, 7, 8], [1, 2]]
    assert result['action_result']['token_ids'] == [9, 99]
    assert engine.calls[0]['score_requests'] == engine.calls[0]['generation_requests'] == 1
    assert engine.calls[0]['output_tokens'] == 4
    assert engine.calls[0]['score_attempts'] == result['score_attempts']
    assert engine.calls[0]['score_attempts'][0]['score_mode'] == 'full_prompt'
    assert engine.calls[0]['generation_prompt_tokens'] == 2
    assert engine.calls[0]['generation_cached_tokens'] == 0
    assert result['gate']['fired'] is True
    assert result['gate']['statistic'] == max(3-reference_nll[0], .5-reference_nll[1])


def test_real_qwen35_template_preserves_selfcheck_frames_and_raw_label_tokens(tmp_path):
    from transformers import AutoProcessor
    checkpoint: Path = Path(os.environ.get(
        'LIVEDRAFT_TEST_QWEN35_MODEL', '/nonexistent-livedraft-model'))
    if not (checkpoint/'config.json').is_file():
        pytest.skip('local Qwen3.5 checkpoint unavailable')
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    image = NS(grid=(16, 16))
    engine = NS(processor=processor, tokenizer=processor.tokenizer, max_model_len=16384,
        load_frame=lambda path: image)
    frame = dict(frame_index=1, path=str(tmp_path/'birth.png'), capture_end_mono=.1)
    text = 'Action: wait.\n<tool_call>\n<function=wait>\n</function>\n</tool_call>'
    ids = tuple(processor.tokenizer(text, add_special_tokens=False).input_ids)
    stm = GameSTM('Native game rules and controls.', 4096).stage(frame, text, ids, engine)
    payload, paths = stm.payload(frame)
    before = copy.deepcopy(payload)
    base = prepare_request(engine, copy.deepcopy(payload), paths)
    labelled = append_native_labels(base, ids)
    assert payload == before
    assert len(base.frames) == 2 and paths[0] == paths[1]
    image_id = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    assert base.expected_ids.count(image_id) == 2 * (16*16//4)
    assert labelled.expected_ids[labelled.answer_span[0]:labelled.answer_span[1]] == ids
    assert labelled.expected_ids[:labelled.answer_span[0]] == base.expected_ids
    assert payload['chat_template_kwargs'] == dict(enable_thinking=False)
