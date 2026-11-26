"""One-shot observer context on top of the official Qwen actor."""

from collections.abc import Callable
from typing import Any

from agents.harness.memory import MemoryEntry
from agents.mm_agents.qwen_common.local import QwenLocalAgent
from agents.mm_agents.qwen_common.chat import QwenFunctionChatAgent

ACTION_OUTPUT_CONTRACT = "gameworld_qwen3vl_native_v1"
ACTION_MESSAGE_CONTRACT = "gameworld_qwen3vl_native_system_v1"


def prepare_native_action(engine, system_prompt, history, question, frames):
    """Render the native system turn with the checkpoint's own chat template.

    LiveStar's caption prepare() hardcodes a generic system message. Keep its
    image expansion and transport protocol, but supply the game's exact native
    system prompt per request without mutating the shared engine or snapshot.
    """
    from backends.qwen3vl_frames import MERGE_SIZE
    from backends.qwen3vl_prompt import _content_items, expand_image_pads
    from backends.qwen3vl_vllm import EnginePrompt

    if engine.answer_policy.mode != "instruct":
        raise ValueError(
            "Native action requests require the Qwen3-VL Instruct template"
        )
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError(
            "Native action requests require the game's system prompt"
        )
    messages = [{"role": "system", "content": system_prompt}]
    for old_question, old_answer in history:
        messages.append(
            {"role": "user", "content": _content_items(old_question)}
        )
        messages.append({"role": "assistant", "content": old_answer})
    messages.append({"role": "user", "content": _content_items(question)})
    text = engine.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    frames = tuple(frames)
    expanded = expand_image_pads(
        text, [frame.grid for frame in frames], MERGE_SIZE
    )
    token_ids = tuple(engine.tokenizer(text).input_ids)
    expected_ids = tuple(engine.tokenizer(expanded).input_ids)
    if len(expected_ids) >= engine.max_model_len:
        raise ValueError("prepared prompt exceeds the engine context limit")
    return EnginePrompt(token_ids, expected_ids, frames)


def native_action_sampling(engine, max_tokens, logprobs=None):
    return engine.SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        seed=0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        stop_token_ids=list(engine.answer_policy.eos_token_ids),
        skip_reading_prefix_cache=not engine.prefix_cache,
        skip_special_tokens=True,
        logprobs=logprobs,
    )


def generate_native_action(
    engine, prompt, max_tokens, *, temporal_draft_ids=None, logprobs=None
):
    """Use native greedy action decoding, without caption-only token bans.

    The prepared multimodal context remains owned by the streaming harness.
    Both the short think sentence and tool call consume the same output budget
    as the native actor. Do not mutate the shared engine's caption policy.
    """
    if (
        max_tokens < 1
        or len(prompt.expected_ids) + max_tokens > engine.max_model_len
    ):
        raise ValueError("generation budget exceeds the engine context limit")
    params = native_action_sampling(engine, max_tokens, logprobs)
    if temporal_draft_ids:
        if not engine.server_info.get("capabilities", {}).get(
            "temporal_spec_v1"
        ):
            raise ValueError("Native temporal draft requires temporal_spec_v1")
        params.temporal_draft_ids = list(temporal_draft_ids)
    output = engine._run(prompt, params, "answer")
    result = output.outputs[0]
    ids = list(result.token_ids)
    eos = set(engine.answer_policy.eos_token_ids)
    body = ids[:-1] if ids and ids[-1] in eos else ids
    text = engine.tokenizer.decode(
        body, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return dict(
        text=text,
        token_ids=ids,
        finish_reason=result.finish_reason,
        token_nll=(
            [
                -float(row[token].logprob)
                for token, row in zip(ids, result.logprobs)
            ]
            if getattr(result, "logprobs", None) is not None
            else None
        ),
        speculative_decoding=getattr(output, "speculative_decoding", None),
    )


class RealtimeObservationMixin:
    def __init__(
        self,
        config: Any,
        *,
        request_transport: Callable[[dict[str, Any]], Any] | None = None,
        **shared_tools: Any,
    ) -> None:
        super().__init__(config, **shared_tools)
        self._request_transport = request_transport
        self._observations = []

    def send_request(self, request_payload: dict[str, Any]) -> Any:
        """Uses an explicit transport while retaining the native default."""
        if self._request_transport is not None:
            return self._request_transport(request_payload)
        return super().send_request(request_payload)

    def queue_control_signal(self, text):
        if text.strip():
            self._observations.append(
                MemoryEntry(
                    type="text", role="user", text=text, field="control_signal"
                )
            )

    def _collect_memory_context(self):
        entries = super()._collect_memory_context()
        entries.extend(self._observations)
        self._observations.clear()
        return entries


class RealtimeQwenAgent(RealtimeObservationMixin, QwenLocalAgent):
    pass


class RealtimeQwen35Agent(RealtimeObservationMixin, QwenFunctionChatAgent):
    """Keep the registered Qwen3.5 General message builder and XML parser."""
