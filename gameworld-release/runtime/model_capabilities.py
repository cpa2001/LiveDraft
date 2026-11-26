"""Explicit native model semantics shared by configuration and policies."""

import dataclasses
from typing import Literal


@dataclasses.dataclass(frozen=True)
class ModelCapabilities:
    """Native prompt semantics; experiment settings remain separate."""

    model_id: str
    history_layout: Literal["inline_action_history", "chat"]
    wait_output: str
    runtime: Literal["livedraft"]
    legacy_history_update: Literal["completed_decisions", "submitted"]


_VL_MODELS = frozenset(
    {
        "qwen3-vl-8b-instruct",
        "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-32b-instruct-fp8",
    }
)
_QWEN35_MODELS = frozenset({"qwen3.5-9b", "qwen3.5-35b-a3b"})
SUPPORTED_MODELS = _VL_MODELS | _QWEN35_MODELS
VL_WAIT_OUTPUT = '<tool_call>\n{"name": "wait", "arguments": {}}\n</tool_call>'
QWEN35_WAIT_OUTPUT = "<tool_call>\n<function=wait>\n</function>\n</tool_call>"


def get_model(model_id: str) -> ModelCapabilities:
    """Returns native capabilities, rejecting unregistered model identities."""
    if model_id in _VL_MODELS:
        return ModelCapabilities(
            model_id,
            "inline_action_history",
            VL_WAIT_OUTPUT,
            "livedraft",
            "completed_decisions",
        )
    if model_id in _QWEN35_MODELS:
        return ModelCapabilities(
            model_id, "chat", QWEN35_WAIT_OUTPUT, "livedraft", "submitted"
        )
    raise ValueError(f"Unsupported native General model: {model_id}")
