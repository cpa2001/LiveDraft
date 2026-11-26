"""Runtime API; importing configuration does not load browser dependencies."""

import importlib
from typing import Any

_EXPORTS = {
    "Coordinator": "coordinator",
    "GameEnv": "env",
    "DEFAULT_READY_TIMEOUT_S": "env",
    "Evaluator": "evaluator",
    "BENCHMARK_RELEASE": "runtime_config",
    "RuntimeConfig": "runtime_config",
    "ActionPayload": "game_agent",
    "Agent": "game_agent",
    "AgentType": "game_agent",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Preserves existing public imports without eager browser initialization."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(importlib.import_module(f"runtime.{_EXPORTS[name]}"), name)
