"""Validated experiment settings without external side effects."""

import dataclasses
import json
import math
import pathlib
from typing import Literal

from runtime import model_capabilities


@dataclasses.dataclass(frozen=True)
class ResourcePaths:
    """External assets stay outside the installable source package."""

    model: pathlib.Path
    games: pathlib.Path
    output: pathlib.Path
    runtime: pathlib.Path
    source_index: pathlib.Path | None = None


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """One runnable configuration, separate from historical aggregates."""

    model_id: str
    method: Literal["native", "ours"]
    runtime: Literal["upstream", "livedraft"]
    memory: Literal["native_recent", "native_recent_stm1"]
    history_update: Literal["legacy", "submitted", "completed_decisions"]
    theta: float | None
    min_pixels: int
    max_pixels: int
    http_timeout_seconds: float
    context_tokens: int
    gpu_memory_utilization: float
    action_budget: int = 400
    output_tokens: int = 2048
    gate_stall_seconds: float = 180
    progress_stall_seconds: float = 180
    seed: int = 7
    thinking: bool = False

    def validate(self) -> None:
        """Rejects unsupported combinations before using resources."""
        model = model_capabilities.get_model(self.model_id)
        if self.method not in {"native", "ours"}:
            raise ValueError("Unknown method")
        if self.history_update not in {
            "legacy",
            "submitted",
            "completed_decisions",
        }:
            raise ValueError("Unknown history update mode")
        if self.memory not in {"native_recent", "native_recent_stm1"}:
            raise ValueError("Unknown memory policy")
        if self.method == "native":
            if (
                self.runtime != "upstream"
                or self.theta is not None
                or self.memory != "native_recent"
            ):
                raise ValueError("Native requires upstream and original memory")
        elif (
            self.runtime != model.runtime
            or self.theta is None
            or not math.isfinite(self.theta)
            or self.theta < 0
        ):
            raise ValueError("Ours runtime or threshold does not match model")
        if self.memory == "native_recent_stm1" and (
            self.history_update != "completed_decisions"
        ):
            raise ValueError("STM1 requires completed decision acceptance")
        for value in (
            self.http_timeout_seconds,
            self.context_tokens,
            self.action_budget,
            self.output_tokens,
            self.min_pixels,
            self.max_pixels,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Budgets must be finite and positive")
        if not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("GPU memory utilization must lie between 0 and 1")
        if self.min_pixels > self.max_pixels:
            raise ValueError("Image budget is reversed")


def read_config(path: pathlib.Path) -> ExperimentConfig:
    """Reads a runnable profile and rejects mixed historical settings."""
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if (
        payload.get("kind") != "experiment"
        or payload.get("schema_version") != 1
    ):
        raise ValueError("Expected a version 1 runnable experiment profile")
    config = ExperimentConfig(**payload["parameters"])
    config.validate()
    return config
