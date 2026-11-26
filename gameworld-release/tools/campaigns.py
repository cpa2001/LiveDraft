"""Shared task allocation and leases for externally owned services."""

import contextlib
import dataclasses
import json
import os
import pathlib
import queue
from collections.abc import Iterator, Sequence
from typing import Any

from runtime import experiment_config


@dataclasses.dataclass(frozen=True, order=True)
class TaskKey:
    """Stable identity used by dispatch and result pairing."""

    game: str
    task: str
    seed: int


class TaskPool:
    """Thread-safe FIFO that never dispatches a retained completed task."""

    def __init__(
        self,
        tasks: Sequence[TaskKey],
        completed: Sequence[TaskKey] = (),
    ) -> None:
        if len(set(tasks)) != len(tasks) or len(set(completed)) != len(
            completed
        ):
            raise ValueError("Duplicate task keys")
        if not set(completed).issubset(tasks):
            raise ValueError("Retained task is outside this suite")
        self._pending: queue.Queue[TaskKey] = queue.Queue()
        for task in tasks:
            if task not in completed:
                self._pending.put(task)

    def claim(self) -> TaskKey | None:
        """Returns one task, or None once no undispatched tasks remain."""
        try:
            return self._pending.get_nowait()
        except queue.Empty:
            return None

    def cancel_pending(self) -> None:
        """Stops dispatch after failure while preserving running jobs."""
        while self.claim() is not None:
            pass


@contextlib.contextmanager
def client_lease(path: pathlib.Path, owner: str) -> Iterator[None]:
    """Owns only a client lease; never kills a service or deletes a claim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    identity = os.fstat(descriptor)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump({"owner": owner, "pid": os.getpid()}, stream)
    try:
        yield
    finally:
        # Never remove a replacement lease owned by a different client.
        try:
            current = path.stat()
            if (current.st_dev, current.st_ino) == (
                identity.st_dev,
                identity.st_ino,
            ):
                path.unlink()
        except FileNotFoundError:
            pass


def validate_registry(
    registry: dict[str, Any],
    profile: experiment_config.ExperimentConfig,
) -> None:
    """Rejects wrong identities before attaching; performs no HTTP requests."""
    profile.validate()
    if registry.get("state") != "ready":
        raise ValueError("Service registry is not ready")
    if (
        registry.get("model_id") != profile.model_id
        or registry.get("runtime") != profile.runtime
    ):
        raise ValueError("Service model/runtime does not match the profile")
    if not registry.get("engine_fingerprint"):
        raise ValueError("Missing recorded engine identity")
    services = registry.get("services", [])
    if not services or len({item["port"] for item in services}) != len(
        services
    ):
        raise ValueError("Missing or duplicate service endpoints")
    for service in services:
        process = pathlib.Path("/proc") / str(int(service["pid"]))
        # Linux stat comm may contain spaces or parentheses.
        stat = (process / "stat").read_text(encoding="utf-8")
        start_ticks = stat[stat.rfind(")") + 2 :].split()[19]
        if start_ticks != str(service["start_ticks"]):
            raise ValueError("Service process identity changed")


@dataclasses.dataclass(frozen=True)
class WorkerEndpoint:
    """Explicit service name and the worker's independent browser port."""

    url: str
    served_model: str
    browser_port: int


def ours_arguments(
    profile: experiment_config.ExperimentConfig,
    task: TaskKey,
    paths: experiment_config.ResourcePaths,
    endpoint: WorkerEndpoint,
) -> list[str]:
    """Compiles a complete Ours worker command without launching it."""
    profile.validate()
    if profile.method != "ours" or task.seed != profile.seed:
        raise ValueError("Ours command requires the matching method and seed")
    return [
        "--config",
        f"{task.game}+{task.task}+{profile.model_id}",
        "--harness",
        "livestar-wait-gate",
        "--seed",
        str(task.seed),
        "--ours-memory-mode",
        profile.memory,
        "--native-history-update",
        profile.history_update,
        "--wait-reference-mode",
        "full_wait_self_check",
        "--wait-observation-mode",
        "action_complete",
        "--gate-theta",
        str(profile.theta),
        "--wall-budget-sec",
        "0",
        "--max-evidence-age-sec",
        "0",
        "--gate-stall-timeout-sec",
        str(profile.gate_stall_seconds),
        "--action-budget",
        str(profile.action_budget),
        "--actor-max-tokens",
        str(profile.output_tokens),
        "--request-timeout-sec",
        str(profile.http_timeout_seconds),
        "--model-path",
        str(paths.model),
        "--games-root",
        str(paths.games),
        "--min-pixels",
        str(profile.min_pixels),
        "--max-pixels",
        str(profile.max_pixels),
        "--model-endpoint",
        endpoint.url,
        "--served-model",
        endpoint.served_model,
        "--port",
        str(endpoint.browser_port),
        "--out-dir",
        str(paths.output),
        "--allow-speculative-runtime",
    ]
