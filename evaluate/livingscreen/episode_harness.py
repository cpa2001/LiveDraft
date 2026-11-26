"""Task-owned capture with one initialization and gate-only later decisions."""

from __future__ import annotations

import base64
import collections
import copy
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable

import requests

from evaluate.livingscreen import native_harness
from evaluate.livingscreen import native_model
from evaluate.livingscreen import sampling
from evaluate.livingscreen import streaming_actor
from evaluate.livingscreen import visual_memory
import streaming_config
import streaming_gate

STREAM_INSTRUCTION = (
    "\nContinuous observation mode is active: the system continuously supplies "
    "timestamped recent screen frames and invokes you when a new decision is "
    "needed. Calling watch or wait continues observation and returns "
    "immediately; their seconds/fps arguments do not start a separate "
    "recording window, pause capture, or guarantee a wake-up after that "
    "duration. Call action tools based on the observed evidence, and call "
    "finish when the task is complete."
)


class EpisodeCapture:
    """Independent sampler with a bounded recent-frame window and disk trace.

    Browser commands remain atomic in the official environment. Sampling gaps
    are measured rather than filled with duplicate or future frames. A single
    image larger than the budget is retained so observations never become empty.
    """

    def __init__(
        self,
        env: Any,
        directory: Path,
        fps: float,
        deadline: float,
        l_max: int,
        image_tokens: Callable[[str], int],
    ) -> None:
        self.env = env
        self.directory = directory
        self.period = 1.0 / fps
        self.deadline = deadline
        self.l_max = l_max
        self.image_tokens = image_tokens
        self.frames: collections.deque[dict[str, Any]] = collections.deque()
        self.metadata: list[dict[str, Any]] = []
        self.tokens = 0
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.done = False
        self.error: Exception | None = None
        self.thread = threading.Thread(
            target=self._capture, name="livingscreen-episode-capture"
        )

    def start(self) -> None:
        self.directory.mkdir(parents=True)
        self.thread.start()

    def close(self) -> None:
        self.stopped.set()
        self.thread.join()

    def _capture(self) -> None:
        scheduled: float = time.monotonic()
        try:
            with (self.directory / "frames.jsonl").open("w") as manifest:
                while not self.stopped.is_set():
                    now: float = time.monotonic()
                    if now >= self.deadline:
                        break
                    if self.stopped.wait(max(0.0, scheduled - now)):
                        break
                    if time.monotonic() >= self.deadline:
                        break
                    started: float = time.monotonic()
                    started_unix: float = time.time()
                    encoded: str = self.env.get_screenshot()
                    captured: float = time.monotonic()
                    captured_unix: float = time.time()
                    raw: bytes = base64.b64decode(encoded, validate=True)
                    index: int = len(self.metadata)
                    path: Path = self.directory / f"{index:05d}.png"
                    path.write_bytes(raw)
                    cost: int = self.image_tokens(
                        "data:image/png;base64," + encoded
                    )
                    skipped: int = max(
                        0, int((captured - scheduled) / self.period)
                    )
                    row: dict[str, Any] = dict(
                        index=index,
                        path=str(path),
                        captured_unix=captured_unix,
                        capture_started_unix=started_unix,
                        capture_started_monotonic=started,
                        capture_seconds=captured - started,
                        schedule_lag_seconds=started - scheduled,
                        missed_ticks=skipped,
                        visual_tokens=cost,
                        sha256=hashlib.sha256(raw).hexdigest(),
                    )
                    with self.condition:
                        self.frames.append(dict(row, encoded=encoded))
                        self.tokens += cost
                        while len(self.frames) > 1 and self.tokens > self.l_max:
                            self.tokens -= self.frames.popleft()[
                                "visual_tokens"
                            ]
                        row["retained_indices"] = [
                            f["index"] for f in self.frames
                        ]
                        row["retained_visual_tokens"] = self.tokens
                        self.metadata.append(row)
                        manifest.write(json.dumps(row) + "\n")
                        manifest.flush()
                        self.condition.notify_all()
                    scheduled += (skipped + 1) * self.period
        except Exception as error:  # Propagate producer failures to the owner.
            self.error = error
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def next_window(
        self, after: int, committed_at: float
    ) -> list[dict[str, Any]]:
        """Wait for a new frame whose acquisition began after the last commit."""
        with self.condition:
            while time.monotonic() < self.deadline:
                if self.error is not None:
                    raise self.error
                if (
                    self.frames
                    and self.frames[-1]["index"] > after
                    and self.frames[-1]["capture_started_monotonic"]
                    >= committed_at
                ):
                    return list(self.frames)
                if self.done:
                    break
                self.condition.wait(max(0.0, self.deadline - time.monotonic()))
        return []


class EpisodeHarness(native_harness.LiveStarHarness):
    """Single controller for inference and commits; capture spans all tools."""

    def __init__(
        self,
        backend: Any,
        context: Any,
        system_prompt: str,
        tools: list[dict[str, Any]],
        validator: Callable[..., Any],
        theta: float = 2.0,
        stream_fps: float = 1.0,
        task_timeout_seconds: float = 120.0,
        l_max: int = visual_memory.DEFAULT_L_MAX,
        image_tokens: Callable[[str], int] | None = None,
    ) -> None:
        if (
            not math.isfinite(stream_fps)
            or stream_fps <= 0
            or not math.isfinite(task_timeout_seconds)
            or task_timeout_seconds <= 0
            or l_max < 1
        ):
            raise ValueError("positive cadence, deadline and budget required")
        tools = copy.deepcopy(tools)
        for tool in tools:
            if tool["function"]["name"] in ("watch", "wait"):
                tool["function"]["description"] = (
                    "Continue observing the continuously captured screen; "
                    "returns immediately. seconds/fps are compatibility "
                    "arguments that do not change capture cadence or "
                    "guarantee a timed decision."
                )
        super().__init__(
            backend,
            context,
            system_prompt + STREAM_INSTRUCTION,
            tools,
            validator,
            theta=theta,
            history_policy="native",
        )
        self.stream_fps = stream_fps
        self.task_timeout_seconds = task_timeout_seconds
        self.l_max = l_max
        self.image_tokens = image_tokens or visual_memory.Qwen3ImageTokens()
        self.deadline = 0.0
        self.events: list[dict[str, Any]] = []

    def _base_messages(self) -> list[dict[str, Any]]:
        """Keep committed text; task memory is the sole source of image inputs."""
        messages: list[dict[str, Any]] = sampling.nonthinking_messages(
            self.history
        )
        for message in messages:
            if isinstance(message.get("content"), list):
                message["content"] = [
                    (
                        dict(
                            type="text",
                            text="[Historical frames replaced by the current continuous observation window]",
                        )
                        if part["type"] in ("image_url", "video_url")
                        else part
                    )
                    for part in message["content"]
                ]
        return messages

    @staticmethod
    def _messages(
        base: list[dict[str, Any]], frames: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [
            dict(
                type="text",
                text="Recent screen frames from continuous observation in chronological order:",
            )
        ]
        for frame in frames:
            parts.extend(
                [
                    dict(
                        type="text",
                        text=(
                            f"Frame {frame['index']}, captured at "
                            f"{frame['captured_unix']:.3f} UTC Unix s"
                        ),
                    ),
                    dict(
                        type="image_url",
                        image_url={
                            "url": "data:image/png;base64," + frame["encoded"]
                        },
                    ),
                ]
            )
        return [*base, dict(role="user", content=parts)]

    def _request(
        self,
        kind: str,
        messages: list[dict[str, Any]],
        frames: list[dict[str, Any]],
        candidate: dict | None = None,
        trigger: str | None = None,
    ) -> tuple[Any, Path, dict]:
        directory, job = self.new_job("episode_" + kind)
        job.update(
            frame_index=frames[-1]["index"],
            observed_indices=[f["index"] for f in frames],
            history_epoch=self.decision_index,
            trigger=trigger,
        )
        response: Any = None
        try:
            backend: Any = (
                self.backend.inner
                if isinstance(self.backend, native_harness.TaskDraftBackend)
                else self.backend
            )
            backend.timeout = max(
                0.001, min(backend.timeout, self.deadline - time.monotonic())
            )
            response = self.backend.request(
                messages,
                self.tools,
                directory,
                kind,
                frame_index=frames[-1]["index"],
                candidate=candidate,
            )
            return response, directory, job
        except Exception as error:
            job["error"] = str(error)
            raise
        finally:
            self.finish_job(
                directory, job, response if kind == "generate" else None
            )

    def _commit(
        self,
        response: dict,
        directory: Path,
        job: dict,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if job["history_epoch"] != self.decision_index:
            raise RuntimeError(
                "generation crossed a committed history boundary"
            )
        calls: list[dict[str, Any]] = self.dialogue.append_response(response)
        job.update(
            committed=True,
            committed_unix=time.time(),
            chat_index=self.decision_index,
            committed_tool_calls=calls,
        )
        native_model.write_json(directory / "job.json", job)
        native_model.write_json(
            self.task_dir / "requests" / f"{self.decision_index:03d}.json",
            dict(
                job,
                index=self.decision_index,
                request_started_unix=job["started_unix"],
                request_seconds=job["internal_request_seconds"],
                request=dict(
                    messages=native_model.archive_media(
                        messages, self.task_dir
                    ),
                    tools=self.tools,
                    **sampling.greedy_sampling(),
                    max_tokens=self.backend.max_tokens,
                ),
            ),
        )
        self.decision_index += 1
        return calls

    def _execute(
        self,
        env: Any,
        calls: list[dict[str, Any]],
        progress_callback: Callable[..., Any] | None,
    ) -> bool:
        results: list[tuple[Any, str]] = []
        finished: bool = False
        for index, call in enumerate(calls):
            name: str = call["function"]["name"]
            args: dict[str, Any] = json.loads(call["function"]["arguments"])
            if finished or time.monotonic() >= self.deadline:
                results.append(("Task already finished; call not executed.", "text"))
                continue
            if progress_callback:
                progress_callback(step=self.decision_index, func_name=name)
            execution: dict[str, Any] = dict(
                step=self.decision_index - 1,
                call_index=index,
                tool_call_id=call["id"],
                function=name,
                arguments=args,
                started_unix=time.time(),
            )
            self.executions.append(execution)
            native_model.write_json(
                self.task_dir / "executions.json", self.executions
            )
            kind: str = "image"
            if name == "click":
                result = env.click_at(
                    args["x"] / 1000 * env.width, args["y"] / 1000 * env.height
                )
            elif name == "swipe":
                result = env.swipe(
                    args["x1"] / 1000 * env.width,
                    args["y1"] / 1000 * env.height,
                    args["x2"] / 1000 * env.width,
                    args["y2"] / 1000 * env.height,
                )
            elif name == "mark_point":
                result = env.mark_point(
                    args["x"] / 1000 * env.width, args["y"] / 1000 * env.height
                )
            elif name == "type":
                result = env.type_text(args["text"])
            elif name in ("watch", "wait"):
                result, kind = (
                    "Continuing observation; subsequent decisions are triggered by the gate on new frames.",
                    "text",
                )
            else:
                result, kind = None, "text"
                finished = name == "finish"
            execution["ended_unix"] = time.time()
            results.append((result, kind))
        self.dialogue.add_results(calls, results)
        native_model.write_json(
            self.task_dir / "executions.json", self.executions
        )
        return finished

    def run(
        self,
        env: Any,
        max_steps: int = 30,
        progress_callback: Callable[..., Any] | None = None,
    ) -> tuple[list, list]:
        """Generate initially, then only after a scored frame fires the gate."""
        if not self.history or self.decision_index:
            raise RuntimeError("reset_goal is required before a new task loop")
        self.events = []
        started: float = time.monotonic()
        self.deadline = started + self.task_timeout_seconds
        capture: EpisodeCapture = EpisodeCapture(
            env,
            self.task_dir / "stream",
            self.stream_fps,
            self.deadline,
            self.l_max,
            self.image_tokens,
        )
        gate: streaming_gate.StreamingGate = streaming_gate.StreamingGate(
            streaming_config.GateConfig(
                alpha=1.03,
                k=1,
                theta=self.theta,
                exclude_special=False,
                num_runs=1,
                recall_in_context=False,
            )
        )
        backend: Any = (
            self.backend.inner
            if isinstance(self.backend, native_harness.TaskDraftBackend)
            else self.backend
        )
        original_timeout: float = backend.timeout
        reason: str = "deadline"
        committed_at: float = started
        candidate: dict | None = None
        reference_base: list[dict[str, Any]] = []
        after: int = -1
        capture.start()
        try:
            while self.decision_index < max_steps:
                frames: list[dict[str, Any]] = capture.next_window(
                    after, committed_at
                )
                if not frames or time.monotonic() >= self.deadline:
                    break
                after = frames[-1]["index"]
                backend.timeout = max(
                    0.001,
                    min(original_timeout, self.deadline - time.monotonic()),
                )
                trigger: str = "initial"
                if candidate is not None:
                    score, _, _ = self._request(
                        "gate",
                        self._messages(reference_base, frames),
                        frames,
                        candidate=candidate,
                    )
                    if score.token_ids != gate.reference.token_ids:
                        raise ValueError("action token identity changed")
                    decision = gate.decide(score)
                    self.events.append(
                        dict(
                            kind="gate",
                            frame_index=after,
                            unix=time.time(),
                            history_epoch=self.decision_index,
                            fired=decision.fired,
                            statistic=decision.statistic,
                        )
                    )
                    if not decision.fired:
                        continue
                    trigger = "gate"
                if time.monotonic() >= self.deadline:
                    break
                reference_base = self._base_messages()
                messages: list[dict[str, Any]] = self._messages(
                    reference_base, frames
                )
                response, directory, job = self._request(
                    "generate", messages, frames, trigger=trigger
                )
                if time.monotonic() >= self.deadline:
                    job["invalidated"] = "deadline"
                    native_model.write_json(directory / "job.json", job)
                    break
                valid, error = streaming_actor.validate_candidate(
                    response, self.validator
                )
                if not valid:
                    reason = "invalid_generation"
                    job["validation_error"] = error
                    native_model.write_json(directory / "job.json", job)
                    break
                calls: list[dict[str, Any]] = self._commit(
                    response, directory, job, messages
                )
                self.events.append(
                    dict(
                        kind="commit",
                        trigger=trigger,
                        frame_index=after,
                        unix=time.time(),
                        history_epoch=self.decision_index,
                    )
                )
                if self._execute(env, calls, progress_callback):
                    reason = "finish"
                    break
                committed_at = time.monotonic()
                if self.decision_index >= max_steps:
                    reason = "decision_limit"
                    break
                if not calls:
                    reason = "unscorable_generation"
                    break
                if time.monotonic() >= self.deadline:
                    break
                candidate = response
                score, _, _ = self._request(
                    "rearm", messages, frames, candidate=candidate
                )
                gate.arm(after, score)
        except requests.exceptions.Timeout:
            if time.monotonic() < self.deadline:
                reason = "error"
                raise
        except Exception:
            reason = "error"
            raise
        finally:
            capture.close()
            backend.timeout = original_timeout
            rows: list[dict[str, Any]] = capture.metadata
            gaps: list[float] = [
                b["captured_unix"] - a["captured_unix"]
                for a, b in zip(rows, rows[1:])
            ]
            native_model.write_json(
                self.task_dir / "stream.json",
                dict(
                    mode="episode",
                    termination=reason,
                    fps=self.stream_fps,
                    task_timeout_seconds=self.task_timeout_seconds,
                    elapsed_seconds=time.monotonic() - started,
                    captured_frames=len(rows),
                    missed_ticks=sum(r["missed_ticks"] for r in rows),
                    max_capture_gap_seconds=max(gaps, default=0),
                    mean_capture_gap_seconds=(
                        sum(gaps) / len(gaps) if gaps else 0
                    ),
                    max_retained_visual_tokens=max(
                        (r["retained_visual_tokens"] for r in rows), default=0
                    ),
                    events=self.events,
                ),
            )
            native_model.write_json(
                self.task_dir / "history.json",
                native_model.archive_media(self.history, self.task_dir),
            )
        return [], self._base_messages()
