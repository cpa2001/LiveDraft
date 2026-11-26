"""Shared evaluator/reset owner and independent wall-clock deadline."""
from __future__ import annotations

import asyncio
import copy
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import requests

from agents.harness.semantic_controls import inspect_semantic_controls_output, map_semantic_controls_output
from agents.mm_agents.qwen_common.local import QwenLocalConfig
from catalog.tasks import load_task
from .game_agent import Agent
from .evaluator import Evaluator
from .realtime_common import ExpiredEvidence, Journal, ModelQueue, save_json
from .realtime_env import RealtimeEnv
from .realtime_frames import ScreenshotWriter
from .realtime_actor import RealtimeQwenAgent, RealtimeQwen35Agent


class RealtimeSupervisor:
    def __init__(self, config, args, engine=None, observer_args=None, observer_config=None):
        self.config, self.args, self.engine = config, args, engine
        self.task_prompt = load_task(config.game_id, config.task_id).task_prompt
        self.observer_args, self.observer_config = observer_args, observer_config
        self.out = Path(args.out_dir)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.log = Journal(self.out, asynchronous=True)
        self.screenshot_writer = ScreenshotWriter()
        self.env = RealtimeEnv(config, headless=not args.headed, port=args.port,
            png_encoding=getattr(args, "png_encoding", "default"),
            game_base_dir=(args.games_root / "benchmark"
                           if getattr(args, "games_root", None) else None))
        self.evaluator = Evaluator(config)
        self.agent = Agent("agent_0", "general", None, config.role_controls_maps[0],
                           config.semantic_controls_maps[0])
        self.model = ModelQueue(self.log)
        self.stop = asyncio.Event()
        self.episode = 0
        self.resetting = False
        self.action_seq = 0
        self.frame_seq = 0
        self.decisions = 0
        self.last_decision_ready_at = 0.0
        self.executed = 0
        self.invalid = 0
        self.discarded = 0
        self.resets = 0
        self.last_state = None
        self.last_result = None
        self.policy_jobs = []
        self.reason = None
        self.error = None
        self.elapsed = None
        self.captured = 0
        self.dropped = 0
        self.missed = 0
        self.max_backlog = 0
        self.observer_fires = 0
        self.continuations = 0
        self.generated_actions = 0
        self.dropped_actions = 0
        self.frames = asyncio.Queue(maxsize=args.frame_queue_size)

    def valid(self, episode):
        return (not self.stop.is_set() and not self.resetting and episode == self.episode
                and self.log.now() < self.wall_deadline)

    @property
    def wall_deadline(self):
        # Zero means step/task termination only; keep persisted configuration finite.
        return self.args.wall_budget_sec or float('inf')

    def fresh(self, frame):
        limit = self.args.max_evidence_age_sec
        return self.valid(frame["episode_id"]) and (limit == 0 or
            self.log.now() - self.evidence_time(frame) <= limit)

    @staticmethod
    def evidence_time(frame):
        # Pixels were sampled within the browser capture interval, before file I/O.
        # Its start is the conservative age bound; persistence never refreshes it.
        return frame.get('evidence_source_time', frame['capture_end_mono'])

    def finish(self, reason, error=None):
        if not self.stop.is_set():
            self.reason, self.error, self.elapsed = reason, error, self.log.now()
            if reason == 'deadline' and self.elapsed > self.args.wall_budget_sec + .1:
                self.reason = 'infrastructure_error'
                self.error = self.error or f'Deadline dispatch exceeded budget: {self.elapsed:.6f}s'
            try:
                self.log.append("events", event="stop", time=self.elapsed,
                    reason=self.reason, error=self.error, requested_reason=reason)
            except Exception as exc:
                self.reason, self.error = 'infrastructure_error', self.error or repr(exc)
            finally:
                self.stop.set()

    def guard_job(self, coro):
        async def guarded():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                try:
                    self.log.append("errors", time=self.log.now(), traceback=traceback.format_exc())
                finally:
                    self.finish("infrastructure_error", repr(exc))
                raise
        return asyncio.create_task(guarded())

    def make_client(self, episode):
        qwen35 = self.args.config.split('+')[-1] in {'qwen3.5-9b', 'qwen3.5-35b-a3b'}
        cfg = QwenLocalConfig(model=self.args.served_model,
            endpoint=self.args.model_endpoint.rstrip("/") + "/v1/chat/completions",
            system_prompt=self.config.system_prompts[0], temperature=0.0,
            max_tokens=self.args.actor_max_tokens, enable_memory=self.config.enable_memory[0],
            memory_rounds=self.config.memory_rounds, memory_format=self.config.memory_format,
            enable_thinking=(self.args.harness in {'livestar-thought-gated-async', 'livestar-intent-gated-async', 'livestar-think-then-gate-async'}) if qwen35 else None)
        client_type = RealtimeQwen35Agent if qwen35 else RealtimeQwenAgent
        def send(payload):
            if not self.valid(episode):
                raise ExpiredEvidence("actor request belongs to an expired episode")
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["seed"] = 0
            start = self.log.now()
            usage, error, response = {}, None, None
            self.log.append("request_starts", role="actor", stage="actor", episode_id=episode, start=start)
            try:
                response = requests.post(cfg.endpoint, json=payload, timeout=self.args.request_timeout_sec)
                response.raise_for_status()
                usage = response.json().get("usage", {})
                return response
            except Exception as exc:
                error = repr(exc)
                raise
            finally:
                self.log.append("calls", role="actor", stage="actor", episode_id=episode,
                    start=start, ready=self.log.now(), seconds=self.log.now()-start,
                    prompt_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                    cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    discarded_after_return=not self.valid(episode), error=error)
        return client_type(cfg, request_transport=send,
            semantic_controls_specs=self.config.semantic_controls_specs[0])

    async def capture(self, role, scheduled=None):
        episode = self.episode
        pixels, start, end = await self.env.capture_pixels(self.log.now)
        index = self.frame_seq
        self.frame_seq += 1
        target = self.out / "frames" / f"{index:06d}.png"
        try:
            digest = await self.screenshot_writer.write(pixels, target,
                (self.config.width, self.config.height))
        except asyncio.CancelledError:
            self.log.append('capture_abandoned', frame_index=index, episode_id=episode,
                capture_start_mono=start, capture_end_mono=end,
                evidence_source_time=start, path=str(target), time=self.log.now(),
                reason='cancelled_while_persisting; mandatory flush retains artifact')
            raise
        frame = dict(frame_index=index, episode_id=episode, action_seq=self.action_seq,
            capture_start_mono=start, capture_end_mono=end, release_time=self.log.now(),
            scheduled_capture=scheduled, role=role, path=str(target),
            evidence_source_time=start, sha256=digest)
        self.log.append("captures", **frame)
        self.captured += 1
        return frame

    async def sampler(self):
        period = 1 / self.args.capture_fps
        scheduled = self.log.now()
        while not self.stop.is_set():
            await asyncio.sleep(max(0, scheduled - self.log.now()))
            if not self.resetting and not self.stop.is_set():
                role = "controller" if self.args.harness == "livestar-stream-action" else "observer"
                frame = await self.capture(role, scheduled)
                if self.fresh(frame):
                    if self.frames.full():
                        old = self.frames.get_nowait()
                        self.drop_frame(old, "queue_overflow")
                    self.frames.put_nowait(frame)
                    self.max_backlog = max(self.max_backlog, self.frames.qsize())
            scheduled += period
            if scheduled < self.log.now():
                missed = int((self.log.now()-scheduled)//period) + 1
                self.missed += missed
                self.log.append("events", event="missed_capture_slots", count=missed, time=self.log.now())
                scheduled += missed * period

    def drop_frame(self, frame, reason):
        self.dropped += 1
        self.log.append("dropped_frames", frame_index=frame["frame_index"],
                        episode_id=frame["episode_id"], time=self.log.now(), reason=reason)

    async def act(self, client, episode, trigger, observations=(), *, generated=None, gate=None):
        prepared = generated is not None and generated.get('native_prepared', False)
        if not self.valid(episode):
            return None
        if not prepared and self.decisions >= self.args.action_budget:
            self.finish('action_budget')
            return None
        # Streaming actions retain their actual generating evidence. No second
        # screenshot or model call is inserted between generation and execution.
        frame = generated["frame"] if generated is not None else await self.capture("actor")
        if not prepared and not self.fresh(frame):
            self.drop_frame(frame, "actor_capture_expired")
            return None
        if gate is not None:
            if generated is not None or observations:
                raise ValueError('Native gate cannot use generated actions or observation descriptions')
            if not await gate.check(frame):
                return None
            if not self.fresh(frame):
                self.drop_frame(frame, 'actor_capture_expired_after_gate')
                return None
        if observations:
            client.queue_control_signal("Visible screen observations (capture and delivery times in seconds):\n" +
                "\n".join(f'[{o["capture_time"]:.3f} -> {o["delivery_time"]:.3f}] {o["text"]}' for o in observations))
        if not prepared:
            self.decisions += 1
        proposal = generated['proposal'] if prepared else self.decisions
        start = generated['start'] if prepared else self.log.now()
        executed, error, raw, resolved, trace, validity = False, None, None, None, None, None
        submit = accepted = validation_start = None
        try:
            if generated is None:
                raw = await self.model.submit("actor", episode, frame["frame_index"],
                    lambda: client.get_action(Path(frame["path"])), lambda: self.fresh(frame))
                trace = client.pop_logged_interaction()
            else:
                raw = generated["action"]
                trace = generated['interaction'] if prepared else dict(
                    text=generated["text"], generation_id=generated["id"], generated_at=generated["ready"])
                if prepared and generated.get('error'):
                    raise ExpiredEvidence(generated['error'])
                if prepared and generated['base_action_seq'] != self.action_seq:
                    raise ExpiredEvidence('candidate action version expired')
            if not self.fresh(frame):
                raise ExpiredEvidence("actor result expired before input submission")
            if prepared and generated.get('on_decision'):
                # Install completed Native interaction history before validation
                # or browser-lock acquisition. This is independent of executing
                # an action and cannot arm an unsubmitted wait reference.
                accepted = self.log.now()
                generated['on_decision'](accepted)
                self.log.append('decision_acceptances', proposal=proposal, episode_id=episode,
                    frame_index=frame['frame_index'], time=accepted,
                    base_action_seq=generated['base_action_seq'], action_seq=self.action_seq)
            validation_start = self.log.now()
            semantic = inspect_semantic_controls_output(raw, self.agent.semantic_controls_map)
            resolved = map_semantic_controls_output(raw, self.agent.semantic_controls_map)
            validity = self.env._get_executor(self.agent).inspect_action(resolved)
            if not semantic.get("is_valid") or not validity.get("is_valid"):
                self.invalid += 1
                error = "invalid_action"
                if prepared and generated.get("on_invalid"):
                    generated["on_invalid"]()
            else:
                # No intervening await between the last causal check and executor entry.
                self.action_seq += 1
                def mark_executed(event_time=None):
                    nonlocal executed, submit
                    if not executed:
                        if not self.fresh(frame):
                            raise ExpiredEvidence('input expired at submission callback')
                        executed = True
                        submit = self.log.now() if event_time is None else event_time
                        self.executed += 1
                        self.log.append("action_submissions", proposal=proposal, episode_id=episode,
                            action_seq=self.action_seq, frame_index=frame["frame_index"], time=submit,
                            evidence_age_seconds=submit-self.evidence_time(frame), action=resolved)
                        if prepared:
                            generated['on_submit'](submit)
                def input_guard():
                    if not self.fresh(frame):
                        raise ExpiredEvidence("input expired while waiting for browser lock")
                def input_callback(device, method, args, kwargs):
                    event_time = self.log.now()
                    if method != "up":
                        if not self.fresh(frame):
                            raise ExpiredEvidence('input expired at final callback')
                        mark_executed(event_time)
                    self.log.append("input_events", proposal=proposal, episode_id=episode,
                        action_seq=self.action_seq, frame_index=frame["frame_index"],
                        time=event_time, device=device, method=method, args=args, kwargs=kwargs,
                        evidence_age_seconds=event_time-self.evidence_time(frame))
                self.env.input_guard = input_guard
                self.env.input_callback = input_callback
                self.env.wait_callback = mark_executed
                await self.env.execute_action(self.agent, resolved)
                if gate is not None and executed:
                    gate.remember(frame, trace)
        except ExpiredEvidence as exc:
            self.discarded += 1
            error = str(exc)
        except asyncio.CancelledError:
            self.discarded += 1
            error = "cancelled_by_supervisor"
            raise
        finally:
            self.agent.step_index += 1
            if prepared:
                self.log.append('async_actions', proposal=proposal, episode_id=episode,
                    frame_index=frame['frame_index'], generation_start=start,
                    generation_ready=generated['ready'], action_submit=submit,
                    action_end=self.log.now(), executed=executed, trigger=trigger,
                    error=error, history_committed=generated.get('history_committed', generated.get('committed', False)),
                    history_accepted_at=accepted, validation_start=validation_start)
            self.log.append("decisions", proposal=proposal, episode_id=episode, trigger=trigger,
                frame_index=frame["frame_index"], capture_time=frame["capture_end_mono"],
                start=start, ready=self.log.now(), action_submit=submit, executed=executed,
                action=raw, resolved=resolved, validity=validity, error=error,
                observation_ids=[o["id"] for o in observations],
                interaction=client._sanitize_payload_for_logging(client._payload_to_plain_data(trace)) if client else trace)
        # The supervisor performs the final step-budget evaluation after execution.
        if proposal >= self.args.action_budget:
            await self.evaluate_once(allow_reset=False)
            self.finish("action_budget")
        return resolved if executed else None

    async def evaluate_once(self, allow_reset=True):
        # Called only by supervisor except the final budget handoff, serialized below.
        async with self.eval_lock:
            if self.stop.is_set() or self.log.now() >= self.wall_deadline:
                return False
            snapshot = await self.env.capture_state()
            if snapshot is None:
                raise RuntimeError("gameAPI state unavailable")
            if self.stop.is_set() or self.log.now() >= self.wall_deadline:
                return False
            # A late asynchronous evaluation must not mutate accepted task metrics.
            working = SimpleNamespace(step_index=self.agent.step_index,
                eval_metrics=copy.deepcopy(self.agent.eval_metrics))
            result = await self.evaluator.evaluate(working, snapshot.state)
            if self.stop.is_set() or self.log.now() >= self.wall_deadline:
                return False
            speed = await self.env.game_manager.page.evaluate(
                "() => window.__getGameSpeedState ? window.__getGameSpeedState() : null")
            accepted_time = self.log.now()
            if self.stop.is_set() or accepted_time >= self.wall_deadline:
                return False
            self.agent.eval_metrics = working.eval_metrics
            self.last_state, self.last_result = snapshot.state, result
            self.log.append("evaluations", time=accepted_time, episode_id=self.episode,
                action_seq=self.action_seq, step=self.agent.step_index,
                state=self.last_state, speed_state=speed, evaluation=asdict(self.last_result))
            if not speed or speed.get("speedMultiplier") != 1:
                self.finish("clock_error", "Runtime speed is not 1x")
            if speed and speed.get("isPaused") and not (self.last_state.get("terminal") or {}).get("isTerminal"):
                self.finish("clock_error", "Nonterminal game was paused")
            if self.last_result.status == "error":
                self.finish("evaluator_error", self.last_result.summary)
            elif self.last_result.should_stop:
                self.finish(self.last_result.stop_reason or "task_terminal")
            return allow_reset and self.last_result.should_reset and not self.stop.is_set()

    async def poll(self):
        while not self.stop.is_set():
            if await self.evaluate_once():
                await self.reset()
            await asyncio.sleep(self.args.poll_interval_sec)

    async def reset(self):
        self.resetting = True
        old_episode = self.episode
        self.episode += 1  # Invalidate in-flight requests before cancelling any coroutine.
        self.log.append("events", event="episode_invalidated", episode_id=old_episode,
                        next_episode=self.episode, time=self.log.now())
        for task in self.policy_jobs:
            task.cancel()
        await asyncio.gather(*self.policy_jobs, return_exceptions=True)
        while not self.frames.empty():
            self.drop_frame(self.frames.get_nowait(), "episode_reset")
        if self.stop.is_set():
            return
        # Cancellation of the last reserved decision must not reset the game
        # into a new episode whose policy can no longer make progress.
        if self.decisions >= self.args.action_budget:
            self.finish('action_budget')
            return
        if not await self.env.reset_game():
            self.finish("reset_error", "gameAPI.reset failed")
            return
        self.agent.eval_metrics = self.evaluator.reset_metrics(self.agent.eval_metrics)
        self.resets += 1
        self.log.append("events", event="reset", old_episode=old_episode,
            episode_id=self.episode, time=self.log.now())
        self.resetting = False
        self.start_policy()

    def start_policy(self):
        from .harnesses.gameworld_rt import gameworld_loop
        from .harnesses.livestar_rt import LiveStarPolicy
        from .harnesses.livestar_native import HARNESS_MODES, LiveStarNativePolicy
        if self.args.harness == "livestar-stream-action":
            from .harnesses.stream_action import StreamActionPolicy
            self.agent.client = None
            policy = StreamActionPolicy(self, self.episode)
            self.policy_jobs = [self.guard_job(policy.generate()), self.guard_job(policy.execute())]
            return
        self.agent.client = self.make_client(self.episode)
        if self.args.harness == 'livestar-wait-gate':
            from .harnesses.livestar_wait_gate import LiveStarWaitGatePolicy
            policy = LiveStarWaitGatePolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-ours-game':
            from .harnesses.livestar_ours_game import LiveStarOursGamePolicy
            policy = LiveStarOursGamePolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-think-then-gate-async':
            from .harnesses.livestar_think_then_gate_async import LiveStarThinkThenGateAsyncPolicy
            policy = LiveStarThinkThenGateAsyncPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-intent-shared-async':
            from .harnesses.livestar_intent_shared_async import LiveStarIntentSharedAsyncPolicy
            policy = LiveStarIntentSharedAsyncPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-intent-gated-async':
            from .harnesses.livestar_intent_gated_async import LiveStarIntentGatedAsyncPolicy
            policy = LiveStarIntentGatedAsyncPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-thought-gated-async':
            from .harnesses.livestar_thought_gated_async import LiveStarThoughtGatedAsyncPolicy
            policy = LiveStarThoughtGatedAsyncPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == 'livestar-action-gated':
            from .harnesses.livestar_action_gated import LiveStarActionGatedPolicy
            policy = LiveStarActionGatedPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness in HARNESS_MODES:
            policy = LiveStarNativePolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == "gameworld-gated":
            from .harnesses.native_gated import NativeGatedPolicy
            policy = NativeGatedPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.run())]
        elif self.args.harness == "gameworld":
            self.policy_jobs = [self.guard_job(gameworld_loop(self, self.agent.client, self.episode))]
        else:
            policy = LiveStarPolicy(self, self.agent.client, self.episode)
            self.policy_jobs = [self.guard_job(policy.observe()), self.guard_job(policy.act())]

    async def deadline(self):
        if not self.args.wall_budget_sec:
            await self.stop.wait()
            return
        await asyncio.sleep(max(0, self.args.wall_budget_sec - self.log.now()))
        self.finish("deadline")

    async def gate_stall_deadline(self):
        """End a stalled task without granting an action or changing gate state."""
        timeout = getattr(self.args, 'gate_stall_timeout_sec', 0)
        if not timeout:
            await self.stop.wait()
            return
        while not self.stop.is_set():
            remaining = self.last_decision_ready_at + timeout - self.log.now()
            if remaining <= 0:
                self.log.append('events', event='gate_stall_timeout', time=self.log.now(),
                    timeout_seconds=timeout, last_decision_ready_at=self.last_decision_ready_at,
                    decisions=self.decisions, episode_id=self.episode)
                self.finish('gate_stall')
                return
            await asyncio.sleep(remaining)

    async def run(self):
        from .harnesses.livestar_native import HARNESS_MODES
        jobs = []
        self.eval_lock = asyncio.Lock()
        try:
            await self.env.start()
            self.log.origin = time.perf_counter()
            self.model.start()
            self.start_policy()
            jobs = [self.guard_job(self.poll()), asyncio.create_task(self.deadline())]
            if getattr(self.args, 'gate_stall_timeout_sec', 0):
                jobs.append(self.guard_job(self.gate_stall_deadline()))
            if self.args.harness not in {"gameworld", "gameworld-gated", *HARNESS_MODES}:
                jobs.append(self.guard_job(self.sampler()))
            await self.stop.wait()
        except Exception as exc:
            self.finish("infrastructure_error", repr(exc))
        finally:
            self.stop.set()
            for task in [*jobs, *self.policy_jobs]:
                task.cancel()
            await asyncio.gather(*jobs, *self.policy_jobs, return_exceptions=True)
            # Browser/control deadline does not wait for a slow HTTP request.
            # Preserve the last in-budget evaluation. A cleanup screenshot must
            # never award success for progress made after the wall deadline.
            await self.env.close_game()
            browser_closed = self.log.now()
            if self.model.worker:
                await self.model.close()
            capture_flush_start = self.log.now()
            try:
                await self.screenshot_writer.flush()
            except Exception as exc:
                self.error = self.error or repr(exc)
                self.reason = 'infrastructure_error'
            capture_flush_seconds = self.log.now() - capture_flush_start
            # Gameplay/browser deadlines do not wait for FUSE log writes. All
            # records must nevertheless be durable before reading costs or accepting a run.
            journal_flush_start = self.log.now()
            self.log.close()
            journal_flush_seconds = self.log.now() - journal_flush_start
            calls = [json.loads(line) for line in (self.out / "calls.jsonl").read_text().splitlines()] if (self.out / "calls.jsonl").exists() else []
            costs = {}
            for stage in {c["stage"] for c in calls}:
                rows = [c for c in calls if c["stage"] == stage]
                costs[stage] = dict(calls=len(rows), seconds=sum(c["seconds"] for c in rows),
                    prompt_tokens=sum(c.get("prompt_tokens") or 0 for c in rows),
                    output_tokens=sum(c.get("output_tokens") or 0 for c in rows),
                    unknown_token_usage=sum(c.get("prompt_tokens") is None for c in rows),
                    errors=sum(c.get("error") is not None for c in rows))
            result = dict(status="error" if self.error else "completed", error=self.error,
                harness=self.args.harness, task=self.config.task_id, game=self.config.game_id,
                seed=self.args.seed, stop_reason=self.reason,
                gate_stall_timeout_sec=getattr(self.args, 'gate_stall_timeout_sec', 0),
                last_decision_ready_seconds=self.last_decision_ready_at,
                success=bool(self.last_result and self.last_result.status == "success" and not self.error),
                progress=self.agent.eval_metrics.get("progress", 0), metrics=self.agent.eval_metrics,
                elapsed_seconds=self.elapsed, browser_closed_seconds=browser_closed,
                journal_flush_seconds=journal_flush_seconds,
                capture_io_flush_seconds=capture_flush_seconds,
                capture_io_pending_after_flush=len(self.screenshot_writer.pending),
                cleanup_complete_seconds=self.log.now(), decisions=self.decisions, executed_actions=self.executed,
                invalid_actions=self.invalid, discarded_returns=self.discarded, resets=self.resets,
                captured_frames=self.captured, dropped_frames=self.dropped, missed_capture_slots=self.missed,
                max_backlog=self.max_backlog, observer_fires=self.observer_fires,
                actor_continuations=self.continuations, costs=costs,
                generated_actions=self.generated_actions, dropped_actions=self.dropped_actions,
                cost_note="All started requests, including abandoned results; HTTP time is not GPU kernel time.")
            save_json(self.out / "summary.json", result)
        return result
