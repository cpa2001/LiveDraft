"""LiveStar ScreenSession bridge, bounded sampling, causal append and actor continuation."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from runtime.realtime_common import ExpiredEvidence

OBSERVER_PROMPT = """Describe the visible game screen for a player acting in real time.
Task: {task}
Report the player's visible position relative to platforms, obstacles or targets,
visible motion/alignment, visible score and immediate dangers or opportunities.
Use at most three short factual sentences. Describe only the pixels available so
far. Do not invent hidden coordinates, future events, or issue executable actions.
"""


def make_session(engine, args, config, clock, task, periodic):
    from evaluate.sentinel.screen_session import ScreenSession
    from streaming_gate import GateDecision

    class GameScreenSession(ScreenSession):
        stage = None

        def _score_call(self, *args, **kwargs):
            self.stage = "rearm" if (kwargs.get("self_check") or len(args) > 2 and args[2]) else "gate"
            return super()._score_call(*args, **kwargs)

        def _generate_call(self, *args, **kwargs):
            self.stage = "caption"
            return super()._generate_call(*args, **kwargs)

        def _gate_decision(self, t, caption, recall=None):
            if periodic:
                # Only due frames enter periodic mode. Retain native STM clip
                # finalization/generation/rearm, but pay no natural gate request.
                return GateDecision(True, self.gate.reference.reference_ppl, None, None)
            return super()._gate_decision(t, caption, recall)

    session = GameScreenSession(engine, args, config, clock,
        task_prompt=OBSERVER_PROMPT.format(task=task))
    session.video_id = "screen"
    return session


class LiveStarPolicy:
    def __init__(self, supervisor, client, episode):
        self.s, self.client, self.episode = supervisor, client, episode
        self.periodic = self.s.args.harness == "livestar-periodic"
        self.observations = []
        self.wake = asyncio.Event()
        self.active = False
        self.next_period = 0.0
        self.session = make_session(self.s.engine, self.s.observer_args,
            self.s.observer_config, self.s.log, self.s.task_prompt, self.periodic)

    def process(self, item):
        from streaming_arrival import ReleasedFrame
        s = self.s
        if not s.fresh(item):
            raise ExpiredEvidence("observer input expired")
        row = dict(item, foreground_start=s.log.now(), backlog_at_start=s.frames.qsize())
        self.session.current_trace = row
        frame = s.engine.load_frame(item["path"], item["sha256"])
        arrival = SimpleNamespace(video_id="screen", frame_id=str(item["frame_index"]),
            path=item["path"], image_sha256=item["sha256"], sample_time=item["capture_end_mono"],
            evidence_source_time=item["capture_end_mono"], scheduled_arrival_offset=item["scheduled_capture"])
        # Wrappers only live inside this serialized transaction. Actor requests
        # use the same server via the native GameWorld adapter.
        original_score, original_generate = s.engine.score, s.engine.generate
        def recorded(method):
            def call(*args, **kwargs):
                if not s.valid(self.episode):
                    raise ExpiredEvidence("observer request expired at transaction boundary")
                start, before = s.log.now(), len(s.engine.calls)
                stage, error = self.session.stage, None
                s.log.append("request_starts", role="observer", stage=stage,
                    episode_id=self.episode, frame_index=item["frame_index"], start=start)
                try:
                    return method(*args, **kwargs)
                except Exception as exc:
                    error = repr(exc)
                    raise
                finally:
                    records = s.engine.calls[before:]
                    if not records:
                        records = [dict(prompt_tokens=None, output_tokens=None)]
                    for cost in records:
                        s.log.append("calls", **{**cost, "role":"observer", "stage":stage,
                            "episode_id":self.episode, "frame_index":item["frame_index"],
                            "start":start, "ready":s.log.now(), "seconds":cost.get("seconds", s.log.now()-start),
                            "discarded_after_return":not s.valid(self.episode), "error":error})
            return call
        s.engine.score, s.engine.generate = recorded(original_score), recorded(original_generate)
        try:
            fired = self.session.step_arrival(ReleasedFrame(arrival, item["release_time"]), frame, row["foreground_start"])
            row.update(fire=fired, foreground_end=s.log.now(), periodic=self.periodic)
            return self.session.fires[-1].text if fired else None
        finally:
            s.engine.score, s.engine.generate = original_score, original_generate
            s.log.append("frame_trace", **row)

    async def observe(self):
        s = self.s
        while s.valid(self.episode):
            item = await s.frames.get()
            if not s.fresh(item) or item["episode_id"] != self.episode:
                s.drop_frame(item, "observer_expired")
                continue
            if self.periodic and item["capture_end_mono"] < self.next_period:
                s.drop_frame(item, "periodic_not_due")
                continue
            try:
                caption = await s.model.submit("observer", self.episode, item["frame_index"],
                    lambda: self.process(item), lambda: s.fresh(item))
            except ExpiredEvidence:
                s.drop_frame(item, "expired_in_model_queue")
                continue
            if self.periodic:
                # Absolute capture slots; never reconstruct or catch up missed frames.
                period = s.args.periodic_sec
                self.next_period = (int(s.log.now() / period)+1)*period
            if caption:
                if not s.fresh(item):
                    s.drop_frame(item, "caption_expired_at_delivery")
                    continue
                observation = dict(id=f"{self.episode}:{len(self.observations)}",
                    episode_id=self.episode, frame_index=item["frame_index"],
                    capture_time=item["capture_end_mono"], delivery_time=s.log.now(), text=caption,
                    operation="append", trigger="periodic" if self.periodic else "natural_gate")
                self.observations.append(observation)
                s.observer_fires += 1
                s.log.append("deliveries", **observation)
                self.wake.set()

    async def act(self):
        s = self.s
        while s.valid(self.episode):
            if not self.active:
                await self.wake.wait()
            triggered = self.wake.is_set()
            self.wake.clear()
            trigger = ("periodic" if self.periodic else "gate_fire") if triggered else "action_continuation"
            if not triggered:
                s.continuations += 1
            observations = list(self.observations[-s.args.observation_history:])
            action = await s.act(self.client, self.episode, trigger, observations)
            # Native wait is executed and counted before returning to monitoring.
            # Invalid proposals remain explicit and retry on a fresh screenshot.
            self.active = action is None or action.get("action") != "wait"
