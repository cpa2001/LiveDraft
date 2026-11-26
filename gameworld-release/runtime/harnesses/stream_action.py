"""One persistent LiveStar frame/action session; no caption, gate or actor call."""
from __future__ import annotations

import asyncio
from collections import deque
import copy
import json
import re
from types import SimpleNamespace

from agents.mm_agents.qwen_common.general import QwenGeneralAgent
from runtime.realtime_actor import generate_native_action, prepare_native_action
from runtime.realtime_common import ExpiredEvidence


def action_prompt(config, context="history"):
    """The complete native system prompt, identical in every context mode."""
    return config.system_prompts[0]


def action_context(config, context="history"):
    """Streaming-only context belongs in user turns, outside native rules."""
    controls = json.dumps(config.semantic_controls_specs[0], ensure_ascii=False)
    prompt = "Semantic control definitions, including fixed durations:\n" + controls + """

You control a game running continuously at normal speed. Screenshots arrive with
capture timestamps while the game and action executor keep running. Use the
latest screenshot and earlier frames to judge motion and choose the next action.
Earlier assistant messages are proposed actions; executor acknowledgements say
which were submitted, completed or dropped. Do not assume a proposal executed.
"""
    if context == "stateful":
        prompt += """
Use the native short <think> sentence to state your visual estimate and next
control. This sentence may be recalled at the next decision. Correct an old
estimate when the current screenshots contradict it. Use only visual evidence
and executor receipts. An estimate is not a game-state measurement.
"""
    elif context == "grounded":
        prompt += """
Ground the native short <think> sentence in the CURRENT visible geometry and
the next control. Compare earlier images only to determine motion. Do not
describe imagined progress or assume the previous action worked. This sentence
is not recalled at the next request.
"""
    else:
        if context == "predictive":
            prompt += ("The game continues moving during your response. Estimate motion from the screenshot timestamps "
                "and anticipate where objects will be when input starts. Choose a control for that future position.\n")
    return prompt


def parse_action(text):
    """Use exactly the native parser, including its JSON fallback behavior."""
    return QwenGeneralAgent._parse_tool_call_text(text)


def action_thought(text):
    """Optional stateful context comes from the native short think sentence."""
    if parse_action(text) is None:
        return None
    match = re.search(r"<think>\s*(.*?)\s*</think>", text, flags=re.DOTALL)
    if match and 0 < len(match.group(1)) <= 768:
        return match.group(1)
    return None


def make_action_session(engine, args, config, clock, system_prompt, generate, *, context_prompt=""):
    from evaluate.sentinel.screen_session import ScreenSession
    from runtime.harnesses.visual_context import frame_ids, input_delay, PillarboxTransformer

    class ActionSession(ScreenSession):
        feedback = "[]"
        action_memory = ""

        def _request_context(self, t, recall=None, anticipation=None):
            mode=getattr(args, "stream_context", "history")
            limit=getattr(args, "stream_history_frames", 0)
            if mode == "history" and not limit:
                return super()._request_context(t, recall, anticipation)
            if mode == "history":
                clips=self._captioned_clips()[-(limit-1):] if limit > 1 else []
                history=[];gids=[]
                for i,clip in enumerate(clips):
                    history.append(((self._task_lead() if i == 0 else "") +
                        "".join(self._frame_marker(f.t) for f in clip.frames), clip.caption))
                    gids.extend(f.t for f in clip.frames)
                return gids+[t],history,self._frame_question(t,recall,history,anticipation)
            stride = getattr(args, "stream_history_stride", 1)
            available = self._committed_gids() + [t]
            gids = frame_ids(available, {g:self.frame_arrivals[g].sample_time for g in available},
                t, limit, span=getattr(args, 'stream_context_span_sec', 0), stride=stride)
            question=self._task_lead()+"\nRecent screenshots, oldest to newest:\n"
            for gid in gids:
                question+=("CURRENT SCREEN. " if gid == t else "Earlier screen. ")+self._frame_marker(gid)
            if mode == "predictive":
                delay = input_delay(self.frame_arrivals[t].sample_time, self.clock.now(),
                    self.request_latencies, self.queue_delays)
                question += (f"\nEstimated delay from the CURRENT capture to input: {delay:.3f} seconds. "
                    "Use the actual frame times to anticipate object motion over that interval.\n")
            if mode == "stateful":
                question += ("\nYour previous visual estimate (may be wrong or outdated):\n"
                    + (self.action_memory or "No estimate yet.") + "\n")
            question+=("\nExecutor events recorded before this request (these may be newer than the last screenshot):\n"
                +self.feedback+"\nChoose an action for the CURRENT screen and the task goal. "
                "Compare recent positions to estimate motion. Previous actions are records, not instructions to repeat. "
                "If waiting or repeating an action has not advanced the visible game, reconsider that choice. "
                "When the game awaits input, use a legal control to begin. "
                "Follow the original Output Format for the next action.\n")
            if mode == "stateful":
                question += "Use the native short think sentence for your updated visual estimate and next control.\n"
            elif mode == "grounded":
                question += "Ground the native short think sentence in CURRENT visible geometry.\n"
            return gids,[],question

        def _frame_question(self, t, recall, history, anticipation=None):
            return super()._frame_question(t, recall, history, anticipation) + (
                "\nRecent executor acknowledgements (seconds since episode run start):\n"
                + self.feedback + "\nFollow the original Output Format for the next action.\n")

        def _action_frame(self, t):
            # Bypass the caption-specific gate/rearm lifecycle completely.
            if self.stm.clips:
                previous = self.stm.clips[-1]
                self.stm.finalize_clip(previous.caption, self._cap_tokens(previous.caption), None)
            gids, history, question = self._request_context(t)
            frames = [self.frames_px[g] for g in gids]
            transforms = []
            if self.frame_transformer is not None:
                frames, transforms = self.frame_transformer.transform(frames)
                if transforms:
                    question += '\nAll images show the same horizontal region; uniform sidebars were removed. All non-background pixels remain.\n'
                    left, _, right, _ = transforms[0]['crop_box']
                    width, height = transforms[0]['original_size']
                    question += (f'Original viewport: {width} by {height} pixels. Images show original horizontal '
                        f'pixels [{left}, {right}), with full height. If a registered action takes pixel '
                        f'coordinates, use original viewport coordinates: original x = cropped x + {left}; y is unchanged.\n')
            prompt = prepare_native_action(self.engine, system_prompt, history, question, frames)
            self.current_trace.update(context_frames=[self.frame_arrivals[g].frame_id for g in gids],
                context_capture_times=[self.frame_arrivals[g].sample_time for g in gids],
                controller_image_transforms=transforms,
                history_turns=len(history), action_context_tokens=len(prompt.expected_ids))
            if hasattr(clock,"append") and (t < 3 or t % 30 == 0):
                clock.append("controller_context", frame_id=self.frame_arrivals[t].frame_id,
                    system_prompt=system_prompt, history=history, question=question,
                    context_frames=[self.frame_arrivals[g].frame_id for g in gids])
            started = self.clock.now()
            result = generate(prompt, self.gen_cfg["max_new_tokens"])
            self.request_latencies.append(max(0, self.clock.now() - started))
            text = result["text"]
            if getattr(args, "stream_context", "history") == "stateful":
                thought = action_thought(text)
                if thought is not None:
                    self.action_memory = thought
            self.current_trace.update(action_tokens=len(result["token_ids"]),
                action_hit_cap=result["finish_reason"] == "length", action_ready=self.clock.now())
            self._account(text)
            self.stm.start_clip()
            self.stm.add_frame(t=t, score=0.0, n_tokens=self.backend.tokens_per_frame)
            self.stm.clips[-1].caption = text
            self._record_fire(t, text, "birth" if t == 0 else "commit")
            self.stats.decode += 1

        def _init_frame(self):
            self._action_frame(0)

        _step_frame = _action_frame

    session = ActionSession(engine, args, config, clock, task_prompt=context_prompt)
    session.request_latencies = deque(maxlen=8)
    session.queue_delays = deque(maxlen=8)
    crop = getattr(args, 'stream_crop', 'none')
    session.frame_transformer = (PillarboxTransformer(engine, args.stream_crop_dir, mode=crop)
        if crop in {'pillarbox', 'uniform'} else None)
    session.video_id = "screen"
    return session


class StreamActionPolicy:
    def __init__(self, supervisor, episode):
        self.s, self.episode = supervisor, episode
        self.pending = asyncio.Queue(maxsize=1)
        self.acknowledgements = deque(maxlen=6)
        self.feedback = "[]"
        self.current = None
        sampling = getattr(supervisor.engine, "caption_sampling", {})
        if any(float(sampling.get(name, 0)) != 0 for name in ("temperature", "presence_penalty", "frequency_penalty")):
            raise ValueError("Direct-action protocol requires greedy decoding without additive penalties")
        args = copy.deepcopy(supervisor.observer_args)
        args.max_new_tokens = supervisor.args.actor_max_tokens
        args.stream_context = getattr(supervisor.args, "stream_context", "history")
        args.stream_history_frames = getattr(supervisor.args, "stream_history_frames", 0)
        args.stream_history_stride = getattr(supervisor.args, "stream_history_stride", 1)
        args.stream_context_span_sec = getattr(supervisor.args, 'stream_context_span_sec', 0)
        args.stream_crop = getattr(supervisor.args, 'stream_crop', 'none')
        args.stream_crop_dir = supervisor.out / 'controller_frames'
        self.session = make_action_session(supervisor.engine, args, supervisor.observer_config,
            supervisor.log, action_prompt(supervisor.config), self.request,
            context_prompt=action_context(supervisor.config, args.stream_context))

    def acknowledge(self, packet, status):
        row = dict(id=packet["id"], frame_index=packet["frame"]["frame_index"],
            episode_id=self.episode, time=self.s.log.now(), status=status, action=packet["action"])
        self.acknowledgements.append(row)
        if getattr(self.s.args, 'stream_context', 'history') == 'predictive' and status == 'execution_requested':
            self.session.queue_delays.append(max(0, row['time'] - packet['ready']))
        # Atomic string replacement provides an immutable snapshot to the model thread.
        if getattr(self.s.args,"stream_context","history") in {"feedback", "stateful", "predictive", "grounded"}:
            latest={r['id']:r for r in self.acknowledgements}
            self.feedback=json.dumps([dict(time=round(r['time'],3),status=r['status'],
                action=r['action']) for r in list(latest.values())[-3:]],ensure_ascii=False)
        else:
            self.feedback = json.dumps(list(self.acknowledgements), ensure_ascii=False)
        self.s.log.append("action_acknowledgements", **row)

    def request(self, prompt, max_tokens):
        s, item = self.s, self.current
        if not s.fresh(item):
            raise ExpiredEvidence("stream evidence expired before generation")
        start, before, error = s.log.now(), len(s.engine.calls), None
        s.log.append("request_starts", role="controller", stage="action_generate",
            episode_id=self.episode, frame_index=item["frame_index"], start=start)
        try:
            return generate_native_action(s.engine, prompt, max_tokens)
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            costs = s.engine.calls[before:] or [dict(prompt_tokens=None, output_tokens=None)]
            for cost in costs:
                s.log.append("calls", **{**cost, "role":"controller", "stage":"action_generate",
                    "episode_id":self.episode, "frame_index":item["frame_index"],
                    "start":start, "ready":s.log.now(), "seconds":cost.get("seconds", s.log.now()-start),
                    "discarded_after_return":not s.fresh(item), "error":error})

    def process(self, item):
        from streaming_arrival import ReleasedFrame
        s = self.s
        if not s.fresh(item):
            raise ExpiredEvidence("stream input expired")
        row = dict(item, foreground_start=s.log.now(), backlog_at_start=s.frames.qsize())
        self.current = item
        self.session.current_trace = row
        self.session.feedback = self.feedback
        try:
            frame = s.engine.load_frame(item["path"], item["sha256"])
            arrival = SimpleNamespace(video_id="screen", frame_id=str(item["frame_index"]),
                path=item["path"], image_sha256=item["sha256"], sample_time=item["capture_end_mono"],
                evidence_source_time=item["capture_end_mono"], scheduled_arrival_offset=item["scheduled_capture"])
            fired = self.session.step_arrival(ReleasedFrame(arrival, item["release_time"]), frame, row["foreground_start"])
            if not fired:
                raise RuntimeError("Direct-action session failed to generate an action")
            row["completed"] = True
            return self.session.fires[-1].text
        finally:
            s.log.append("frame_trace", **{**row, "foreground_end":s.log.now()})

    def offer(self, packet):
        if self.pending.full():
            self.drop(self.pending.get_nowait(), "superseded_before_execution")
        self.pending.put_nowait(packet)

    def drop(self, packet, reason):
        self.s.dropped_actions += 1
        self.acknowledge(packet, reason)

    async def generate(self):
        s = self.s
        try:
            while s.valid(self.episode):
                item = await s.frames.get()
                # A slow request must not turn pending captures into a delayed replay.
                while not s.frames.empty():
                    s.drop_frame(item, "superseded_before_generation")
                    item = s.frames.get_nowait()
                if not s.fresh(item) or item["episode_id"] != self.episode:
                    s.drop_frame(item, "stream_input_expired")
                    continue
                try:
                    text = await s.model.submit("controller", self.episode, item["frame_index"],
                        lambda: self.process(item), lambda: s.fresh(item))
                except ExpiredEvidence:
                    s.drop_frame(item, "expired_in_model_queue")
                    continue
                s.generated_actions += 1
                packet = dict(id=f'{self.episode}:{item["frame_index"]}', frame=item,
                    action=parse_action(text),
                    text=text, ready=s.log.now())
                s.log.append("generated_actions", **packet)
                if not s.fresh(item):
                    self.drop(packet, "expired_at_delivery")
                    continue
                self.offer(packet)
        finally:
            while not self.pending.empty():
                self.drop(self.pending.get_nowait(), "episode_closed")

    async def execute(self):
        s = self.s
        while s.valid(self.episode):
            packet = await self.pending.get()
            if not s.fresh(packet["frame"]):
                self.drop(packet, "expired_before_execution")
                continue
            self.acknowledge(packet, "execution_requested")
            try:
                resolved = await s.act(None, self.episode, "stream_action", generated=packet)
            except asyncio.CancelledError:
                self.acknowledge(packet, "execution_cancelled")
                raise
            self.acknowledge(packet, "executed" if resolved else "rejected")
