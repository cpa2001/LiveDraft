"""One causal native-thinking job, with explicit pause/cap/publish boundaries.

The scheduler owns time and admission. A job never waits for another frame,
sees a future fire schedule, changes the gate, or writes captions into STM.
"""

from dataclasses import dataclass
import hashlib
import json

import torch

PLANNER_PROMPT = (
    "Briefly reason about the observed action and its likely next step. "
    "Then output a compact JSON object with keys observed, next, confirm, reject. "
    "The next step is a hypothesis, not an observed fact. Do not narrate unseen events."
)


def validate_plan(text):
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {"observed", "next", "confirm", "reject"}:
        return None
    if not all(isinstance(v, str) and v.strip() for v in value.values()):
        return None
    # An immutable normalized representation, never an instruction to announce
    # a prediction as an already observed fact.
    return tuple((k, value[k]) for k in ("observed", "next", "confirm", "reject"))


def snapshot_blueprint(session, manifest_hash, question=PLANNER_PROMPT):
    gids = session._committed_gids()
    if not gids or max(gids) > session.arrival_watermark:
        raise ValueError("planner snapshot exceeded processed evidence")
    current = session.frame_arrivals[session.arrival_watermark]
    frames = [session.frame_arrivals[g] for g in gids]
    blueprint = {"video_id": session.video_id, "frame_id": current.frame_id,
                 "manifest_hash": manifest_hash, "caption_epoch": len(session.fires),
                 "source_seconds": current.sample_time, "observed_until": max(a.evidence_source_time for a in frames),
                 "history": session._derive_history(), "question": question,
                 "frames": [{"frame_id": a.frame_id, "path": a.path, "image_sha256": a.image_sha256,
                             "evidence_source_time": a.evidence_source_time} for a in frames],
                 "grid": list(session.backend.loader.grid)}
    if sum(q.count("<image>") for q, _ in blueprint["history"]) != len(frames):
        raise ValueError("planner snapshot history/image identities disagree")
    blueprint["snapshot_id"] = hashlib.sha256(json.dumps(blueprint, sort_keys=True).encode()).hexdigest()
    return blueprint


@dataclass(frozen=True)
class PlannerSnapshot:
    snapshot_id: str
    video_id: str
    frame_id: str
    manifest_hash: str
    caption_epoch: int
    source_seconds: float
    observed_until: float
    history: tuple
    pixels: tuple
    features: tuple
    grid: tuple
    question: str = PLANNER_PROMPT

    @classmethod
    def from_session(cls, session, manifest_hash, question=PLANNER_PROMPT):
        data = snapshot_blueprint(session, manifest_hash, question)
        gids = session._committed_gids()
        # Arrival tensors are write-once, never modified in-place; holding
        # these references keeps evicted evidence alive only for this one job.
        # Prefill concatenates them into its own request inputs/DeepStack cache.
        return cls(data["snapshot_id"], data["video_id"], data["frame_id"], manifest_hash,
                   data["caption_epoch"], data["source_seconds"], data["observed_until"],
                   tuple(tuple(h) for h in data["history"]), tuple(session.frames_px[g] for g in gids),
                   tuple(session.vit_cache[g] for g in gids), tuple(data["grid"]), question)


@dataclass(frozen=True)
class PublishedPlan:
    snapshot_id: str
    caption_epoch: int
    observed_until: float
    fields: tuple


class PlannerTask:
    def __init__(self, model, snapshot, think_cap=128, plan_cap=64, cache_limit_mib=1024,
                 max_context_tokens=None):
        self.model, self.snapshot = model, snapshot
        self.think_cap, self.plan_cap = think_cap, plan_cap
        self.cache_limit_mib = cache_limit_mib
        self.max_context_tokens = max_context_tokens
        self.phase = "PREFILL"
        self.reason = None
        self.state = self.policy = self.plan = None
        self.think_ids, self.plan_ids = [], []
        self.think_tokens = self.plan_tokens = 0
        self.prefill_tokens = 0
        self.cache_mib = 0.0
        self.spent_seconds = 0.0
        self.unit_counts = {"prefill": 0, "decode": 0, "publish": 0}

    @property
    def terminal(self):
        return self.phase in ("READY", "FAILED", "CANCELLED")

    def prefill(self):
        from backends import qwen3vl_kv as kv
        if self.phase != "PREFILL":
            raise RuntimeError("planner prefill can run only once")
        if tuple(self.model.loader.grid) != self.snapshot.grid:
            raise ValueError("planner's image grid changed while paused")
        generation = self.model._prepare_planner_generation_chat(
            torch.cat(self.snapshot.pixels), self.snapshot.question,
            {"max_new_tokens": self.think_cap + self.plan_cap, "repetition_penalty": 1.05},
            history=list(self.snapshot.history), num_patches_list=[1] * len(self.snapshot.pixels),
            visual_features=torch.cat(self.snapshot.features))
        self.prefill_tokens = int(generation.input_ids.shape[1])
        if (self.max_context_tokens is not None and
                self.prefill_tokens + self.think_cap + self.plan_cap > self.max_context_tokens):
            self.cancel("unsupported_context")
            return
        self.policy = self.model._capture_prepared_generation_policy(generation)
        self.state = kv.start_text_decode(self.model, generation)
        self.prefill_tokens = self.state.prompt_len
        self.cache_mib = sum(t.numel() * t.element_size() for layer in self.state.past_key_values for t in layer) / 1024 ** 2
        self.unit_counts["prefill"] += 1
        self.phase = "THINK"
        if self.cache_mib > self.cache_limit_mib:
            self.cancel("memory_pressure")

    def decode_one(self):
        from backends import qwen3vl_kv as kv
        if self.phase not in ("THINK", "PLAN"):
            raise RuntimeError("planner decoder is not active")
        scores = self.policy.logits_processor(self.state.input_ids, self.state.next_logits.float().clone())
        token = int(scores.argmax(-1))
        self.unit_counts["decode"] += 1
        eos = self.model.answer_policy.eos_token_ids
        if self.phase == "THINK":
            self.think_tokens += 1
            self.think_ids.append(token)
            if token == self.model.tokenizer.convert_tokens_to_ids("</think>"):
                self.phase = "PLAN"
            elif token in eos:
                self.phase, self.reason = "FAILED", "eos_before_think_close"
            elif self.think_tokens >= self.think_cap:
                self.phase, self.reason = "FAILED", "think_cap_exhausted"
        else:
            self.plan_tokens += 1
            if token in eos:
                self.phase = "PUBLISH"
            else:
                self.plan_ids.append(token)
                if self.plan_tokens >= self.plan_cap:
                    self.phase, self.reason = "FAILED", "plan_cap_exhausted"
        if self.phase in ("THINK", "PLAN"):
            self.state = kv.advance_text_decode(self.model, self.state, token)
            # KV grows linearly during text decoding; enforce the cap on every
            # unit, including the requests that were initially just below it.
            self.cache_mib = sum(t.numel() * t.element_size() for layer in self.state.past_key_values for t in layer) / 1024 ** 2
            if self.cache_mib > self.cache_limit_mib:
                self.cancel("memory_pressure")

    def publish(self):
        if self.phase != "PUBLISH":
            raise RuntimeError("partial/native reasoning cannot be published")
        fields = validate_plan(self.model.tokenizer.decode(self.plan_ids, skip_special_tokens=False))
        self.unit_counts["publish"] += 1
        if fields is None:
            self.phase, self.reason = "FAILED", "invalid_json"
        else:
            s = self.snapshot
            self.plan = PublishedPlan(s.snapshot_id, s.caption_epoch, s.observed_until, fields)
            self.phase = "READY"
        self.state = self.policy = None

    def cancel(self, reason):
        self.phase, self.reason = "CANCELLED", reason
        self.state = self.policy = self.plan = None

    def dispose(self):
        """Release a finished job's tensors; the coordinator keeps scalar logs."""
        self.state = self.policy = None
        self.snapshot = None

    def unit(self):
        if self.phase == "PREFILL":
            return "prefill", self.prefill
        if self.phase in ("THINK", "PLAN"):
            return "decode", self.decode_one
        if self.phase == "PUBLISH":
            return "publish", self.publish
        return None


class PlannerCoordinator:
    """One paid shadow job; only this foreground executor mutates its state.

    The coordinator receives the current processed frame and next *arrival*
    deadline. It never receives the future fire replay or any GT.
    """
    def __init__(self, model, config, profile, clock, manifest_hash):
        self.model, self.config, self.profile = model, config, profile
        self.clock, self.manifest_hash = clock, manifest_hash
        self.estimates = {k: float(v['reserve_seconds']) for k, v in profile['reserves'].items()}
        self.estimates['publish'] = max(self.estimates.get('publish', 0), self.estimates['publish_probe'])
        for key in ('foreground_silent', 'prefill', 'decode', 'publish', 'cleanup'):
            if not 0 < self.estimates[key] < float('inf'):
                raise ValueError('missing/invalid calibrated unit: ' + key)
        self.task = None
        self.ready_at = None
        self.trace, self.jobs, self.fire_checks, self.reasoning = [], [], [], []
        self.last_reason = 'no_silent'
        self.started = self.ready = 0
        self.background_seconds = 0.0
        self.max_unit_seconds = 0.0

    def _job_key(self):
        s = self.task.snapshot
        return dict(video_id=s.video_id, frame_id=s.frame_id, caption_epoch=s.caption_epoch,
                    snapshot_id=s.snapshot_id, manifest_hash=s.manifest_hash,
                    observed_until=s.observed_until, snapshot_source_seconds=s.source_seconds)

    def _new_task(self, session):
        snapshot = PlannerSnapshot.from_session(session, self.manifest_hash)
        return PlannerTask(self.model, snapshot, self.config.think_max_new_tokens,
                           self.config.plan_max_new_tokens, self.config.planner_cache_limit_mib,
                           self.profile['max_context_tokens'])

    def _retire(self, reason):
        if self.task is None:
            return
        task = self.task
        row = dict(self._job_key(), phase=task.phase, reason=reason,
                   failure_reason=task.reason, think_tokens=task.think_tokens, plan_tokens=task.plan_tokens,
                   prefill_tokens=task.prefill_tokens, cache_mib=task.cache_mib,
                   spent_seconds=task.spent_seconds, ready_at=self.ready_at,
                   used=(reason == 'cot_consumed'), shadow_hit=(reason == 'shadow_hit'),
                   plan_fields=dict(task.plan.fields) if getattr(task, 'plan', None) else None)
        self.jobs.append(row)
        self.reasoning.append(dict(snapshot_id=task.snapshot.snapshot_id,
                                   think_ids=task.think_ids, plan_ids=task.plan_ids))
        task.dispose()
        self.task = self.ready_at = None
        self.last_reason = reason

    def _invalid_reason(self, source_seconds, epoch):
        if self.task is None:
            return None
        if self.task.snapshot.caption_epoch != epoch:
            return 'epoch_changed'
        if source_seconds - self.task.snapshot.source_seconds > self.config.planner_ttl_seconds:
            return 'expired'
        return None

    def before_fire(self, session, t):
        """Inside the charged foreground call, immediately before generation.

        This is a non-blocking readiness check. Shadow never returns prompt
        text or modifies the answer request. Cleanup here is foreground cost.
        """
        start = self.clock.now()
        source = session._source_time(t)
        invalid = self._invalid_reason(source, len(session.fires))
        if invalid:
            self._retire(invalid)
        hit = bool(self.task is not None and self.task.phase == 'READY' and
                   self.ready_at is not None and self.ready_at <= self.clock.now())
        reason = 'shadow_hit' if hit else ('incomplete' if self.task is not None else self.last_reason)
        row = dict(video_id=session.video_id, frame_id=session.frame_arrivals[t].frame_id,
                   caption_epoch=len(session.fires), source_seconds=source,
                   first_frame=(t == 0), ready_hit=hit, reason=reason, check_time=self.clock.now())
        if self.task is not None:
            row.update(snapshot_id=self.task.snapshot.snapshot_id, think_tokens=self.task.think_tokens,
                       plan_tokens=self.task.plan_tokens, ready_at=self.ready_at)
            self._retire('shadow_hit' if hit else 'epoch_changed')
        row['check_cleanup_seconds'] = self.clock.now() - start
        self.fire_checks.append(row)
        return row

    def tick(self, session, frame_row, fifo, deadline, last_frame):
        from streaming_arrival import TickBudget
        start = self.clock.now()
        fired = frame_row['fire']
        measured_foreground = frame_row.get('foreground_seconds', 0)
        tightened_foreground = not fired and measured_foreground > self.estimates['foreground_silent']
        if tightened_foreground:
            self.estimates['foreground_silent'] = measured_foreground
        invalid = self._invalid_reason(frame_row['source_seconds'], len(session.fires))
        if invalid or last_frame:
            _, cleanup = self.clock.measure(lambda: self._retire(invalid or 'stream_end'))
            self.max_unit_seconds = max(self.max_unit_seconds, cleanup)
        budget = TickBudget(self.clock, 1 / (self.config.input_fps * self.config.playback_rate),
                            self.estimates['foreground_silent'], self.config.guard_seconds,
                            deadline if deadline is not None else self.clock.now(),
                            not fired, last_frame, fifo.backlog)
        budget.spent = self.clock.now() - start
        granted = budget.remaining()
        row = dict(video_id=session.video_id, frame_id=frame_row['frame_id'],
                   caption_epoch=len(session.fires), source_seconds=frame_row['source_seconds'],
                   manifest_hash=self.manifest_hash, kind='tick', nominal_seconds=budget.nominal,
                   granted_seconds=granted, deadline=deadline, start=start, units=0,
                   foreground_reserve_seconds=self.estimates['foreground_silent'],
                   foreground_reserve_tightened=tightened_foreground)
        if fired:
            stop = 'fire'
        elif last_frame:
            stop = 'last_frame'
        elif fifo.backlog():
            stop = 'backlog'
        else:
            stop = 'no_budget'
            while True:
                budget.spent = self.clock.now() - start
                if self.task is not None and self.task.phase == 'READY':
                    stop = 'ready_waiting_for_fire'
                    break
                if self.task is None:
                    if list(session.backend.loader.grid) not in self.profile['supported_grids']:
                        stop = 'unsupported_grid'
                        break
                    stage = 'prefill'
                    def call():
                        self.task = self._new_task(session)
                        self.started += 1
                        self.task.prefill()
                else:
                    stage, call = self.task.unit()
                estimate = self.estimates[stage]
                before = self.clock.now()
                result = budget.run_unit(estimate, call)
                if result is None:
                    stop = 'prefill_too_long' if stage == 'prefill' and granted > 0 else 'no_budget'
                    break
                _, elapsed = result
                self.task.spent_seconds += elapsed
                self.max_unit_seconds = max(self.max_unit_seconds, elapsed)
                tightened = elapsed > estimate
                self.estimates[stage] = max(estimate, elapsed)
                row['units'] += 1
                self.trace.append(dict(self._job_key(), tick_frame_id=frame_row['frame_id'],
                    kind='unit', stage=stage, start=before, end=self.clock.now(), seconds=elapsed,
                    estimate_seconds=estimate, tightened=tightened, phase=self.task.phase,
                    think_tokens=self.task.think_tokens, plan_tokens=self.task.plan_tokens,
                    cache_mib=self.task.cache_mib, failure_reason=self.task.reason))
                if self.task.phase == 'READY':
                    # Only after the billed publish unit has completed.
                    self.ready_at = self.clock.now()
                    self.ready += 1
                elif self.task.terminal:
                    reason = self.task.reason
                    _, cleanup = self.clock.measure(lambda: self._retire(reason))
                    self.max_unit_seconds = max(self.max_unit_seconds, cleanup)
                    stop = reason
                    break
        row.update(end=self.clock.now(), spent_seconds=self.clock.now() - start, stop_reason=stop,
                   backlog_after=fifo.backlog())
        self.background_seconds += row['spent_seconds']
        if self.task is None and not fired:
            self.last_reason = stop
        self.trace.append(row)
        frame_row.update(background_seconds=row['spent_seconds'], planner_stop_reason=stop,
                         planner_granted_seconds=granted, executor_tick_end=self.clock.now(),
                         backlog_after_background=row['backlog_after'])

    def summary(self):
        from collections import Counter
        return dict(jobs_started=self.started, jobs_ready=self.ready,
                    all_fires=len(self.fire_checks), ready_hits=sum(r['ready_hit'] for r in self.fire_checks),
                    noninitial_fires=sum(not r['first_frame'] for r in self.fire_checks),
                    job_reasons=dict(Counter(r['reason'] for r in self.jobs)),
                    fire_reasons=dict(Counter(r['reason'] for r in self.fire_checks)),
                    tick_reasons=dict(Counter(r['stop_reason'] for r in self.trace if r['kind'] == 'tick')),
                    background_seconds=self.background_seconds, max_unit_seconds=self.max_unit_seconds,
                    job_unit_seconds=sum(r['spent_seconds'] for r in self.jobs),
                    unused_job_unit_seconds=sum(r['spent_seconds'] for r in self.jobs),
                    note='shadow never injects or consumes a plan; READY hits are counterfactual only')
