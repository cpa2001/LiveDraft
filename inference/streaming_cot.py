"""Budget-forced CoT transfer: partial thinking is usable without JSON planning.

User-directed protocol, 2026-09-05. A tick pause retains request state; reaching
its cumulative token cap freezes text. At fire, a current-epoch, unexpired text
prefix can be forcibly closed and re-prefilled after the latest visual evidence.
"""
from streaming_planner import PlannerTask, PlannerSnapshot, PlannerCoordinator
from streaming_config import DEFAULT_COT_THINK_TOKENS

COT_PROMPT = (
    'Keep your private thinking to exactly one short sentence, which directly describe and predict short future.'
)


class ThinkingTask(PlannerTask):
    def __init__(self, model, snapshot, think_cap=DEFAULT_COT_THINK_TOKENS, cache_limit_mib=1024, max_context_tokens=None):
        super().__init__(model, snapshot, think_cap, 0, cache_limit_mib, max_context_tokens)

    def decode_one(self):
        from backends import qwen3vl_kv as kv
        if self.phase != 'THINK':
            raise RuntimeError('CoT decoder is not active')
        scores = self.policy.logits_processor(self.state.input_ids, self.state.next_logits.float().clone())
        token = int(scores.argmax(-1))
        self.unit_counts['decode'] += 1
        self.think_tokens += 1
        if token == self.model.tokenizer.convert_tokens_to_ids('</think>'):
            self.phase, self.reason = 'READY', 'natural_think_close'
        elif token in set(self.model.answer_policy.eos_token_ids) | set(self.model.answer_policy.suppressed_token_ids):
            self.phase, self.reason = 'FAILED', 'invalid_thinking_control'
        else:
            self.think_ids.append(token)
            if self.think_tokens >= self.think_cap:
                self.phase, self.reason = 'READY', 'forced_token_cap'
        if self.phase == 'THINK':
            self.state = kv.advance_text_decode(self.model, self.state, token)
            self.cache_mib = sum(t.numel() * t.element_size() for layer in self.state.past_key_values for t in layer) / 1024 ** 2
            if self.cache_mib > self.cache_limit_mib:
                self.cancel('memory_pressure')
        else:
            # A frozen CoT is text, no need to retain its decoder KV.
            self.state = self.policy = None


class ThoughtCoordinator(PlannerCoordinator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.current_thought = ()

    def _new_task(self, session):
        snapshot = PlannerSnapshot.from_session(session, self.manifest_hash, COT_PROMPT)
        return ThinkingTask(self.model, snapshot, self.config.think_max_new_tokens,
                            self.config.planner_cache_limit_mib, self.profile['max_context_tokens'])

    def before_fire(self, session, t):
        # Called inside the foreground's measured unit; no new thinking token,
        # no waiting for natural closure, no future frame or schedule lookup.
        start = self.clock.now()
        self.current_thought = ()
        source = session._source_time(t)
        invalid = self._invalid_reason(source, len(session.fires))
        if invalid:
            self._retire(invalid)
        usable = bool(self.task is not None and self.task.think_ids)
        reason = ('cot_available' if usable else
                  'no_thinking_token' if self.task is not None else self.last_reason)
        row = dict(video_id=session.video_id, frame_id=session.frame_arrivals[t].frame_id,
            caption_epoch=len(session.fires), source_seconds=source, first_frame=(t == 0),
            ready_hit=usable, reason=reason, check_time=self.clock.now(), task_kind='cot',
            consumed=False, closure=None)
        if self.task is not None:
            task = self.task
            closure = task.reason or 'forced_at_fire'
            row.update(snapshot_id=task.snapshot.snapshot_id, think_tokens=task.think_tokens,
                       cot_body_tokens=len(task.think_ids), plan_tokens=0,
                       observed_until=task.snapshot.observed_until,
                       snapshot_source_seconds=task.snapshot.source_seconds,
                       closure=closure, forced_close=(closure != 'natural_think_close'))
            if usable and self.config.cot_mode == 'consume':
                self.current_thought = tuple(task.think_ids)
                row['consumed'] = True
                self._retire('cot_consumed')
            else:
                self._retire('shadow_hit' if usable else 'epoch_changed')
        row['check_cleanup_seconds'] = self.clock.now() - start
        self.fire_checks.append(row)
        return row

    def summary(self):
        from collections import Counter
        summary = super().summary()
        summary.update(task_kind='cot', cot_mode=self.config.cot_mode,
            cot_available_fires=sum(r['ready_hit'] for r in self.fire_checks),
            cot_consumed_fires=sum(r['consumed'] for r in self.fire_checks),
            closure_reasons=dict(Counter(r['closure'] for r in self.fire_checks if r['ready_hit'])),
            unused_job_unit_seconds=sum(r['spent_seconds'] for r in self.jobs if not r['used']),
            note='partial CoT availability includes forced closure; it is not natural plan completion')
        return summary
