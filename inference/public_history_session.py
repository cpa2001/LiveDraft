"""Model-visible public history for the OmniStar histories ablation.

Raw clips remain the STM's accounting/pruning source. Only their prompt view
is folded: frames of a revision chain stay ordered, with its latest caption.
This does not implement a different memory budget or a persistent KV cache.
"""

import math

from revise import BIRTH, FireEvent, check_event, is_revise
from streaming_vllm import VLLMArrivalSession


def validate_revision_ratio(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("revision ratio must be finite and in [0, 1]")
    return float(value)


class PublicHistorySession(VLLMArrivalSession):
    def __init__(self, engine, args, config, clock, replay_fires=None,
                 task_prompt=None):
        self.revision_ratio = validate_revision_ratio(args.revision_ratio)
        self.revision_off = getattr(args, "revision_off", False)
        if ((getattr(args, "vllm_spec_decode", "off") != "temporal"
                 and not getattr(args, "history_session", None))
                or replay_fires is not None
                or getattr(args, "cot_mode", "off") != "off"
                or getattr(args, "planner_mode", "off") != "off"):
            raise ValueError("public history requires temporal decoding, no replay or planner")
        self.clip_to_line = {}
        self.last_line_id = -1
        super().__init__(engine, args, config, clock, replay_fires=replay_fires,
                         task_prompt=task_prompt)

    def _arm_reference(self, t, caption, recall=None):
        # The parent has already opened the new clip and recorded generation
        # evidence, but has not yet scored the new caption or recorded its fire.
        clip = self.stm.clips[-1]
        if clip.clip_id in self.clip_to_line:
            raise ValueError("public history clip was already registered")
        if not caption or clip.caption != caption:
            # The inherited _captioned_clips excludes empty captions. Refuse
            # instead of silently resurrecting an overwritten draft's text.
            raise ValueError("public history requires a nonempty current caption")
        evidence = self.current_trace.get("revise_evidence")
        if evidence is None:
            raise ValueError("public history requires revise verification provenance")
        event = FireEvent(self._source_time(t), caption,
                          evidence["reason"], evidence["ratio"])
        check_event(event)
        if (event.reason == BIRTH) != (self.last_line_id < 0):
            raise ValueError("public history must start with exactly one birth")
        revise = (not self.revision_off and self.last_line_id >= 0
                  and is_revise(event, self.revision_ratio))
        if not revise:
            self.last_line_id += 1
        self.clip_to_line[clip.clip_id] = self.last_line_id
        self.current_trace.update(public_line_id=self.last_line_id,
                                  public_revision=revise)
        # Updating here, rather than in _record_fire, makes the birth reference
        # use exactly the same public view as subsequent gate requests.
        return super()._arm_reference(t, caption, recall)

    def _derive_history(self):
        clips = self._captioned_clips()
        raw = super()._derive_history()
        projected = []
        previous_line = None
        for clip, (question, caption) in zip(clips, raw):
            line_id = self.clip_to_line[clip.clip_id]
            if previous_line is not None and line_id < previous_line:
                raise ValueError("public history revision chains are out of order")
            if projected and line_id == previous_line:
                projected[-1] = (projected[-1][0] + question, caption)
            else:
                projected.append((question, caption))
            previous_line = line_id
        return projected
