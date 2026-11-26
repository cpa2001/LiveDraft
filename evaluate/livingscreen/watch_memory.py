"""STM for the latest watch; older watches have no visual context."""
import copy
from dataclasses import dataclass

from inference.tshm import ShortTermMemory
from .visual_memory import VisualMemoryPolicy, project_images


@dataclass(frozen=True)
class LatestWatchPolicy(VisualMemoryPolicy):
    def protocol(self):
        value = super().protocol()
        value.update(policy='livestar_latest_watch_stm_v1',
            budget_unit='latest watch visual tokens only',
            clips='one clip per watch; previous watch discarded when the next watch starts',
            update='incremental arrivals; original STM compression once per arriving frame; no resurrection',
            scores='last successful prior-prefix gate/rearm PPL; new/unscored frames use 1.0',
            pinned='initial task image; ordinary tool screenshots follow native keep_tool_rounds',
            same_prefix='selection frozen across score/generation/rearm/commit; new scores apply at the next prefix',
            old_watch='one native video omission marker; all text/tool messages preserved',
            pending='captured but unconsumed frames excluded from the committed request view')
        return value

    def select(self, messages, memory, keep_tool_rounds=1):
        tools = [i for i, m in enumerate(messages) if m['role'] == 'tool']
        ordinary_kept = set(tools[-keep_tool_rounds:])
        calls, kept, active = {}, [], None
        for mi, message in enumerate(messages):
            if message['role'] == 'assistant':
                calls.update((c['id'], c) for c in message.get('tool_calls') or [])
            if message['role'] != 'tool':
                continue
            call = calls.get(message.get('tool_call_id'))
            is_watch = call is not None and call['function']['name'] == 'watch'
            images = [pi for pi, p in enumerate(message['content']) if p['type'] == 'image_url']
            if is_watch:
                if memory is not None and message['tool_call_id'] == memory.tool_call_id:
                    if len(images) < memory.frame_count:
                        raise ValueError('watch memory exceeds the captured prefix')
                    active = mi
                    kept.extend([mi, images[fi]] for fi in memory.kept_indices)
            elif mi in ordinary_kept:
                kept.extend([mi, pi] for pi in images)
        return dict(history_message_count=len(messages), kept_images=kept,
                    active_tool_index=None, active_tool_call_id=None,
                    latest_watch_index=active,
                    latest_watch_call_id=memory.tool_call_id if active is not None else None,
                    watch_frame_count=memory.frame_count if active is not None else 0,
                    watch_visual_tokens=memory.stm.token_count() if active is not None else 0)


class WatchFrameMemory:
    """One mutable stream, owned by one watch consumer and then its history."""
    def __init__(self, policy, tool_call_id):
        self.policy, self.tool_call_id = policy, tool_call_id
        self.stm = ShortTermMemory(policy.l_max)
        self.stm.start_clip()
        self.frame_count = 0
        self.updates = []

    @property
    def kept_indices(self):
        return [f.t for c in self.stm.clips for f in c.frames]

    def update(self, frames, scores):
        if len(frames) < self.frame_count:
            raise ValueError('watch memory cannot move backwards')
        if len(frames) == self.frame_count:
            return  # Gate and generation at this prefix must see identical frames.
        for clip in self.stm.clips:
            for frame in clip.frames:
                frame.score = scores.get(str(frame.t), frame.score)
        for index in range(self.frame_count, len(frames)):
            self.stm.add_frame(index, 1.0, self.policy.image_tokens('data:image/png;base64,' + frames[index]))
            self.stm.compress()
        self.frame_count = len(frames)
        self.updates.append(dict(frame_count=self.frame_count, kept_indices=self.kept_indices,
                                 visual_tokens=self.stm.token_count()))


def project_watch_memory(messages, selection):
    """Retain canonical indices/times, but never inject an unconsumed frame."""
    result = copy.deepcopy(messages)
    active = selection['latest_watch_index']
    if active is not None:
        if result[active].get('tool_call_id') != selection['latest_watch_call_id']:
            raise ValueError('latest watch memory crossed a tool boundary')
        parts, frame_index = [], 0
        for part in result[active]['content']:
            if part['type'] == 'image_url':
                frame_index += 1
                if frame_index > selection['watch_frame_count']:
                    continue
            parts.append(part)
        result[active]['content'] = parts
    return project_images(result, selection)
