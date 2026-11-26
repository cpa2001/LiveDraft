"""Game prompt adapter for LiveStar's original clip STM, without native-history mixing."""
import copy
import hashlib
import json
import math
from pathlib import Path

from tshm import ShortTermMemory


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class GameSTM:
    log_name = 'ours_stm'
    trace_key = 'stm'

    def __init__(self, system_prompt, token_budget, *, chronological_actions=False):
        if token_budget <= 0:
            raise ValueError('STM token budget must be positive')
        self.system_prompt = system_prompt
        self.stm = ShortTermMemory(token_budget)
        self.frames = {}
        self.active_ids = ()
        self.chronological_actions = chronological_actions
        self.action_birth_frames = {}

    def _remember(self, frame, engine, score):
        index = frame['frame_index']
        self.frames[index] = dict(frame)
        loaded = engine.load_frame(Path(frame['path']))
        # Qwen image_grid_thw is pre-merge. Count actual visual tokens per image.
        from backends.qwen3vl_frames import MERGE_SIZE
        tokens = math.prod(loaded.grid) // MERGE_SIZE**2
        self.stm.add_frame(index, float(score), int(tokens))

    def stage(self, frame, text, ids, engine):
        """Build a private birth context; only actual input submission installs it."""
        staged = copy.deepcopy(self)
        if staged.stm.clips:
            old = staged.stm.clips[-1]
            staged.stm.finalize_clip(old.caption, len(staged.active_ids))
        staged.stm.start_clip()
        staged._remember(frame, engine, 0)
        staged.stm.clips[-1].caption = text
        staged.action_birth_frames[staged.stm.clips[-1].clip_id] = frame['frame_index']
        staged.active_ids = tuple(ids)
        return staged

    def arm_birth(self, ppl):
        self.stm.clips[-1].frames[0].score = float(ppl)

    def silent(self, frame, engine, ppl):
        self._remember(frame, engine, ppl)
        self.compress()

    def compress(self):
        self.stm.compress()  # Original pruning/eviction, including its tie behavior.
        kept = {f.t for clip in self.stm.clips for f in clip.frames}
        self.frames = {k: v for k, v in self.frames.items() if k in kept}
        kept_clips = {clip.clip_id for clip in self.stm.clips}
        self.action_birth_frames = {k: v for k, v in self.action_birth_frames.items() if k in kept_clips}

    def payload(self, frame):
        paths = []
        def content(frames):
            result = []
            for evidence in frames:
                paths.append(str(evidence['path']))
                result.extend([
                    dict(type='text', text=f"Frame at {evidence['capture_end_mono']:.6f} s: "),
                    dict(type='image_url', image_url=dict(url='<image_placeholder>'))])
            return result
        messages = [dict(role='system', content=self.system_prompt)]
        for clip in self.stm.clips:
            evidence = [self.frames[f.t] for f in clip.frames]
            if self.chronological_actions and clip.caption:
                birth = self.action_birth_frames[clip.clip_id]
                before = [f for f in evidence if f['frame_index'] <= birth]
                after = [f for f in evidence if f['frame_index'] > birth]
                # Pruning may remove the birth image. Never move later images
                # before the already-executed action to fill that missing turn.
                messages.append(dict(role='user', content=content(before) if before else
                    [dict(type='text', text='The earlier screenshot for this action was pruned from memory.')]))
                messages.append(dict(role='assistant', content=clip.caption))
                if after:
                    messages.append(dict(role='user', content=content(after)))
            else:
                messages.append(dict(role='user', content=content(evidence)))
                if clip.caption:
                    messages.append(dict(role='assistant', content=clip.caption))
        messages.append(dict(role='user', content=content([frame])))
        if len(paths) > 32:
            raise ValueError('Original STM exceeds the 32-image service limit; refusing hidden extra pruning')
        return dict(messages=messages, chat_template_kwargs=dict(enable_thinking=False)), paths

    def trace(self):
        return dict(token_budget=self.stm.l_max, accounted_tokens=self.stm.token_count(),
            **(dict(history_order='chronological_actions') if self.chronological_actions else {}),
            clips=[dict(clip_id=c.clip_id, frames=[f.t for f in c.frames],
                frame_tokens=[f.n_tokens for f in c.frames], scores=[f.score for f in c.frames],
                caption=c.caption, caption_tokens=c.caption_tokens,
                **(dict(action_birth_frame=self.action_birth_frames.get(c.clip_id))
                   if self.chronological_actions else {})) for c in self.stm.clips])
