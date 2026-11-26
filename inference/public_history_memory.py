"""Public-caption accounting with the original raw-clip memory structure.

The completed raw-accounting ablation remains in public_history_session.py.
This variant removes only overwritten captions from the STM's charge; frame
costs, caption-finalization timing, Peak-End pruning and FIFO eviction remain
those of ShortTermMemory. This is not a full serialized-prompt token counter.
"""

from public_history_session import PublicHistorySession
from tshm import ShortTermMemory


class PublicCaptionMemory(ShortTermMemory):
    """Charge all retained frames and the latest caption of each public line.

    Recompute from retained clips so every inherited compress() iteration sees
    the current cost, including partial or complete revision-chain eviction.
    Never mutate caption_tokens: those counts remain raw provenance.
    """

    def __init__(self, l_max, clip_to_line, min_frames_per_clip=1):
        super().__init__(l_max, min_frames_per_clip=min_frames_per_clip)
        self.clip_to_line = clip_to_line

    def token_count(self):
        frame_tokens = 0
        latest_caption_tokens = {}
        for clip in self.clips:
            frame_tokens += sum(frame.n_tokens for frame in clip.frames)
            if not clip.caption:
                # A newly opened clip has frames before its first generation.
                continue
            try:
                line_id = self.clip_to_line[clip.clip_id]
            except KeyError as exc:
                raise ValueError("captioned clip has no public line mapping") from exc
            latest_caption_tokens[line_id] = clip.caption_tokens
        return frame_tokens + sum(latest_caption_tokens.values())


class PublicBudgetHistorySession(PublicHistorySession):
    """Use the existing public prompt projection with public-caption charges."""

    def __init__(self, engine, args, config, clock, replay_fires=None,
                 task_prompt=None):
        if config.memory.retrieval_enabled:
            raise ValueError("public-caption accounting requires --no-retrieval")
        super().__init__(engine, args, config, clock, replay_fires=replay_fires,
                         task_prompt=task_prompt)
        # The parent constructor has not processed any frames. Replace its
        # empty memory before streaming starts; share the live revision map.
        if self.stm.clips:
            raise RuntimeError("public-caption memory must be installed before streaming")
        self.stm = PublicCaptionMemory(
            self.stm.l_max, self.clip_to_line,
            min_frames_per_clip=self.stm.min_frames_per_clip)
