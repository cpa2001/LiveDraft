"""Sentinel observer with bounded STM after the existing median compression.

Median compression retains every tied score. On static browser frames, scores
can tie exactly and the sole active clip can grow beyond l_max indefinitely.
This adapter applies a deterministic fallback only if ordinary compression is
still over budget; it does not arm, fire, or otherwise override the gate.
"""
from streaming_vllm import VLLMArrivalSession


def enforce_screen_memory_budget(stm, protected_t):
    removed=[]
    minimum=stm.min_frames_per_clip
    while stm.token_count()>stm.l_max:
        candidates=[(clip,frame) for clip in stm.clips if len(clip.frames)>minimum
                    for frame in clip.frames if frame.t!=protected_t]
        if not candidates:
            raise ValueError('Sentinel STM budget cannot retain its minimum frame context')
        # The inherited pruning keeps low-perplexity frames. Preserve that
        # ordering; among exact ties discard the oldest frame first.
        clip,frame=min(candidates,key=lambda item:(-item[1].score,item[1].t))
        clip.frames.remove(frame)
        removed.append(frame)
    return removed


class ScreenSession(VLLMArrivalSession):
    def _frame_marker(self,t):
        return 'Screenshot captured at %.6f s: <image>\n'%self.frame_arrivals[t].sample_time

    def _compress(self):
        super()._compress()
        before=self.stm.token_count()
        removed=enforce_screen_memory_budget(self.stm,self.arrival_watermark)
        if removed:
            self.context.record_compression(0,len(removed))
            self.stats.pruned+=len(removed)
            dropped=[p for f in removed if f.pos_start>=0 for p in range(f.pos_start,f.pos_end)]
            if dropped:self.kv.prune(dropped)
            self.current_trace['stm_budget_guard']=dict(before_tokens=before,
                after_tokens=self.stm.token_count(),removed_frame_ids=[f.t for f in removed],
                policy='highest score first; oldest among ties; preserve current frame if retained')
        self.current_trace['stm_tokens_after']=self.stm.token_count()
        self.current_trace['stm_frames_after']=sum(len(c.frames) for c in self.stm.clips)
