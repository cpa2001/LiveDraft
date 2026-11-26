"""Gate new native action turns; silent observations never generate or replay input."""
import asyncio
import copy

from runtime.harnesses.livestar_native import LiveStarNativePolicy
from runtime.realtime_common import ExpiredEvidence


class LiveStarActionGatedPolicy(LiveStarNativePolicy):
    def __init__(self, supervisor, client, episode):
        super().__init__(supervisor, client, episode)
        from streaming_gate import StreamingGate
        self.action_gate = StreamingGate(supervisor.observer_config.gate,
            supervisor.engine.tokenizer.word_start_ids, supervisor.engine.tokenizer.special_ids)
        self.reference = None
        self.last_action_completed = None
        self.allowed = False

    def remember(self, frame, interaction):
        """Arm only after executed input, with exact generated token IDs and NLL.

        Freeze the generating request and its history. Later observations replace
        only the last screenshot; skipped frames never enter actor memory.
        """
        target = self.decoder.target
        self.last_action_completed = self.s.log.now()
        self.reference = None
        if target is None:
            return
        paths = [str(entry.image_file()) for entry in interaction['memory_entries']
            if entry.type == 'image' and entry.image_file() is not None] + [frame['path']]
        eos = set(self.s.engine.answer_policy.eos_token_ids)
        n = len(target['ids']) - int(target['ids'][-1] in eos)
        reference = dict(frame=dict(frame), request=copy.deepcopy(interaction['structured_request']),
            paths=paths, ids=tuple(target['ids']), nll=tuple(target['nll']), body_n=n)
        self.action_gate.arm(frame['frame_index'],
            self.decoder._gate_score(reference['ids'][:n], reference['nll'][:n]))
        self.reference = reference
        self.s.log.append('action_gate_references', episode_id=self.episode,
            frame_index=frame['frame_index'], time=self.last_action_completed,
            token_ids=list(reference['ids'][:n]), token_nll=list(reference['nll'][:n]))

    def score_frame(self, frame, reference):
        self.frame_index = frame['frame_index']
        return self.decoder.score(reference['request'], reference['paths'][:-1]+[frame['path']],
            reference['ids'], stage='action_gate')

    async def check(self, frame):
        s = self.s
        self.allowed = False
        row = dict(episode_id=self.episode, frame_index=frame['frame_index'],
            start=s.log.now(), gate_fire=None, allowed=False, reason='expired',
            gate_k=self.action_gate.config.k, gate_theta=self.action_gate.config.theta)
        try:
            if not s.fresh(frame):
                raise ExpiredEvidence('Action gate frame expired before checking')
            reference = self.reference
            if reference is None:
                row.update(allowed=True, reason='bootstrap_or_invalid')
            else:
                idle = s.log.now() - self.last_action_completed
                row.update(reference_frame_index=reference['frame']['frame_index'], idle_seconds=idle)
                if idle >= s.args.action_gate_max_idle_sec:
                    row.update(allowed=True, reason='max_idle')
                else:
                    result = await s.model.submit('action_gate', self.episode, frame['frame_index'],
                        lambda: self.score_frame(frame, reference), lambda: s.fresh(frame))
                    if not s.fresh(frame):
                        raise ExpiredEvidence('Action gate result expired')
                    n = reference['body_n']
                    decision = self.action_gate.decide(
                        self.decoder._gate_score(reference['ids'][:n], result['nll'][:n]))
                    idle = s.log.now() - self.last_action_completed
                    reason = ('gate' if decision.fired else 'max_idle'
                        if idle >= s.args.action_gate_max_idle_sec else 'silent')
                    row.update(allowed=reason != 'silent', reason=reason, gate_fire=decision.fired,
                        gate_statistic=decision.statistic, gate_theta=decision.theta_eff,
                        idle_seconds=idle, token_ids=list(reference['ids'][:n]),
                        reference_nll=list(reference['nll'][:n]), current_nll=list(result['nll'][:n]),
                        scored_indices=[i for i, token in enumerate(reference['ids'][:n])
                            if not self.action_gate.config.exclude_special
                            or token not in self.action_gate.special_ids])
            self.allowed = row['allowed']
            return self.allowed
        except ExpiredEvidence:
            s.drop_frame(frame, 'action_gate_expired')
            return False
        finally:
            s.log.append('action_gate_decisions', **row, ready=s.log.now())

    async def run(self):
        s = self.s
        while s.valid(self.episode):
            started = s.log.now()
            action = await s.act(self.client, self.episode, 'livestar_action_gated_step', gate=self)
            if self.allowed and action is None:
                # Failed/expired actor attempts retry; silence keeps the same reference.
                self.reference = None
                self.decoder.target = None
            if not self.allowed:
                await asyncio.sleep(max(0, started + s.args.action_gate_poll_sec - s.log.now()))
