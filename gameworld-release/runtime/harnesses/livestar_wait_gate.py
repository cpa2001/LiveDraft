"""Teacher-force wait; compare against the last actually executed wait's score."""
import asyncio

from runtime.harnesses.livestar_ours_game import LiveStarOursGamePolicy
from runtime.harnesses.livestar_intent_gated_async import LiveStarIntentGatedAsyncPolicy
from runtime.livestar_game_requests import response_score
from runtime.livestar_wait_reference import INITIAL_WAIT_NLL, WAIT_OUTPUT, native_wait_output
from runtime.realtime_common import ExpiredEvidence


class LiveStarWaitGatePolicy(LiveStarOursGamePolicy):
    next_frame = LiveStarIntentGatedAsyncPolicy.next_frame

    def __init__(self, supervisor, client, episode):
        super().__init__(supervisor, client, episode)
        if self.memory_mode == 'clip_stm':
            self.context.chronological_actions = True
        self.reference_mode = getattr(supervisor.args, 'wait_reference_mode', 'last_executed_wait')
        if self.reference_mode not in {'last_executed_wait', 'full_wait_self_check'}:
            raise ValueError('Unknown executed-wait reference mode')
        self.observation_mode = getattr(supervisor.args, 'wait_observation_mode', 'async')
        if self.observation_mode not in {'async', 'action_complete'}:
            raise ValueError('Unknown wait-gate observation mode')
        if supervisor.agent.semantic_controls_map.get('wait', {}).get('action') != 'wait':
            raise ValueError('Wait gate requires the registered native wait action')
        self.wait_output = native_wait_output(supervisor.args.config.split('+')[-1])
        self.wait_ids = tuple(supervisor.engine.tokenizer.encode(self.wait_output, add_special_tokens=False))
        if supervisor.engine.tokenizer.decode(self.wait_ids, skip_special_tokens=False,
                clean_up_tokenization_spaces=False) != self.wait_output:
            raise ValueError('Native wait token round trip failed')
        ref, score = self.arrival_reference(dict(frame_index=-1),
            [INITIAL_WAIT_NLL]*len(self.wait_ids), 0, None)
        ref['reference_kind'] = 'initial_floor'
        self.reference = ref
        self.action_gate.arm(0, score)
        supervisor.log.append('action_gate_references', episode_id=episode, proposal=0,
            frame_index=-1, time=supervisor.log.now(), self_check=False,
            initialization_only=True, reference_kind='initial_floor', source_check_id=None,
            token_ids=list(ref['ids']), token_nll=list(ref['nll']), scored_indices=ref['indices'],
            generation_context_sha256=None, score_context_sha256=None)

    def arrival_reference(self, frame, nll, proposal, context_hash, check_id=None):
        armed = response_score(self.wait_ids, nll)
        indices = [i for i, token in enumerate(self.wait_ids)
            if token not in self.s.engine.tokenizer.special_ids]
        if not indices:
            raise ValueError('Wait reference has no scorable tokens')
        return dict(ids=self.wait_ids, nll=tuple(nll), indices=indices,
            proposal=proposal, frame_index=frame['frame_index'], self_check=False,
            reference_kind='arrival_score', source_check_id=check_id,
            generation_context_sha256=context_hash, score_context_sha256=context_hash), armed

    def prepare_packet_reference(self, context, frame, body, text, packet):
        evidence = packet['gate_evidence']
        if self.reference_mode == 'full_wait_self_check':
            if packet['action'].get('tool_name') != 'wait':
                # Non-wait actions still enter STM, but cannot replace the last
                # executed wait. Its arriving-frame score supplies the birth PPL.
                return None, response_score(self.reference['ids'], evidence['nll'])
            # Original LiveStar arming: actual complete output in history, birth
            # image repeated as the question, exact generated tokens as labels.
            ref, score = super().prepare_packet_reference(context, frame, body, text, packet)
            ref.update(reference_kind='full_wait_self_check',
                source_check_id=evidence['check_id'],
                score_context_sha256=ref['self_check_context_sha256'])
            return ref, score
        ref, score = self.arrival_reference(frame, evidence['nll'], packet['proposal'],
            packet['context_sha256'], evidence['check_id'])
        # Only a model-issued canonical wait can stage a replacement. Installation
        # still happens in on_submit, after semantic/executor validation succeeds.
        return (ref if packet['action'].get('tool_name') == 'wait' else None), score

    async def propose(self, trigger, frame=None):
        if trigger != 'nll_gate':
            raise ValueError('Wait gate permits no bootstrap, completion, or retry generation')
        return await super().propose(trigger, frame)

    def follows_submission(self, frame, packet):
        # The supervisor reserves action_seq before waiting for the browser lock.
        # It is not proof that the screenshot follows an actual input callback.
        return (frame['action_seq'] == self.s.action_seq and
            frame['capture_start_mono'] >= packet['submitted_at'])

    async def run(self):
        if self.observation_mode == 'action_complete':
            await self.run_after_action()
            return
        await self.run_async()

    async def run_after_action(self):
        """Own capture, gate and execution in one coroutine, including key release.

        No observer task is started: waiting only before generation would still
        allow background screenshots to hold the browser lock during key-up.
        Completion permits a fresh observation, never an unscored generation.
        """
        s = self.s
        while s.valid(self.episode):
            if s.decisions >= s.args.action_budget:
                await s.evaluate_once(allow_reset=False)
                if s.valid(self.episode):
                    s.finish('action_budget')
                break
            started = s.log.now()
            frame = await s.capture('actor')
            if not s.valid(self.episode):
                break
            if not s.fresh(frame):
                s.drop_frame(frame, 'post_action_capture_expired')
                continue
            packet = await self.propose('nll_gate', frame)
            if not s.valid(self.episode):
                break
            if packet is not None:
                # Await the executor's cancellation-safe release too. Reset and
                # stop cancel this coroutine; they cannot leave an observer or
                # a pending candidate alive to act on the previous episode.
                await s.act(self.client, self.episode, 'nll_gate', generated=packet)
            else:
                await asyncio.sleep(max(0, started + s.args.action_gate_poll_sec - s.log.now()))

    async def run_async(self):
        s = self.s
        observer = s.guard_job(self.observe())
        checked = -1
        packet = None
        try:
            while s.valid(self.episode):
                if packet is not None:
                    if self.execution is not None:
                        await self.execution
                    if not s.valid(self.episode):
                        break
                    current = packet
                    self.execution = self.task(s.act(self.client, self.episode,
                        packet['trigger'], generated=packet))
                    packet = None
                if s.decisions >= s.args.action_budget:
                    if self.execution is not None:
                        await self.execution
                    if s.valid(self.episode):
                        await s.evaluate_once(allow_reset=False)
                        s.finish('action_budget')
                    break
                frame = await self.next_frame(checked)
                if frame is None:
                    break
                checked = frame['frame_index']
                if self.execution is not None:
                    if self.execution.done():
                        await self.execution
                    elif not current['committed']:
                        continue
                    # Do not use pre-submission screenshots to judge whether the
                    # action already being executed needs a following input.
                    if current['committed'] and not self.follows_submission(frame, current):
                        continue
                packet = await self.propose('nll_gate', frame)
                # Completion, invalid outputs and silence only return to the gate.
        except ExpiredEvidence:
            if s.valid(self.episode):
                raise
        finally:
            observer.cancel()
            pending = list(self.jobs)
            for job in pending:
                job.cancel()
            await asyncio.gather(observer, *pending, return_exceptions=True)
