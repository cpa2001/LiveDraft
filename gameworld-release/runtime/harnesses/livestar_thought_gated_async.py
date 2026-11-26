"""Observe during finite native actions; thought gate can precompute one next turn.

No revision, action replay, partial-output execution, or in-flight HTTP abort.
Action completion independently requests the next turn, without an idle timer.
"""
import asyncio
import copy
from pathlib import Path
import re

from runtime.harnesses.livestar_native import LiveStarNativePolicy
from runtime.realtime_common import ExpiredEvidence


def thinking_indices(tokenizer, ids):
    """Explicit completed native thinking only; opening tag may be in the prompt.

Keep original token positions for teacher forcing. A missing closing tag is
not a completed thought reference. Exclude special/whitespace tokens and stop
before any executable markup (including malformed markup inside thinking).
"""
    decode = lambda tokens: tokenizer.decode(tokens, skip_special_tokens=False,
        clean_up_tokenization_spaces=False)
    text = decode(ids)
    closing = text.find('</think>')
    if closing < 0:
        return []
    opening = text.find('<think>')
    lower = opening + len('<think>') if 0 <= opening < closing else 0
    action = re.search(r'<tool(?:\s+|_)call>|<function[=\s]|\{', text[lower:closing], re.I)
    upper = lower + action.start() if action else closing
    result, previous = [], 0
    special = tokenizer.special_ids
    for i, token in enumerate(ids):
        end = len(decode(ids[:i+1]))
        if previous >= upper:
            break
        if previous >= lower and end <= upper and token not in special and text[previous:end].strip():
            result.append(i)
        previous = end
    return result


class LiveStarThoughtGatedAsyncPolicy(LiveStarNativePolicy):
    def __init__(self, supervisor, client, episode):
        super().__init__(supervisor, client, episode)
        from streaming_gate import StreamingGate
        self.action_gate = StreamingGate(supervisor.observer_config.gate,
            supervisor.engine.tokenizer.word_start_ids, supervisor.engine.tokenizer.special_ids)
        self.latest = None
        self.frame_ready = asyncio.Event()
        self.reference = None
        self.jobs = set()
        self.execution = None

    async def observe(self):
        while self.s.valid(self.episode):
            start = self.s.log.now()
            frame = await self.s.capture('observer')
            if self.s.fresh(frame):
                self.latest = frame
                self.frame_ready.set()
            await asyncio.sleep(max(0, start + self.s.args.action_gate_poll_sec - self.s.log.now()))

    def fork_client(self):
        # get_action writes native memory. Give every candidate its own copy;
        # only the actual first submitted input commits that memory to the actor.
        client = copy.copy(self.client)
        client.memory_store = copy.deepcopy(self.client.memory_store)
        client._observations = []
        client._last_interaction = None
        return client

    def prepare(self, frame, packet):
        client = self.fork_client()
        result_holder = {}

        def send(payload):
            interaction = client._last_interaction
            paths = [str(entry.image_file()) for entry in interaction['memory_entries']
                if entry.type == 'image' and entry.image_file() is not None] + [frame['path']]
            self.frame_index = frame['frame_index']
            result = self.decoder.decide(payload, paths)
            target = self.decoder.target
            indices = thinking_indices(self.s.engine.tokenizer, target['ids']) if target else []
            reference = None
            if indices:
                # Score the original prefix, not concatenated extracted tokens.
                # The action suffix is irrelevant and never sent for gate scoring.
                end = indices[-1] + 1
                reference = dict(request=copy.deepcopy(payload), paths=paths,
                    ids=tuple(target['ids'][:end]), nll=tuple(target['nll'][:end]),
                    indices=indices, frame_index=frame['frame_index'], proposal=packet['proposal'])
            self.s.log.append('draft_decisions', **result['trace'], episode_id=self.episode,
                frame_index=frame['frame_index'], time=self.s.log.now(),
                finish_reason=result['finish_reason'], thinking_indices=indices)
            result_holder.update(reference=reference, result=result)
            return dict(choices=[dict(message=dict(role='assistant', content=result['text']),
                finish_reason=result['finish_reason'])])

        client.send_request = send
        action = client.get_action(Path(frame['path']))
        return dict(action=action, interaction=client.pop_logged_interaction(),
            memory=client.memory_store, **result_holder)

    async def generate(self, reason, frame=None):
        s = self.s
        if not s.valid(self.episode) or s.decisions >= s.args.action_budget:
            return None
        if reason == 'gate' and self.execution.done():
            reason, frame = 'action_end', None
        # Completion uses newly sampled pixels, never a pre-completion frame.
        frame = frame or await s.capture('actor')
        if not s.valid(self.episode):
            return None
        s.decisions += 1
        packet = dict(native_prepared=True, proposal=s.decisions, frame=frame,
            start=s.log.now(), base_action_seq=s.action_seq, trigger=reason,
            committed=False, action=None, interaction=None)
        s.log.append('async_generations', episode_id=self.episode, proposal=packet['proposal'],
            frame_index=frame['frame_index'], start=packet['start'], trigger=reason,
            base_action_seq=packet['base_action_seq'])
        try:
            packet.update(await s.model.submit('actor', self.episode, frame['frame_index'],
                lambda: self.prepare(frame, packet), lambda: s.fresh(frame)))
        except ExpiredEvidence as exc:
            packet['error'] = str(exc)
        finally:
            packet['ready'] = s.log.now()

        def commit(submit):
            if packet['committed']:
                raise RuntimeError('Native candidate committed twice')
            self.client.memory_store = packet['memory']
            packet['committed'] = True
            self.reference = packet['reference']
            ref = self.reference
            if ref:
                idx = ref['indices']
                self.action_gate.arm(packet['proposal'], self.decoder._gate_score(
                    [ref['ids'][i] for i in idx], [ref['nll'][i] for i in idx]))
                s.log.append('action_gate_references', episode_id=self.episode,
                    proposal=packet['proposal'], frame_index=frame['frame_index'], time=submit,
                    token_ids=list(ref['ids']), token_nll=list(ref['nll']), scored_indices=idx)
            s.log.append('async_commits', episode_id=self.episode, proposal=packet['proposal'],
                frame_index=frame['frame_index'], time=submit,
                base_action_seq=packet['base_action_seq'], action_seq=s.action_seq)

        packet['on_submit'] = commit
        return packet

    async def check(self, frame, reference):
        s = self.s
        row = dict(episode_id=self.episode, frame_index=frame['frame_index'], start=s.log.now(),
            reference_proposal=reference['proposal'], reference_frame_index=reference['frame_index'],
            gate_fire=None, allowed=False, reason='expired', gate_k=self.action_gate.config.k,
            gate_theta=self.action_gate.config.theta, scored_indices=reference['indices'])
        def score():
            self.frame_index = frame['frame_index']
            return self.decoder.score(reference['request'], reference['paths'][:-1]+[frame['path']],
                reference['ids'], stage='action_gate')
        try:
            result = await s.model.submit('action_gate', self.episode, frame['frame_index'],
                score, lambda: s.fresh(frame))
            if not s.fresh(frame):
                raise ExpiredEvidence('Thought gate result expired')
            idx = reference['indices']
            decision = self.action_gate.decide(self.decoder._gate_score(
                [reference['ids'][i] for i in idx], [result['nll'][i] for i in idx]))
            row.update(gate_fire=decision.fired, allowed=decision.fired,
                reason='gate' if decision.fired else 'silent', gate_statistic=decision.statistic,
                gate_theta=decision.theta_eff, token_ids=list(reference['ids']),
                reference_nll=list(reference['nll']), current_nll=list(result['nll']))
            return decision.fired
        except ExpiredEvidence:
            return False
        except asyncio.CancelledError:
            row['reason'] = 'action_ended_or_episode_cancelled'
            raise
        finally:
            s.log.append('action_gate_decisions', **row, ready=s.log.now())

    def task(self, coro):
        job = asyncio.create_task(coro)
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        return job

    async def run(self):
        s = self.s
        if s.decisions >= s.args.action_budget:
            if s.valid(self.episode):
                await s.evaluate_once(allow_reset=False)
                s.finish('action_budget')
            return
        observer = s.guard_job(self.observe())
        following = execution = None
        try:
            packet = await self.generate('bootstrap')
            while packet is not None and s.valid(self.episode):
                execution = self.task(s.act(self.client, self.episode, packet['trigger'], generated=packet))
                self.execution = execution
                following = None
                checked = packet['frame']['frame_index']
                while not execution.done() and s.valid(self.episode):
                    self.frame_ready.clear()
                    wake = self.task(self.frame_ready.wait())
                    await asyncio.wait([execution, wake], return_when=asyncio.FIRST_COMPLETED)
                    wake.cancel()
                    await asyncio.gather(wake, return_exceptions=True)
                    if execution.done() or s.decisions >= s.args.action_budget:
                        break
                    frame, reference = self.latest, self.reference
                    if not packet['committed'] or not reference or not frame or frame['frame_index'] <= checked:
                        continue
                    checked = frame['frame_index']
                    check = self.task(self.check(frame, reference))
                    await asyncio.wait([execution, check], return_when=asyncio.FIRST_COMPLETED)
                    if execution.done():
                        check.cancel()  # queued work cancels; running HTTP still owns the model queue
                        await asyncio.gather(check, return_exceptions=True)
                        break
                    if await check:
                        following = self.task(self.generate('gate', self.latest))
                        break  # at most one pending complete action
                await execution  # let native finite input release normally
                if not s.valid(self.episode):
                    break
                packet = await following if following else await self.generate('action_end')
            # Reset may cancel the final reserved generation before act() owns
            # it. The fresh episode still has to terminate the exhausted budget.
            if s.valid(self.episode) and s.decisions >= s.args.action_budget:
                await s.evaluate_once(allow_reset=False)
                s.finish('action_budget')
        finally:
            observer.cancel()
            pending = list(self.jobs | {j for j in (following, execution) if j is not None})
            for job in pending:
                job.cancel()
            await asyncio.gather(observer, *pending, return_exceptions=True)
