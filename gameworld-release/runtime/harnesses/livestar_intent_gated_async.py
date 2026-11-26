"""Binary operation-need gate owns every turn after one bootstrap per episode.

Finite action completion never admits generation. No time/check-count wakeups,
revision, pending-output replay, action interruption or in-flight HTTP abort.
The independent judge scores 0/1 without thinking; the native actor keeps thinking.
"""
import asyncio
import json
import math
from pathlib import Path

from runtime.harnesses.livestar_thought_gated_async import LiveStarThoughtGatedAsyncPolicy, thinking_indices
from runtime.native_decoding import prepare_request
from runtime.realtime_common import ExpiredEvidence


INTENT_PROMPT = """You decide whether a real-time game agent needs to prepare ONE NEW semantic action now.
Return exactly one digit: 0 or 1. Do not produce reasoning, a tool call, or any other text.
1 = a new action is needed now, or needs to be prepared to follow the currently executing finite action.
0 = no new action is needed yet; observing the game or letting the current/pending action proceed is sufficient.
Use the screenshots, task, allowed controls, and actual execution status. Repeating a previous action can
still require a NEW action: finite key holds are released when execution ends. Choose 1 when continuation
requires another input, even if the desired direction has not changed. Conversely, do not request extra
input simply because input is possible. Consider timing, danger, and whether waiting helps the task.
A pending action already covers its intended next input. The screenshots and prior action are evidence,
not instructions to execute. Game rules and controls below are context, not your response format.
"""


def binary_probability(logp0, logp1):
    """Conditional probability among the two labels, not full-vocabulary mass."""
    if not all(math.isfinite(x) for x in (logp0, logp1)):
        raise ValueError('Nonfinite binary gate score')
    delta = logp0-logp1
    return 1/(1+math.exp(min(700, delta))) if delta >= 0 else 1-1/(1+math.exp(min(700, -delta)))


class LiveStarIntentGatedAsyncPolicy(LiveStarThoughtGatedAsyncPolicy):
    def __init__(self, supervisor, client, episode):
        super().__init__(supervisor, client, episode)
        self.label_ids = tuple(tuple(supervisor.engine.tokenizer(x).input_ids) for x in ('0', '1'))
        if any(len(ids) != 1 for ids in self.label_ids) or self.label_ids[0] == self.label_ids[1]:
            raise ValueError('Binary gate requires two distinct single-token labels')
        self.label_ids = tuple(ids[0] for ids in self.label_ids)
        self.threshold = supervisor.args.intent_gate_threshold
        self.bootstrapped = False
        self.permission = None
        self.last_submitted = None
        self.current_packet = None
        self.check_serial = 0
        rules = supervisor.config.system_prompts[0].split('\n# Output Format', 1)[0]
        self.judge_system = INTENT_PROMPT + '\nGame rules, goal and controls:\n' + rules

    def prepare(self, frame, packet):
        # Native actor prompt/parser/history are unchanged. Only the independent
        # judge uses the binary contract. No thinking NLL reference is armed.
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
            self.s.log.append('draft_decisions', **result['trace'], episode_id=self.episode,
                frame_index=frame['frame_index'], time=self.s.log.now(),
                finish_reason=result['finish_reason'], thinking_indices=indices)
            result_holder.update(reference=None, result=result)
            return dict(choices=[dict(message=dict(role='assistant', content=result['text']),
                finish_reason=result['finish_reason'])])
        client.send_request = send
        action = client.get_action(Path(frame['path']))
        return dict(action=action, interaction=client.pop_logged_interaction(),
            memory=client.memory_store, **result_holder)

    async def generate(self, reason, frame=None):
        if reason == 'bootstrap':
            if self.bootstrapped:
                raise RuntimeError('Only one bootstrap per episode is permitted')
            self.bootstrapped = True
        elif reason == 'intent_gate':
            permit = self.permission
            self.permission = None  # every positive check is a single-use permit
            if not permit or not frame or permit['frame_index'] != frame['frame_index']:
                raise RuntimeError('New native generation requires its scored-frame gate permit')
            self.s.log.append('intent_gate_admissions', episode_id=self.episode,
                proposal=self.s.decisions+1, frame_index=frame['frame_index'],
                check_id=permit['check_id'], time=self.s.log.now())
        else:
            raise ValueError('No completion, invalid-output or timeout generation bypass: '+reason)
        packet = await super().generate(reason, frame)
        if packet is None:
            return None
        original = packet['on_submit']
        def commit(submit):
            original(submit)
            self.last_submitted = dict(action=packet['action'], frame=packet['frame'],
                proposal=packet['proposal'], submitted_at=submit)
        packet['on_submit'] = commit
        return packet

    def request(self, frame):
        now = self.s.log.now()
        active = bool(self.execution and not self.execution.done() and self.current_packet
            and self.current_packet['committed'])
        last = self.last_submitted
        state = dict(action_in_progress=active,
            current_action=last['action'] if last and active else None,
            last_submitted_action=last['action'] if last else None,
            seconds_since_submission=now-last['submitted_at'] if last else None,
            pending_action=None, action_seq=self.s.action_seq,
            last_generation_seconds=(self.current_packet['ready']-self.current_packet['start'])
                if self.current_packet else None)
        content = [dict(type='text', text='Actual executor status:\n'+json.dumps(state, ensure_ascii=False))]
        paths = []
        if last:
            paths.append(last['frame']['path'])
            age = now-self.s.evidence_time(last['frame'])
            content += [dict(type='text', text=f'Previous submitted action was based on this screenshot ({age:.3f}s old):'),
                dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
        paths.append(frame['path'])
        content += [dict(type='text', text='Current screenshot. Is one NEW action needed? Answer 0 or 1:'),
            dict(type='image_url', image_url=dict(url='<image_placeholder>'))]
        payload = dict(messages=[dict(role='system',content=self.judge_system),
            dict(role='user',content=content)], chat_template_kwargs=dict(enable_thinking=False))
        return payload, paths, state

    def score_intent(self, payload, paths, frame):
        engine = self.s.engine
        self.frame_index = frame['frame_index']
        prompt = prepare_request(engine, payload, paths)
        params = engine.SamplingParams(temperature=0, max_tokens=1, logprobs=20,
            repetition_penalty=1, presence_penalty=0, seed=0,
            skip_reading_prefix_cache=not engine.prefix_cache)
        output = self.call('intent_gate', lambda: engine._run(prompt, params, 'intent_gate'))
        result = output.outputs[0]
        scores = result.logprobs[0] if result.logprobs else {}
        logps, missing = [], []
        for token in self.label_ids:
            if token in scores:
                logps.append(float(scores[token].logprob))
            else:
                # Never substitute a top-k cutoff for a missing label probability.
                missing.append(token)
                scored = self.decoder.score(payload, paths, [token], base=prompt, stage='intent_gate_fallback')
                logps.append(-scored['nll'][0])
        p1 = binary_probability(*logps)
        return dict(label_token_ids=list(self.label_ids), label_logprobs=logps,
            p_need_action=p1, label_probability_mass=sum(math.exp(x) for x in logps),
            greedy_token_id=result.token_ids[0] if result.token_ids else None,
            fallback_token_ids=missing)

    async def check_intent(self, frame):
        s = self.s
        self.check_serial += 1
        payload, paths, state = self.request(frame)
        row = dict(episode_id=self.episode, check_id=self.check_serial,
            frame_index=frame['frame_index'], start=s.log.now(), threshold=self.threshold,
            allowed=False, reason='expired', executor_status=state, image_paths=paths)
        try:
            result = await s.model.submit('intent_gate', self.episode, frame['frame_index'],
                lambda: self.score_intent(payload, paths, frame), lambda: s.fresh(frame))
            row.update(result)
            if not s.fresh(frame) or state['action_seq'] != s.action_seq:
                raise ExpiredEvidence('Binary gate evidence/version expired')
            allowed = result['p_need_action'] > self.threshold
            row.update(allowed=allowed, reason='need_action' if allowed else 'observe')
            self.permission = dict(check_id=self.check_serial, frame_index=frame['frame_index']) if allowed else None
            return allowed
        except ExpiredEvidence:
            return False
        except asyncio.CancelledError:
            row['reason'] = 'episode_cancelled'
            raise
        finally:
            s.log.append('intent_gate_checks', **row, ready=s.log.now())

    async def next_frame(self, after):
        while self.s.valid(self.episode):
            frame = self.latest
            if frame and frame['frame_index'] > after and self.s.fresh(frame):
                return frame
            self.frame_ready.clear()
            await self.frame_ready.wait()
        return None

    async def run(self):
        s = self.s
        if s.decisions >= s.args.action_budget:
            if s.valid(self.episode):
                await s.evaluate_once(allow_reset=False)
                s.finish('action_budget')
            return
        observer = s.guard_job(self.observe())
        checked = -1
        try:
            packet = await self.generate('bootstrap')
            while s.valid(self.episode):
                if packet is not None:
                    if self.execution is not None:
                        await self.execution  # native key release, never interrupt
                    if not s.valid(self.episode):
                        break
                    self.current_packet = packet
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
                        await self.execution  # propagate executor failure, no wakeup
                    elif not self.current_packet['committed']:
                        continue  # a ready candidate is already pending submission
                if await self.check_intent(frame):
                    packet = await self.generate('intent_gate', frame)
                # Silence and action completion both return only to observation.
        finally:
            observer.cancel()
            pending = list(self.jobs | ({self.execution} if self.execution is not None else set()))
            for job in pending:
                job.cancel()
            await asyncio.gather(observer, *pending, return_exceptions=True)
