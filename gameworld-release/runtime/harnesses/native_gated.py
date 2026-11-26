"""Native serial actions with a top-k gate on the previous native response."""
from __future__ import annotations

import copy
from pathlib import Path

from runtime.realtime_common import ExpiredEvidence


def prepare_response_score(engine, request, image_paths, current_frame, response_ids):
    """Freeze the last native request; replace only its current screenshot.

    The actor request itself is never rebuilt or changed here. Its sanitized
    messages preserve image positions; the original memory paths supply pixels.
    Exact response token ids are reused for both reference and later scoring.
    """
    from backends.qwen3vl_frames import MERGE_SIZE
    from backends.qwen3vl_prompt import expand_image_pads
    from backends.qwen3vl_vllm import EnginePrompt

    if not image_paths or not response_ids:
        raise ValueError("Native gate requires a screenshot and a response")
    frames = tuple(engine.load_frame(Path(path)) for path in image_paths[:-1]) + (current_frame,)
    text = engine.processor.apply_chat_template(request['messages'], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    raw = tuple(engine.tokenizer(text).input_ids)
    expanded = expand_image_pads(text, [f.grid for f in frames], MERGE_SIZE)
    expected = tuple(engine.tokenizer(expanded).input_ids)
    labels = tuple(response_ids)
    if len(expected) + len(labels) >= engine.max_model_len:
        raise ValueError("Native gate score exceeds the engine context limit")
    return EnginePrompt(raw + labels, expected + labels, frames,
        (len(expected), len(expected) + len(labels)), (len(raw), len(raw) + len(labels)))


class NativeGatedPolicy:
    """One serial loop; silent gates submit no input and do not change memory."""

    def __init__(self, supervisor, client, episode):
        from streaming_gate import StreamingGate
        self.s, self.client, self.episode = supervisor, client, episode
        self.gate = StreamingGate(supervisor.observer_config.gate,
            supervisor.engine.tokenizer.word_start_ids, supervisor.engine.tokenizer.special_ids)
        self.reference = None
        self.pending = None

    def remember(self, frame, interaction):
        response = interaction['structured_response']
        text = self.client._extract_message_text(self.client._require_choice_message(response, 'Qwen'))
        labels = tuple(self.s.engine.tokenizer(text).input_ids)
        if not labels:
            raise ValueError("Executed native action has an empty response")
        paths = [str(entry.image_file()) for entry in interaction['memory_entries']
                 if entry.type == 'image' and entry.image_file() is not None]
        paths.append(frame['path'])
        self.pending = dict(frame=dict(frame), request=copy.deepcopy(interaction['structured_request']),
            image_paths=paths, response_ids=labels, response_text=text)

    def score(self, frame, reference, stage):
        from streaming_gate import ScoreResult
        s = self.s
        if not s.valid(self.episode):
            raise ExpiredEvidence("Native gate belongs to an expired episode")
        image = s.engine.load_frame(frame['path'], frame['sha256'])
        prompt = prepare_response_score(s.engine, reference['request'],
            reference['image_paths'], image, reference['response_ids'])
        if not s.valid(self.episode) or (stage == 'gate' and not s.fresh(frame)):
            raise ExpiredEvidence("Native gate request expired before scoring")
        start, before, error = s.log.now(), len(s.engine.calls), None
        s.log.append('request_starts', role='native_gate', stage=stage,
            episode_id=self.episode, frame_index=frame['frame_index'], start=start)
        try:
            result = s.engine.score(prompt)
            if tuple(result['token_ids']) != reference['response_ids']:
                raise ValueError("Native gate response token identity changed")
            return ScoreResult(result['ppl'], tuple(result['token_ids']), tuple(result['token_nll']))
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            costs = s.engine.calls[before:] or [dict(prompt_tokens=None, output_tokens=None)]
            for cost in costs:
                s.log.append('calls', **{**cost, 'role':'native_gate', 'stage':stage,
                    'episode_id':self.episode, 'frame_index':frame['frame_index'],
                    'start':start, 'ready':s.log.now(), 'seconds':cost.get('seconds', s.log.now()-start),
                    'discarded_after_return':not s.valid(self.episode), 'error':error})

    async def check(self, frame):
        s = self.s
        row = dict(frame, foreground_start=s.log.now(), gate_target='last_native_response')
        try:
            if self.reference is None:
                row.update(fire=True, reason='no_valid_reference')
                return True
            reference = self.reference
            score = await s.model.submit('native_gate', self.episode, frame['frame_index'],
                lambda: self.score(frame, reference, 'gate'), lambda: s.fresh(frame))
            if not s.fresh(frame):
                raise ExpiredEvidence("Native gate result expired")
            decision = self.gate.decide(score)
            row.update(fire=decision.fired, natural_gate_fire=decision.fired,
                gate_statistic=decision.statistic, gate_theta=decision.theta_eff,
                gate_ppl=decision.ppl, reference_frame_index=reference['frame']['frame_index'])
            if decision.fired:
                # An invalid native response must retry normally, rather than
                # leaving the actor silenced by an older valid response.
                self.reference = None
            return decision.fired
        except ExpiredEvidence:
            s.drop_frame(frame, 'native_gate_expired')
            row.update(fire=False, reason='expired')
            return False
        finally:
            s.log.append('frame_trace', **{**row, 'foreground_end':s.log.now()})

    async def rearm(self):
        s, reference = self.s, self.pending
        self.pending = None
        if reference is None or not s.valid(self.episode):
            return
        frame = reference['frame']
        try:
            score = await s.model.submit('native_gate', self.episode, frame['frame_index'],
                lambda: self.score(frame, reference, 'rearm'), lambda: s.valid(self.episode))
        except ExpiredEvidence:
            return
        if s.valid(self.episode):
            self.gate.arm(frame['frame_index'], score)
            self.reference = reference
            s.log.append('gate_references', episode_id=self.episode,
                frame_index=frame['frame_index'], time=s.log.now(), response=reference['response_text'],
                token_ids=list(reference['response_ids']))

    async def run(self):
        while self.s.valid(self.episode):
            await self.s.act(self.client, self.episode, 'native_gated_step', gate=self)
            await self.rearm()
