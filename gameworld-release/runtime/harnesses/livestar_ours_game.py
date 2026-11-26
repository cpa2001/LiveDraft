"""LiveStar Top1/self-check/clip STM with explicit finite-action completion renewal."""
from agents.harness import response_adapter
from runtime import history_policy, model_capabilities, decision_lifecycle

import asyncio
import copy
import math
from pathlib import Path

from runtime.harnesses.livestar_thought_gated_async import LiveStarThoughtGatedAsyncPolicy
from runtime.livestar_game_context import GameSTM, digest
from runtime.livestar_game_requests import gated_action, response_score
from runtime.native_decoding import prepare_request
from runtime.native_recent_history import NativeRecentHistory, native_history_update
from runtime.realtime_actor import generate_native_action
from runtime.realtime_common import ExpiredEvidence


class LiveStarOursGamePolicy(LiveStarThoughtGatedAsyncPolicy):
    def __init__(self, supervisor, client, episode):
        super().__init__(supervisor, client, episode)
        cfg = self.action_gate.config
        if cfg.k != 1 or not cfg.exclude_special or cfg.norm_z is not None:
            raise ValueError('Ours game requires fixed-threshold Top1 with special tokens excluded')
        if not supervisor.engine.server_info.get('capabilities', {}).get('top1_gated_generate_v1'):
            raise ValueError('Ours game requires its paired LiveStar service worktree')
        self.memory_mode = getattr(supervisor.args, 'ours_memory_mode', 'clip_stm')
        self.history_update = getattr(supervisor.args, 'native_history_update', 'legacy')
        if self.history_update not in {'legacy', 'submitted', 'completed_decisions'}:
            raise ValueError('Unknown native history update mode')
        if self.history_update == 'completed_decisions' and (
                self.memory_mode not in {'native_recent', 'native_recent_stm1'} or
                supervisor.args.config.split('+')[-1] not in model_capabilities.SUPPORTED_MODELS or
                supervisor.args.harness != 'livestar-wait-gate' or
                getattr(supervisor.args, 'wait_reference_mode', None) != 'full_wait_self_check' or
                getattr(supervisor.args, 'wait_observation_mode', None) != 'action_complete'):
            raise ValueError('Completed native history requires Qwen3-VL, native_recent and serial full wait self-check')
        if self.memory_mode == 'native_recent_stm1':
            from runtime.native_recent_stm1 import NativeRecentSTM1
            self.context = NativeRecentSTM1(client)
        elif self.memory_mode == 'native_recent':
            self.context = NativeRecentHistory(client)
        elif self.memory_mode == 'clip_stm':
            self.context = GameSTM(client.config.system_prompt, supervisor.args.stm_token_budget)
        else:
            raise ValueError('Unknown Ours game memory mode')
        self.keep_invalid_native_rounds = (self.history_update == 'legacy' and self.memory_mode == 'native_recent' and
            native_history_update(supervisor.args.config.split('+')[-1]) == 'completed_decisions')
        self.bootstrapped = False
        self.check_serial = 0

    def reference_target(self, body, text):
        return body, text

    def reference_payload(self, context, frame, text):
        return context.payload(frame)

    def prepare_reference(self, context, frame, body, text, proposal, context_hash):
        ids, reference_text = self.reference_target(body, text)
        indices = [i for i, token in enumerate(ids) if token not in self.s.engine.tokenizer.special_ids]
        if not indices:
            raise ValueError('reference has no scorable tokens')
        check_payload, check_paths = self.reference_payload(context, frame, reference_text)
        score = self.decoder.score(copy.deepcopy(check_payload), check_paths, ids, stage='self_check')
        armed = response_score(ids, score['nll'])
        ref = dict(ids=tuple(ids), nll=tuple(score['nll']), indices=indices,
            proposal=proposal, frame_index=frame['frame_index'],
            generation_context_sha256=context_hash,
            self_check_context_sha256=digest(dict(payload=check_payload, paths=check_paths)),
            self_check_image_paths=check_paths)
        self.s.log.append('ours_self_checks', episode_id=self.episode, proposal=proposal,
            frame_index=frame['frame_index'], time=self.s.log.now(), token_ids=list(ids),
            token_nll=score['nll'], image_paths=check_paths, context=check_payload)
        return ref, armed

    def prepare_packet_reference(self, context, frame, body, text, packet):
        return self.prepare_reference(context, frame, body, text, packet['proposal'],
            packet['context_sha256'])

    def _reserve(self, frame, trigger, start, action_seq):
        # The single ModelQueue worker is the only writer for this policy,
        # including abandoned requests and requests from a reset episode.
        self.s.decisions += 1
        packet = dict(native_prepared=True, proposal=self.s.decisions, frame=frame,
            trigger=trigger, start=start, base_action_seq=action_seq,
            committed=False, action=None, interaction=None)
        self.s.log.append('async_generations', episode_id=self.episode,
            proposal=packet['proposal'], frame_index=frame['frame_index'], start=start,
            trigger=trigger, base_action_seq=action_seq, includes_gate_score=trigger == 'nll_gate')
        return packet

    def _transaction(self, frame, trigger):
        s = self.s
        if not s.valid(self.episode) or s.decisions >= s.args.action_budget:
            raise ExpiredEvidence('episode ended or action budget exhausted before transaction')
        self.frame_index = frame['frame_index']
        start, action_seq = s.log.now(), s.action_seq
        payload, paths = self.context.payload(frame)
        prompt = prepare_request(s.engine, copy.deepcopy(payload), paths)
        context_hash = digest(dict(payload=payload, paths=paths))
        if trigger == 'nll_gate':
            ref = self.reference
            self.check_serial += 1
            combined = self.call('top1_gated_generate', lambda: gated_action(s.engine, prompt,
                ref, self.action_gate.config.theta, s.args.actor_max_tokens))
            scores = combined['gate']
            packet = self._reserve(frame, trigger, start, action_seq) if scores['fired'] else None
            current = scores['token_nll']
            if len(current) != len(ref['ids']) or not all(math.isfinite(x) for x in current):
                raise ValueError('invalid fixed-token gate scores')
            decision = self.action_gate.decide(response_score(ref['ids'], current))
            if decision.fired != scores['fired'] or not math.isclose(
                decision.statistic, scores['statistic'], rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError('service Top1 differs from original StreamingGate')
            s.log.append('action_gate_decisions', episode_id=self.episode,
                check_id=self.check_serial, frame_index=frame['frame_index'], start=start, ready=s.log.now(),
                reference_proposal=ref['proposal'], token_ids=list(ref['ids']),
                reference_kind=ref.get('reference_kind', 'self_check'),
                reference_nll=list(ref['nll']), current_nll=current,
                scored_indices=ref['indices'], gate_statistic=decision.statistic,
                gate_theta=decision.theta_eff, gate_k=1, gate_fire=decision.fired,
                allowed=decision.fired, reason='nll_gate' if decision.fired else 'silent',
                context_sha256=context_hash, prompt_sha256=digest(prompt.expected_ids),
                **{self.context.trace_key: self.context.trace()}, image_paths=paths,
                **(dict(history_context=payload) if self.history_update == 'completed_decisions' else {}),
                generation_proposal=packet['proposal'] if packet else None)
            if packet is None:
                return dict(silent_score=decision.ppl)
            packet['gate_evidence'] = dict(check_id=self.check_serial, nll=tuple(current))
            result = combined['action_result']
        else:
            packet = self._reserve(frame, trigger, start, action_seq)
            result = self.call('generate', lambda: generate_native_action(s.engine, prompt, s.args.actor_max_tokens))
        # A returned generation counts even if reset/termination abandoned it.
        if not s.fresh(frame) or not s.valid(self.episode):
            raise ExpiredEvidence('generation belongs to an expired episode/frame')
        ids = tuple(result['token_ids'])
        if len(ids) > s.args.actor_max_tokens:
            raise ValueError('service exceeded action token budget')
        eos = set(s.engine.answer_policy.eos_token_ids)
        body = ids[:-1] if ids and ids[-1] in eos else ids
        text = s.engine.tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        packet.update(result=result, payload=payload, paths=paths, context_sha256=context_hash)
        s.log.append('draft_decisions', episode_id=self.episode, proposal=packet['proposal'],
            frame_index=frame['frame_index'], time=s.log.now(), mode='ours_game', route='fresh',
            full_response_reuse=False, gate_fire=None, retained_tokens=0, generated_tokens=len(ids),
            token_ids=list(ids), body_token_ids=list(body), text=text, finish_reason=result['finish_reason'])
        client = self.fork_client()
        adapter = response_adapter.ResponseAdapter(
            payload, text, result['finish_reason'],
            native_memory=self.memory_mode != 'clip_stm',
        )
        action = client.get_action(Path(frame['path']), adapter=adapter)
        packet.update(action=action, interaction=client.pop_logged_interaction(), memory=client.memory_store)
        if self.memory_mode in {'native_recent', 'native_recent_stm1'}:
            # The original get_action recorder includes this observation even
            # when parsed_action is None. Preserve that candidate memory, while
            # keeping installation behind the supervisor's freshness checks.
            options = {}
            if self.memory_mode == 'native_recent_stm1':
                options['selection_score'] = response_score(self.reference['ids'], packet['gate_evidence']['nll']).ppl
            candidate = history_policy.HistoryCandidate(
                frame, text, client, packet['proposal'],
                selection_score=options.get('selection_score'),
            )
            packet['staged_context'] = self.context.stage_candidate(candidate)
            packet['memory'] = packet['staged_context'].client.memory_store
        indices = [i for i, token in enumerate(body) if token not in s.engine.tokenizer.special_ids]
        if not action or not indices or result['finish_reason'] != 'stop':
            packet['action'] = None  # malformed/truncated generation consumes a decision, no reference
            return packet
        staged = (packet['staged_context']
            if self.memory_mode in {'native_recent', 'native_recent_stm1'} else
            self.context.stage(frame, text, body, s.engine))
        ref, armed = self.prepare_packet_reference(staged, frame, body, text, packet)
        if self.memory_mode == 'clip_stm':
            staged.arm_birth(armed.ppl)
            staged.compress()  # never replace the self-check reference after pruning
        packet.update(staged_context=staged, reference=ref)
        return packet

    async def propose(self, trigger, frame=None):
        if trigger not in {'bootstrap', 'nll_gate', 'action_completion', 'decision_retry'}:
            raise ValueError('unregistered generation trigger')
        if trigger == 'bootstrap':
            if self.bootstrapped:
                raise RuntimeError('bootstrap is allowed only once per episode')
            self.bootstrapped = True
        s = self.s
        if not s.valid(self.episode) or s.decisions >= s.args.action_budget:
            return None
        frame = frame or await s.capture('actor')
        try:
            packet = await s.model.submit('actor' if trigger != 'nll_gate' else 'action_gate',
                self.episode, frame['frame_index'], lambda: self._transaction(frame, trigger),
                lambda: s.fresh(frame) and s.valid(self.episode))
        except ExpiredEvidence:
            return None
        if not s.valid(self.episode) or not s.fresh(frame):
            return None
        if 'silent_score' in packet:
            if self.memory_mode == 'clip_stm':
                self.context.silent(frame, s.engine, packet['silent_score'])
            s.log.append(self.context.log_name, episode_id=self.episode, event='silent',
                frame_index=frame['frame_index'], time=s.log.now(), **self.context.trace())
            return None
        packet['ready'] = s.log.now()
        s.last_decision_ready_at = packet['ready']
        decision_lifecycle.attach_callbacks(self, packet, frame)
        return packet

    async def run(self):
        s = self.s
        observer = s.guard_job(self.observe())
        try:
            packet = await self.propose('bootstrap')
            while s.valid(self.episode) and s.decisions <= s.args.action_budget:
                if packet is None:
                    if s.decisions >= s.args.action_budget:
                        break
                    packet = await self.propose('decision_retry')
                    continue
                self.execution = self.task(s.act(self.client, self.episode, packet['trigger'], generated=packet))
                following = None
                checked = packet['frame']['frame_index']
                while not self.execution.done() and s.valid(self.episode) and s.decisions < s.args.action_budget:
                    self.frame_ready.clear()
                    wake = self.task(self.frame_ready.wait())
                    await asyncio.wait([self.execution, wake], return_when=asyncio.FIRST_COMPLETED)
                    wake.cancel()
                    await asyncio.gather(wake, return_exceptions=True)
                    if self.execution.done():
                        break
                    frame = self.latest
                    if not packet['committed'] or not frame or frame['frame_index'] <= checked:
                        continue
                    checked = frame['frame_index']
                    following = await self.propose('nll_gate', frame)
                    if following is not None:
                        break  # exactly one pending candidate; execution is never interrupted
                await self.execution
                if not s.valid(self.episode) or (following is None and s.decisions >= s.args.action_budget):
                    break
                packet = following or await self.propose(
                    'action_completion' if packet['committed'] else 'decision_retry')
            if s.valid(self.episode) and s.decisions >= s.args.action_budget:
                await s.evaluate_once(allow_reset=False)
                s.finish('action_budget')
        finally:
            observer.cancel()
            pending = list(self.jobs)
            for job in pending:
                job.cancel()
            await asyncio.gather(observer, *pending, return_exceptions=True)
