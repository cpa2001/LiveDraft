"""LiveStar owns native action turns; gating controls draft revision, never loop liveness."""
from dataclasses import asdict
import math
import re

from runtime.native_decoding import prepare_request
from runtime.native_frame_cache import NativeFrameCache, append_native_labels
from runtime.realtime_actor import generate_native_action
from runtime.realtime_common import ExpiredEvidence

HARNESS_MODES = {
    'livestar-ours-game': 'fresh_scored',
    'livestar-wait-gate': 'fresh_scored',
    'livestar-native': 'full',
    'livestar-top1-reuse': 'reuse',
    'livestar-top1-revise': 'revise',
    'livestar-action-gated': 'revise',
    'livestar-thought-gated-async': 'fresh_scored',
    'livestar-intent-gated-async': 'fresh_scored',
    'livestar-intent-shared-async': 'fresh_scored',
    'livestar-think-then-gate-async': 'fresh_scored',
    'livestar-top1-think': 'think',
    'livestar-verified-revise': 'verified',
}
# Keep the retired name readable by historical result analyzers, not runnable.
ACTIVE_HARNESS_MODES = {name: mode for name, mode in HARNESS_MODES.items() if mode != 'reuse'}
NATIVE_DRAFT_POLICY_VERSION = 'fresh_actions_v1'


def first_changed_prefix(ids, reference_nll, current_nll, threshold, special_ids, word_start_ids):
    """Retain only tokens preceding the first threshold crossing, not the largest one."""
    crossed = next((i for i, (token, old, new) in enumerate(zip(ids, reference_nll, current_nll))
        if token not in special_ids and new-old > threshold), len(ids))
    while 0 < crossed < len(ids) and ids[crossed] not in word_start_ids and ids[crossed] not in special_ids:
        crossed -= 1
    return crossed


def read_verification(output, prompt, verify_argmax=True):
    """Return complete original-token scores and greedy-prefix agreement, or request cache fallback."""
    a, b = prompt.answer_span
    rows = output.prompt_logprobs
    cached = output.num_cached_tokens
    if cached is None or a <= cached or rows is None:
        return None
    offset = len(prompt.expected_ids)-len(rows)
    if offset not in (0, cached):
        return None
    nll, accepted = [], b-a
    for i, pos in enumerate(range(a, b)):
        token = prompt.expected_ids[pos]
        row = rows[pos-offset]
        if row is None or token not in row:
            return None
        loss = -float(row[token].logprob)
        if not math.isfinite(loss):
            raise ValueError('Nonfinite native draft score')
        nll.append(loss)
        # A separate strict greedy route, not a certificate supplied by top1 NLL rise.
        if verify_argmax:
            best = max(row, key=lambda candidate: (float(row[candidate].logprob), -candidate))
            if accepted == b-a and best != token:
                accepted = i
    return dict(nll=nll, accepted=accepted if verify_argmax else None)


def thought_prefix_tokens(tokenizer, ids):
    """Keep only text before the native executable payload, including untagged native prose."""
    # Preserve structural tokens while finding the boundary: some tokenizers
    # hide tool tags when skip_special_tokens is enabled.
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    closing = text.find('</think>')
    # The native parser accepts bare JSON and alternate tool tag spelling,
    # even inside malformed thought text. Never retain any executable payload.
    action = re.search(r'<tool(?:\s+|_)call>|\{', text, flags=re.IGNORECASE)
    boundaries = ([closing+len('</think>')] if closing >= 0 else [])
    if action:
        boundaries.append(action.start())
    boundary = min(boundaries) if boundaries else 0
    keep = 0
    for i in range(1, len(ids)+1):
        prefix = tokenizer.decode(ids[:i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if len(prefix) > boundary:
            break
        if text.startswith(prefix):
            keep = i
    return keep


class NativeDraftDecoder:
    def __init__(self, engine, config, mode, max_tokens, call=None, audit_greedy=False):
        from streaming_gate import StreamingGate
        if mode == 'reuse':
            raise ValueError('Full response reuse is retired; use livestar-top1-revise')
        if mode not in ACTIVE_HARNESS_MODES.values():
            raise ValueError(mode)
        self.engine, self.mode, self.max_tokens = engine, mode, max_tokens
        if hasattr(engine, 'load_frame') and not isinstance(engine.load_frame, NativeFrameCache):
            engine.load_frame = NativeFrameCache(engine.load_frame)
        self.gate = StreamingGate(config, engine.tokenizer.word_start_ids, engine.tokenizer.special_ids)
        self.target = None
        self.serial = 0
        self.call = call or (lambda stage, function: function())
        self.verify_argmax = mode == 'verified' or audit_greedy

    def score(self, payload, paths, ids, base=None, *, stage='verify'):
        from backends.vllm_http import supports_local_prompt_logprobs

        base = base or prepare_request(self.engine, payload, paths)
        prompt = append_native_labels(base, ids)
        if len(prompt.expected_ids) >= self.engine.max_model_len:
            raise ValueError('Native draft verification exceeds context budget')
        params = self.engine.SamplingParams(temperature=0, max_tokens=1,
            prompt_logprobs=1 if self.verify_argmax else 0,
            skip_reading_prefix_cache=not self.engine.prefix_cache, seed=0)
        # Range scoring supports fixed-token probabilities, not top-1 argmax
        # verification. Bounds use the final, image-expanded model input.
        if not self.verify_argmax and supports_local_prompt_logprobs(
                getattr(self.engine, 'transport', None)):
            params.prompt_logprobs_start, params.prompt_logprobs_end = prompt.answer_span
        def request(kind):
            calls = getattr(self.engine, 'calls', [])
            before = len(calls)
            output = self.engine._run(prompt, params, kind)
            for cost in calls[before:]:
                start = getattr(params, 'prompt_logprobs_start', None)
                cost.update(score_mode='reference_span' if start is not None else 'full_prompt',
                    prompt_logprobs_start=start,
                    prompt_logprobs_end=getattr(params, 'prompt_logprobs_end', None))
            return output
        output = self.call(stage, lambda: request('native_verify'))
        result = read_verification(output, prompt, self.verify_argmax)
        if result is None:
            params.skip_reading_prefix_cache = True
            params.prompt_logprobs_start = params.prompt_logprobs_end = None
            output = self.call(stage+'_cache_fallback', lambda: request('native_verify_fallback'))
            result = read_verification(output, prompt, self.verify_argmax)
        if result is None:
            raise RuntimeError('Native verification lacks complete token scores')
        return result

    def _gate_score(self, ids, nll):
        from streaming_gate import ScoreResult
        return ScoreResult(math.exp(min(80, sum(nll)/len(nll))), tuple(ids), tuple(nll))

    def decide(self, payload, paths):
        self.serial += 1
        old = self.target
        eos = set(self.engine.answer_policy.eos_token_ids)
        trace = dict(mode=self.mode, turn=self.serial, context='current native request including executed history',
            policy_version=NATIVE_DRAFT_POLICY_VERSION, full_response_reuse=False,
            gate_fire=None, retained_tokens=0, route='fresh')
        cache = getattr(self.engine, 'load_frame', None)
        cache_before = (cache.hits, cache.misses) if isinstance(cache, NativeFrameCache) else None
        base = prepare_request(self.engine, payload, paths)
        if cache_before:
            trace.update(frame_cache_hits=cache.hits-cache_before[0], frame_cache_misses=cache.misses-cache_before[1])
        prefix, prefix_nll, verification = (), (), None
        if old and self.mode not in {'full', 'fresh_scored'}:
            verification = self.score(payload, paths, old['ids'], base)
            body_n = len(old['ids'])-int(old['ids'][-1] in eos)
            current = verification['nll'][:body_n]
            decision = self.gate.decide(self._gate_score(old['ids'][:body_n], current))
            trace.update(gate_fire=decision.fired, gate=asdict(decision),
                gate_k=self.gate.config.k,
                gate_scored_indices=[i for i, token in enumerate(old['ids'][:body_n])
                    if not self.gate.config.exclude_special or token not in self.gate.special_ids],
                greedy_accepted_tokens=verification['accepted'], draft_tokens=len(old['ids']),
                reference_turn=old.get('turn'), draft_token_ids=list(old['ids']),
                reference_nll=list(old['nll']), current_nll=list(verification['nll']))
            if self.mode == 'verified':
                keep = verification['accepted']
            elif not decision.fired:
                # NLL stability does not authorize repeating an executed action.
                keep = 0
            else:
                keep = first_changed_prefix(old['ids'][:body_n], old['nll'][:body_n], current,
                    decision.theta_eff, self.gate.special_ids if self.gate.config.exclude_special else set(),
                    self.gate.word_start_ids)
            # Revision can retain reasoning, never old action tokens or EOS.
            boundary = thought_prefix_tokens(self.engine.tokenizer, old['ids'][:body_n])
            keep = min(keep, boundary)
            trace['thought_prefix_tokens'] = boundary
            if keep >= self.max_tokens:
                keep = 0
            prefix = tuple(old['ids'][:keep])
            prefix_nll = tuple(verification['nll'][:keep])
            trace.update(route='revise' if keep else 'fresh_after_verify', retained_tokens=keep)
        prompt = append_native_labels(base, prefix)
        result = self.call('revise' if prefix else 'generate', lambda: generate_native_action(
            self.engine, prompt, self.max_tokens-len(prefix), logprobs=None if self.mode == 'full' else 0))
        ids = prefix+tuple(result['token_ids'])
        nll = prefix_nll+tuple(result['token_nll'] or ())
        if self.mode != 'full' and len(ids) != len(nll):
            raise ValueError('Generation logprobs do not cover all returned tokens')
        if any(not math.isfinite(loss) for loss in nll):
            raise ValueError('Generation logprobs are nonfinite')
        body = ids[:-1] if ids and ids[-1] in eos else ids
        text = self.engine.tokenizer.decode(body, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        trace.update(generated_tokens=len(result['token_ids']), text=text)
        self.target = None
        if self.mode != 'full' and body and result['finish_reason'] == 'stop':
            self.target = dict(ids=ids, nll=nll, text=text, turn=self.serial)
            self.gate.arm(self.serial, self._gate_score(body, nll[:len(body)]))
        return dict(text=text, token_ids=list(ids), finish_reason=result['finish_reason'], trace=trace)


class LiveStarNativePolicy:
    def __init__(self, supervisor, client, episode):
        self.s, self.client, self.episode = supervisor, client, episode
        self.frame_index = None
        self.decoder = NativeDraftDecoder(supervisor.engine, supervisor.observer_config.gate,
            HARNESS_MODES[supervisor.args.harness], supervisor.args.actor_max_tokens, self.call)
        client.send_request = self.send
        # The token transport loads these exact PNG paths itself. The native
        # message builder still supplies the same image positions and history.
        client._build_data_url = lambda *args, **kwargs: '<image_placeholder>'

    def call(self, stage, function):
        s = self.s
        if not s.valid(self.episode):
            raise ExpiredEvidence('Native draft request belongs to an expired episode')
        start, before, error = s.log.now(), len(s.engine.calls), None
        s.log.append('request_starts', role='actor', stage=stage, episode_id=self.episode,
            frame_index=self.frame_index, start=start)
        try:
            return function()
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            for cost in s.engine.calls[before:] or [dict(prompt_tokens=None, output_tokens=None)]:
                s.log.append('calls', **{**cost, 'role':'actor', 'stage':stage,
                    'episode_id':self.episode, 'frame_index':self.frame_index, 'start':start,
                    'ready':s.log.now(), 'seconds':cost.get('seconds', s.log.now()-start),
                    'discarded_after_return':not s.valid(self.episode), 'error':error})

    def send(self, payload):
        interaction = self.client._last_interaction
        paths = [str(entry.image_file()) for entry in interaction['memory_entries']
            if entry.type == 'image' and entry.image_file() is not None]
        paths.append(str(interaction['screenshot_path']))
        self.frame_index = int(interaction['screenshot_path'].stem)
        result = self.decoder.decide(payload, paths)
        self.s.log.append('draft_decisions', **result['trace'], episode_id=self.episode,
            frame_index=self.frame_index, time=self.s.log.now())
        return dict(choices=[dict(message=dict(role='assistant', content=result['text']),
            finish_reason=result['finish_reason'])])

    async def run(self):
        while self.s.valid(self.episode):
            action = await self.s.act(self.client, self.episode, 'livestar_native_step')
            if action is None:
                self.decoder.target = None
