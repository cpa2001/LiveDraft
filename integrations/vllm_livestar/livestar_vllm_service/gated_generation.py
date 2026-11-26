"""Stateless Top1 NLL-rise orchestration; cache lock is owned by the caller."""
import math
import time

from .protocol import SamplingSpec


def response_nll(payload, token_ids):
    """Read every fixed target position, or require a cache-bypassing retry."""
    prompt = payload['prompt_token_ids']
    if prompt[-len(token_ids):] != token_ids:
        raise ValueError('gate target token identity changed')
    start = len(prompt) - len(token_ids)
    rows = payload.get('prompt_logprobs')
    cached = payload.get('num_cached_tokens')
    if rows is None or cached is None or start <= cached:
        return None
    offset = len(prompt) - len(rows)
    if offset not in (0, cached):
        return None
    losses = []
    for pos, token in enumerate(token_ids, start):
        row = rows[pos-offset]
        value = (row or {}).get(str(token), (row or {}).get(token))
        if value is None:
            return None
        loss = -float(value['logprob'] if isinstance(value, dict) else value)
        if not math.isfinite(loss):
            raise ValueError('nonfinite gate NLL')
        losses.append(loss)
    return losses


def score_attempt(score):
    start, end = score.get('prompt_logprobs_start'), score.get('prompt_logprobs_end')
    return dict(request_id=score['request_id'],
        prompt_tokens=len(score['prompt_token_ids']), cached_tokens=score.get('num_cached_tokens'),
        output_tokens=sum(len(o['token_ids']) for o in score['outputs']),
        score_mode='reference_span' if start is not None else 'full_prompt',
        prompt_logprobs_start=start, prompt_logprobs_end=end)


async def gated_generate(service, request, raw_request=None):
    base = request.generation
    # The scoring branch has its own token row. Old output NEVER enters generation.
    scoring = base.model_copy(deep=True)
    scoring.request_id = base.request_id + ':gate'
    scoring.token_ids += request.reference_token_ids
    scoring.sampling = SamplingSpec(temperature=0, max_tokens=1, prompt_logprobs=0,
        skip_reading_prefix_cache=base.sampling.skip_reading_prefix_cache, seed=0)
    local_score = service.identity.get('capabilities', {}).get('local_prompt_logprobs_v1')
    score_options = (dict(prompt_logprobs_suffix=list(request.reference_token_ids))
        if local_score else {})
    started = time.perf_counter()
    score = await service._generate(scoring, raw_request, **score_options)
    nll = response_nll(score, request.reference_token_ids)
    attempts = [score_attempt(score)]
    if nll is None:
        # A missing target row is never a silent gate result. Retry the original
        # full-prompt score with cache reads disabled, without local-score kwargs.
        scoring.request_id = base.request_id + ':gate_fallback'
        scoring.sampling.skip_reading_prefix_cache = True
        score = await service._generate(scoring, raw_request)
        attempts.append(score_attempt(score))
        nll = response_nll(score, request.reference_token_ids)
    if nll is None:
        raise ValueError('gate scoring lacks complete fixed-token logprobs')
    score_seconds = time.perf_counter() - started
    statistic = max(nll[i] - request.reference_nll[i] for i in request.scored_indices)
    fired = statistic > request.theta
    generation = None
    started = time.perf_counter()
    if fired:
        generation = await service._generate(base, raw_request)
        if generation['prompt_token_ids'] != score['prompt_token_ids'][:-len(nll)]:
            raise ValueError('gate and generation prompt identity changed')
    return dict(schema_version=base.schema_version, request_id=base.request_id,
        server_instance_id=service.identity['server_instance_id'],
        gate=dict(fired=fired, statistic=statistic, theta=request.theta, k=1,
            token_ids=request.reference_token_ids, token_nll=nll,
            scored_indices=request.scored_indices,
            ppl=math.exp(sum(nll)/len(nll))),
        score=score, generation=generation, score_attempts=attempts,
        score_seconds=score_seconds, generation_seconds=time.perf_counter()-started if fired else 0)
