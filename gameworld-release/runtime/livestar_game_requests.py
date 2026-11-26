"""Exact-token transport for the service's score/Top1/generate transaction."""
import math

from backends.vllm_http import parse_generate_response
from streaming_gate import ScoreResult

from runtime.realtime_actor import native_action_sampling


def response_score(ids, nll):
    if not ids or len(ids) != len(nll) or not all(math.isfinite(x) for x in nll):
        raise ValueError('fixed-token response score is incomplete or nonfinite')
    # STM uses the original PPL, without clipping high scores into artificial ties.
    return ScoreResult(math.exp(sum(nll)/len(nll)), tuple(ids), tuple(nll))


def gated_action(engine, prompt, reference, theta, max_tokens):
    if len(prompt.expected_ids) + max_tokens > engine.max_model_len:
        raise ValueError('generation exceeds model context budget')
    if len(prompt.expected_ids) + len(reference['ids']) >= engine.max_model_len:
        raise ValueError('gate scoring exceeds model context budget')
    def send(body):
        return engine.transport.gated_generate(dict(generation=body,
            reference_token_ids=list(reference['ids']), reference_nll=list(reference['nll']),
            scored_indices=list(reference['indices']), theta=theta))
    result, cost = engine._send_mm(prompt, 'top1_gated_generate', send,
        native_action_sampling(engine, max_tokens))
    ids = tuple(reference['ids'])
    if tuple(result['score']['prompt_token_ids']) != prompt.expected_ids + ids:
        raise ValueError('gate prompt token identity mismatch')
    if tuple(result['gate']['token_ids']) != ids:
        raise ValueError('gate response token identity mismatch')
    if result['server_instance_id'] != engine.server_info['server_instance_id']:
        raise ValueError('gated service instance changed')
    generation = result['generation']
    if bool(generation is not None) != result['gate']['fired']:
        raise ValueError('server generation does not match its gate decision')
    if generation is not None and tuple(generation['prompt_token_ids']) != prompt.expected_ids:
        raise ValueError('old scoring output leaked into generation prompt')
    engine.calls.append(dict(cost, prompt_tokens=sum(x['prompt_tokens'] for x in result['score_attempts']) +
        (len(prompt.expected_ids) if generation else 0),
        output_tokens=sum(x['output_tokens'] for x in result['score_attempts']) +
            (sum(len(o['token_ids']) for o in generation['outputs']) if generation else 0),
        score_requests=len(result['score_attempts']), generation_requests=int(generation is not None),
        score_attempts=result['score_attempts'],
        score_seconds=result['score_seconds'], generation_seconds=result['generation_seconds'],
        generation_prompt_tokens=len(generation['prompt_token_ids']) if generation else None,
        generation_cached_tokens=generation.get('num_cached_tokens') if generation else None,
        speculative_decoding=generation.get('speculative_decoding') if generation else None))
    if generation is not None:
        choice = parse_generate_response(generation).outputs[0]
        result['action_result'] = dict(token_ids=choice.token_ids, finish_reason=choice.finish_reason)
    return result
