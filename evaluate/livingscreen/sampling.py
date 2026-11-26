"""Greedy non-thinking sampling contract for LivingScreen evaluations.

Greedy decoding eliminates sampling randomness, though numerical and
live-browser timing differences remain environment-dependent.
"""

import copy

SAMPLING_PROTOCOL = 'livingscreen_greedy_v3'
THINKING_PROTOCOL = 'livingscreen_nonthinking_v1'
NUMERICAL_PROTOCOL = 'livingscreen_batch_invariant_v1'
REASONING_FIELDS = ('reasoning', 'reasoning_content', 'reasoning_details')


def batch_invariant_protocol(services, required=True):
    """Require evidence from every serving process, not the client's environment."""
    expected = '1' if required else '0'
    if not services:
        raise ValueError('No service evidence for VLLM_BATCH_INVARIANT=' + expected)
    invalid = [row.get('url', '<unknown>') for row in services
               if row.get('vllm_batch_invariant') != expected]
    if invalid:
        raise ValueError('Cannot verify VLLM_BATCH_INVARIANT=' + expected + ' on services: ' + ', '.join(invalid))
    return dict(numerical_protocol=NUMERICAL_PROTOCOL if required else
                'livingscreen_batch_invariant_off_v1', batch_invariant=required)


def validate_action_decoder(spec, method, temporal_k, temporal_mode='prefix'):
    """Reject endpoints that silently change the requested draft source."""
    if method == 'actor_A':
        if spec.get('method') is not None:
            raise ValueError('actor A requires ordinary decoding')
        return
    expected_lookup = [1, 4] if temporal_mode == 'lookup' else None
    if (spec.get('method') != 'temporal_gpu'
            or spec.get('num_speculative_tokens') != temporal_k
            or (spec.get('temporal_lookup') or None) != expected_lookup):
        raise ValueError('actor temporal requires %s mode K=%d%s' % (
            temporal_mode, temporal_k, ', n=1..4' if expected_lookup else ''))


def nonthinking_protocol():
    return dict(thinking_protocol=THINKING_PROTOCOL, thinking=False,
                keep_reasoning=False, reasoning_effort=None)


def nonthinking_messages(messages):
    """Do not condition new actions or gate scores on saved reasoning."""
    result = copy.deepcopy(messages)
    for message in result:
        for field in REASONING_FIELDS:
            message.pop(field, None)
    return result


def nonthinking_request(payload):
    result = copy.deepcopy(payload)
    result.pop('reasoning_effort', None)
    result['chat_template_kwargs'] = dict(result.get('chat_template_kwargs') or {},
                                         enable_thinking=False)
    result['messages'] = nonthinking_messages(result['messages'])
    return result


def validate_nonthinking_response(response):
    for choice in response['choices']:
        if any(choice['message'].get(k) for k in REASONING_FIELDS):
            raise ValueError('LivingScreen nonthinking response contains reasoning')
    details = response.get('usage', {}).get('completion_tokens_details') or {}
    if details.get('reasoning_tokens', 0):
        raise ValueError('LivingScreen nonthinking response consumed reasoning tokens')


def thinking_matches(protocol, payload):
    version = protocol.get('thinking_protocol')
    if version is None:
        # Historical requests really enabled thinking; do not relabel them.
        return payload.get('chat_template_kwargs') == {'enable_thinking': True}
    return (version == THINKING_PROTOCOL
            and all(protocol.get(k) == v for k, v in nonthinking_protocol().items())
            and payload.get('chat_template_kwargs', {}).get('enable_thinking') is False
            and 'reasoning_effort' not in payload
            and payload['messages'] == nonthinking_messages(payload['messages']))


def audit_messages(protocol, messages):
    return nonthinking_messages(messages) if protocol.get('thinking_protocol') else messages


def response_thinking_matches(protocol, response):
    if not protocol.get('thinking_protocol'):
        return True
    try:
        validate_nonthinking_response(response)
    except ValueError:
        return False
    return True


def greedy_sampling(seed=0):
    if type(seed) is not int or seed != 0:
        raise ValueError('LivingScreen greedy evaluations require seed=0')
    return dict(temperature=0, top_p=1, top_k=-1, seed=0,
                presence_penalty=0.0, repetition_penalty=1.0)


def validate_greedy_request(payload):
    mismatched = [key for key, value in greedy_sampling().items()
                  if payload.get(key) != value]
    if mismatched:
        raise ValueError('Non-greedy LivingScreen request fields: ' + ', '.join(mismatched))


def sampling_matches(protocol, payload, score=False, summary=False):
    """Audit new requests strictly while retaining historical trace readability."""
    version = protocol.get('sampling_protocol')
    if version == SAMPLING_PROTOCOL:
        expected = greedy_sampling()
        if any(protocol.get(k) != v for k, v in expected.items()):
            return False
    elif version in ('livingscreen_greedy_v1', 'livingscreen_greedy_v2'):
        expected = dict(greedy_sampling(),
                        presence_penalty=1.5 if version == 'livingscreen_greedy_v2' else 0.0)
        if any(protocol.get(k) != v for k, v in expected.items()):
            return False
    elif version is None:
        # Historical outer direct-actor summaries recorded temperature only.
        expected = dict(temperature=.6, top_p=.95, top_k=20,
                        seed=protocol['seed'], presence_penalty=0, repetition_penalty=1)
        if summary:
            expected = dict(temperature=.6)
    else:
        return False
    if score:
        expected.update(temperature=0, top_p=1, top_k=-1)
    return all(payload.get(k) == v for k, v in expected.items())
