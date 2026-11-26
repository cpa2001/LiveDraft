"""Compare ordinary and temporal prefix decoding on frozen screen requests.

Replays saved requests and raw drafts without running tools or a browser.
Preserves source hashes, complete responses, acceptance counts and timings.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path

from .recorded import recorded_path
import time

import requests

from .native_model import write_json
from .sampling import validate_greedy_request, validate_nonthinking_response
from .streaming_audit import restore
from .streaming_report import service_provenance


def sha(path):
    return hashlib.sha256(recorded_path(path).read_bytes()).hexdigest()


def compare_responses(ordinary, temporal):
    def tools(response):
        calls = response['choices'][0]['message'].get('tool_calls') or []
        return [(call['function']['name'], json.loads(call['function']['arguments']))
                for call in calls]

    a, b = ordinary['choices'][0], temporal['choices'][0]
    x, y = a.get('token_ids'), b.get('token_ids')
    present = bool(x and y)
    metrics = (temporal.get('metrics') or {}).get('speculative_decoding') or {}
    return dict(
        prompt_equal=bool(ordinary.get('prompt_token_ids')) and
        ordinary['prompt_token_ids'] == temporal.get('prompt_token_ids'),
        tokens_present=present, tokens_equal=present and x == y,
        tools_equal=tools(ordinary) == tools(temporal),
        first_difference=(next((i for i, (s, t) in enumerate(zip(x, y)) if s != t),
                               min(len(x), len(y))) if present and x != y else None),
        completion_tokens=[len(x or []), len(y or [])],
        length_finish=a['finish_reason'] == 'length' or b['finish_reason'] == 'length',
        accepted=metrics.get('num_accepted_draft_tokens', 0),
        drafted=metrics.get('num_draft_tokens', 0),
        spec_steps=metrics.get('num_spec_steps', 0))


def select(replay):
    fixtures = []
    for path in sorted(recorded_path(replay).glob('tasks/*/actor_steps/*/[0-9]*.json')):
        record = json.loads(path.read_text())
        if record.get('kind') != 'generate':
            continue
        source = recorded_path(record['source_request'])
        draft = record.get('draft')
        if draft is not None:
            if set(draft) != {'livestar_temporal_draft'}:
                raise ValueError('Expected an explicit temporal prefix draft')
            ids = draft['livestar_temporal_draft']
            if not ids or len(ids) > 512 or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError('Invalid raw draft tokens')
        fixtures.append(dict(id=f'{path.parents[2].name}_{path.parent.name}_{path.stem}',
                             replay=str(path.resolve()), replay_sha256=sha(path),
                             source=str(source), source_sha256=sha(source), draft=draft))
    if not fixtures:
        raise ValueError('No frozen generation requests found')
    return fixtures


def draft_for(fixture, policy, previous):
    if policy == 'frozen':
        return fixture['draft']
    if fixture['draft'] is None:
        return None
    # Each actor step is one watch. Never reuse tokens across watches/models.
    ids = previous.get(str(Path(fixture['replay']).parent))
    return {'livestar_temporal_draft': ids[:512]} if ids else None


def run(replay, ordinary_url, temporal_url, out, model=None, draft_policy='frozen',
        warm_repeat=False):
    if model and draft_policy == 'frozen':
        raise ValueError('Changing models requires --draft-policy previous; raw IDs are model-specific')
    provenance = service_provenance([ordinary_url, temporal_url])
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    fixtures = select(replay)
    sessions = {arm: requests.Session() for arm in ('ordinary', 'prefix')}
    urls = dict(ordinary=ordinary_url.rstrip('/'), prefix=temporal_url.rstrip('/'))
    endpoints = {}
    for arm, http in sessions.items():
        http.trust_env = False
        response = http.get(urls[arm] + '/livestar/info', timeout=30)
        response.raise_for_status()
        endpoints[arm] = response.json()
        spec = endpoints[arm]['model']['speculative_decoding']
        if arm == 'ordinary':
            assert spec['method'] is None
        else:
            assert spec['method'] == 'temporal_gpu' and spec['num_speculative_tokens'] == 4
            # The endpoint includes this field only when lookup is enabled.
            assert not spec.get('temporal_lookup', False)
    write_json(out/'manifest.json', dict(fixtures=fixtures, endpoints=endpoints,
               service_provenance=provenance,
               source_sha256=sha(__file__), started_unix=time.time(),
               model_override=model, draft_policy=draft_policy, warm_repeat=warm_repeat,
               scope='frozen PNG requests; no browser, tool execution or task score',
               cache='unique cold salt per fixture; each endpoint keeps kernels warm'))

    def call(arm, payload, fixture_id, suffix=''):
        clock = time.perf_counter()
        response = sessions[arm].post(urls[arm]+'/chat/completions', json=payload, timeout=600)
        data = response.json()
        elapsed = time.perf_counter()-clock
        write_json(out/'requests'/f'{fixture_id}_{arm}{suffix}.json', dict(
            http_status=response.status_code, response=data, seconds=elapsed,
            request_delta={k: payload[k] for k in ('model', 'cache_salt', 'vllm_xargs') if k in payload}))
        response.raise_for_status()
        validate_nonthinking_response(data)
        return data, elapsed

    rows, previous = [], {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for fixture in fixtures:
            assert sha(fixture['source']) == fixture['source_sha256']
            assert sha(fixture['replay']) == fixture['replay_sha256']
            original = json.loads(recorded_path(fixture['source']).read_text())
            payload = restore(original['request'])
            if model:
                payload['model'] = model
            validate_greedy_request(payload)
            assert payload['chat_template_kwargs']['enable_thinking'] is False
            assert 'reasoning_effort' not in payload
            payload.pop('vllm_xargs', None)
            payload['cache_salt'] = hashlib.sha256(f'{out}/{fixture["id"]}'.encode()).hexdigest()
            temporal = copy.deepcopy(payload)
            draft = draft_for(fixture, draft_policy, previous)
            if draft is not None:
                temporal['vllm_xargs'] = draft
            jobs = [pool.submit(call, arm, request, fixture['id'])
                    for arm, request in [('ordinary', payload), ('prefix', temporal)]]
            (a, ta), (b, tb) = [job.result() for job in jobs]
            previous[str(Path(fixture['replay']).parent)] = b['choices'][0]['token_ids']
            row = dict(id=fixture['id'], draft_supplied=draft is not None,
                       ordinary_seconds=ta, prefix_seconds=tb, **compare_responses(a, b))
            if warm_repeat:
                jobs = [pool.submit(call, arm, request, fixture['id'], '_warm')
                        for arm, request in [('ordinary', payload), ('prefix', temporal)]]
                (aw, taw), (bw, tbw) = [job.result() for job in jobs]
                row['warm'] = dict(ordinary_seconds=taw, prefix_seconds=tbw,
                                   **compare_responses(aw, bw))
                row['ordinary_cold_warm'] = compare_responses(a, aw)
                row['prefix_cold_warm'] = compare_responses(b, bw)
            if not row['tokens_equal']:
                # Separate cross-service drift from the effect of actual draft verification.
                fallback = copy.deepcopy(payload)
                fallback['cache_salt'] += '-empty-control'
                c, _ = call('prefix', fallback, fixture['id'], '_empty_control')
                row['empty_control'] = compare_responses(a, c)
            rows.append(row)
            write_json(out/'pairs.json', rows)
            print(json.dumps({k: row[k] for k in ('id', 'tokens_equal', 'tools_equal',
                                                 'accepted', 'drafted')}, ensure_ascii=False), flush=True)
    summary = dict(
        complete=True, requests=len(rows), draft_supplied=sum(r['draft_supplied'] for r in rows),
        prompt_equal=sum(r['prompt_equal'] for r in rows),
        tokens_equal=sum(r['tokens_equal'] for r in rows),
        tools_equal=sum(r['tools_equal'] for r in rows),
        accepted=sum(r['accepted'] for r in rows), drafted=sum(r['drafted'] for r in rows),
        actual_draft_requests=sum(r['drafted'] > 0 for r in rows),
        length_finishes=sum(r['length_finish'] for r in rows),
        ordinary_seconds=sum(r['ordinary_seconds'] for r in rows),
        prefix_seconds=sum(r['prefix_seconds'] for r in rows))
    summary['speedup'] = summary['ordinary_seconds']/summary['prefix_seconds']
    summary['passed'] = (summary['prompt_equal'] == summary['tokens_equal'] ==
                         summary['tools_equal'] == len(rows) and
                         summary['accepted'] > 0 and not summary['length_finishes'])
    if warm_repeat:
        summary['warm'] = dict(
            tokens_equal=sum(r['warm']['tokens_equal'] for r in rows),
            tools_equal=sum(r['warm']['tools_equal'] for r in rows),
            ordinary_cold_warm_equal=sum(r['ordinary_cold_warm']['tokens_equal'] for r in rows),
            prefix_cold_warm_equal=sum(r['prefix_cold_warm']['tokens_equal'] for r in rows),
            ordinary_seconds=sum(r['warm']['ordinary_seconds'] for r in rows),
            prefix_seconds=sum(r['warm']['prefix_seconds'] for r in rows),
            accepted=sum(r['warm']['accepted'] for r in rows))
        summary['passed'] = summary['passed'] and all(
            r[k]['prompt_equal'] and r[k]['tokens_equal'] and r[k]['tools_equal']
            and not r[k]['length_finish'] for r in rows
            for k in ('warm', 'ordinary_cold_warm', 'prefix_cold_warm'))
    write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--ordinary-url', required=True)
    parser.add_argument('--temporal-url', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', help='Override model; requires new model-generated drafts')
    parser.add_argument('--draft-policy', choices=('frozen', 'previous'), default='frozen',
                        help='Frozen original IDs, or the previous prefix response in this watch')
    parser.add_argument('--warm-repeat', action='store_true',
                        help='Also repeat each request with the same cache salt and draft')
    args = parser.parse_args()
    run(args.replay, args.ordinary_url, args.temporal_url, args.out,
        args.model, args.draft_policy, args.warm_repeat)


if __name__ == '__main__':
    main()
