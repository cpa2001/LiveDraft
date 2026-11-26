"""Factor saved PNG prefixes into image, count, time and completion controls.

No browser or tool execution. These are diagnostics, not task labels or a
threshold calibration: elapsed time can itself make continued waiting invalid.
"""
import argparse
import ast
import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

from .recorded import recorded_path
import shutil
import time
from types import SimpleNamespace

import requests

from .action_model import ActionBackend, candidate_message
from .native_model import write_json
from .sampling import greedy_sampling, nonthinking_protocol
from .state_policy import (FIELDS, STATE_PROMPTS, StateGate, observation_metadata, state_fields)
from .streaming_actor import observation_snapshot, validate_candidate
from .streaming_audit import restore
from .streaming_report import service_provenance


CONTROLS = ('repeat', 'time_only', 'count_only', 'static_growth', 'real_growth')


def sha(path):
    return hashlib.sha256(recorded_path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(recorded_path(path).read_text())


def control_prefix(encoded, frames, max_frames, n, control):
    """Each synthetic arm changes only its declared input components.

    count_only: duplicate PNG count and truthful count text; freeze time text.
    time_only: fixed one-image request, alter only collection-time text.
    static_growth: chronological metadata and repeated birth PNG.
    real_growth: original chronological PNG prefix and metadata.
    """
    if control not in CONTROLS or not 1 <= n <= len(frames) or len(encoded) != len(frames):
        raise ValueError('invalid fixed-frame control')
    birth = observation_metadata(frames[:1], max_frames)
    current = observation_metadata(frames[:n], max_frames)
    if control == 'repeat':
        return encoded[:1], birth
    if control == 'time_only':
        return encoded[:1], dict(birth, elapsed_seconds=current['elapsed_seconds'])
    if control == 'count_only':
        return [encoded[0]] * n, dict(current, elapsed_seconds=0.)
    return ([encoded[0]] * n if control == 'static_growth' else encoded[:n]), current


def official_module(benchmark):
    spec = importlib.util.spec_from_file_location('state_diagnostic_official', benchmark/'agent.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    tree = ast.parse((benchmark/'main_threaded.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'validate_tool_args')
    scope = {'TOOLS': official.TOOLS}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<official validator>', 'exec'), scope)
    return official, scope['validate_tool_args']


def describe(response, validator):
    valid, error = validate_candidate(response, validator)
    message = candidate_message(response)
    try:
        fields = {name: message['content'][a:b] for name, a, b in state_fields(message['content'])}
        state_valid = True
    except ValueError as exc:
        fields, state_valid = {}, False
        error = str(exc)
    calls = message['tool_calls']
    return dict(valid=valid and state_valid and bool(calls), validation_error=error,
                state_valid=state_valid, fields=fields, content=message['content'],
                tools=[c['function'] for c in calls],
                completion_tokens=len(response['choices'][0].get('token_ids') or []))


def run(args):
    provenance = service_provenance([args.base_url])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    official, validator = official_module(args.benchmark.resolve())
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    http = requests.Session()
    http.trust_env = False
    response = http.get(args.base_url.rstrip('/')+'/livestar/info', timeout=30)
    response.raise_for_status()
    endpoint = response.json()
    if endpoint['model']['speculative_decoding'].get('method') is not None:
        raise ValueError('State diagnostics require ordinary decoding')
    if args.model not in endpoint['model']['served_name']:
        raise ValueError('Served model mismatch')
    if Path(endpoint['model']['path']).resolve() != args.model_path.resolve():
        raise ValueError('Tokenizer checkpoint does not match service')
    fixtures = load(args.source)['fixtures']
    if args.task_ids:
        fixtures = [f for f in fixtures if f['task_id'] in args.task_ids]
        if {f['task_id'] for f in fixtures} != set(args.task_ids):
            raise ValueError('Unknown fixture selection')
    frozen = []
    for f in fixtures:
        source = recorded_path(f['source'])
        frames = load(source/'consumer.json')['frames']
        frozen.append(dict(task_id=f['task_id'], source=str(source),
            snapshot_sha256=sha(source/'snapshot.json'), consumer_sha256=sha(source/'consumer.json'),
            job_sha256=sha(source/'job.json'),
            frames=[dict(path=r['path'], sha256=r['sha256']) for r in frames]))
    sources = {p.name: sha(p) for p in Path(__file__).parent.glob('*.py')}
    for p in Path(__file__).parent.glob('*.py'):
        target = out/'source_snapshot'/p.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    write_json(out/'protocol.json', dict(
        source=str(args.source.resolve()), source_sha256=sha(args.source), fixtures=frozen,
        policies={p: STATE_PROMPTS[p] for p in args.policies}, styles=args.styles,
        controls=CONTROLS, prefix_lengths='2, 4, full (deduplicated)',
        scope='fixed PNG diagnostic; no browser, execution, task score or calibrated threshold',
        labels='unlabelled; static controls are not automatically negatives',
        score='max field mean NLL rise from birth; never rearm during a control sequence',
        **greedy_sampling(), **nonthinking_protocol(), max_tokens=512,
        service_provenance=provenance, endpoint=endpoint, wrapper_sha256=sources,
        official_sha256={n: sha(args.benchmark/n) for n in ('agent.py', 'main_threaded.py')},
        started_unix=time.time()))
    response = http.post(args.base_url.rstrip('/')+'/livestar/cache/clear', json=dict(
        schema_version=endpoint['schema_version'], request_id=out.name,
        reason='fixed state diagnostic boundary', multimodal=True), timeout=120)
    response.raise_for_status()
    write_json(out/'cache_clear.json', response.json())
    if not response.json()['success']:
        raise RuntimeError('Cache clear failed')
    results = []
    for fixture in frozen:
        source = recorded_path(fixture['source'])
        for name in ('snapshot', 'consumer', 'job'):
            if sha(source/(name+'.json')) != fixture[name+'_sha256']:
                raise ValueError('Source changed before use')
        snapshot = restore(load(source/'snapshot.json'))
        frames = load(source/'consumer.json')['frames']
        encoded = []
        for frame in frames:
            if sha(frame['path']) != frame['sha256']:
                raise ValueError('PNG hash changed')
            encoded.append(base64.b64encode(recorded_path(frame['path']).read_bytes()).decode())
        max_frames = load(source/'job.json')['watch']['requested_frame_count']
        agent = official.GUIAgent(None, keep_reasoning=False)
        agent.history = snapshot['history']
        calls = [SimpleNamespace(id=c['id']) for c in snapshot['tool_calls']]

        def messages(images):
            return observation_snapshot(agent, calls, snapshot['previous_results'], images)

        for policy in args.policies:
            for style in args.styles:
                directory = out/'tasks'/fixture['task_id']/'actor_steps'/(policy+'_'+style)
                backend = ActionBackend(args.base_url, args.model, tokenizer, state_policy=True,
                    gate_kind='state', state_policy_version=policy, observation_style=style)
                first_images, first_meta = control_prefix(encoded, frames, max_frames, 1, 'repeat')
                first = backend.request(messages(first_images), official.TOOLS, directory, 'generate',
                                        0, observation=first_meta)
                result = dict(task_id=fixture['task_id'], policy=policy, style=style,
                              birth=describe(first, validator), scores=[], generations=[])
                if result['birth']['state_valid']:
                    base = backend.request(messages(first_images), official.TOOLS, directory, 'rearm',
                                           0, first, observation=first_meta)
                    gate = StateGate(0.)
                    gate.arm(0, base)
                    for n in sorted({min(2, len(frames)), min(4, len(frames)), len(frames)}):
                        for control in CONTROLS:
                            images, metadata = control_prefix(encoded, frames, max_frames, n, control)
                            score = backend.request(messages(images), official.TOOLS, directory, 'gate',
                                                    n-1, first, observation=metadata)
                            result['scores'].append(dict(n=n, control=control,
                                field_rises=dict(zip(FIELDS, gate.field_rises(score))),
                                statistic=gate.decide(score).statistic,
                                request_index=len(backend.records)-1))
                # Fresh decisions expose format/behavior failures that gate
                # statistics cannot repair, including an incorrect birth state.
                for control, phase, n in [('repeat', 'ongoing', 1), ('static_growth', 'complete', len(frames)),
                                           ('real_growth', 'ongoing', len(frames)),
                                           ('real_growth', 'complete', len(frames))]:
                    images, metadata = control_prefix(encoded, frames, max_frames, n, control)
                    metadata = dict(metadata, phase=phase)
                    generated = backend.request(messages(images), official.TOOLS, directory, 'generate',
                                                n-1, observation=metadata)
                    result['generations'].append(dict(control=control, phase=phase,
                        **describe(generated, validator), request_index=len(backend.records)-1,
                        birth_tokens_equal=first['choices'][0].get('token_ids') == generated['choices'][0].get('token_ids')))
                result.update(requests=len(backend.records),
                    generation_seconds=sum(r['request_seconds'] for r in backend.records if r['kind']=='generate'),
                    score_seconds=sum(r['request_seconds'] for r in backend.records if r['kind']!='generate'))
                write_json(directory/'diagnostic.json', result)
                results.append(result)
                write_json(out/'results.json', results)
                print(json.dumps(dict(task=fixture['task_id'], policy=policy, style=style,
                    birth_valid=result['birth']['valid'], birth_tools=result['birth']['tools'],
                    requests=result['requests']), ensure_ascii=False), flush=True)
    unchanged = all(sha(Path(__file__).parent/n) == value for n, value in sources.items())
    write_json(out/'summary.json', dict(complete=True, source_unchanged=unchanged,
        cases=len(results), requests=sum(r['requests'] for r in results),
        valid_generations=sum(g['valid'] for r in results for g in [r['birth'], *r['generations']]),
        generations=sum(1+len(r['generations']) for r in results),
        calibrated_threshold=None, finished_unix=time.time()))
    if not unchanged:
        raise RuntimeError('Diagnostic sources changed during run')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Saved calibration.json fixture manifest')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--task-ids', nargs='+')
    parser.add_argument('--policies', nargs='+', choices=tuple(STATE_PROMPTS), default=list(STATE_PROMPTS))
    parser.add_argument('--styles', nargs='+', choices=('detailed', 'phase'), default=['detailed'])
    run(parser.parse_args())


if __name__ == '__main__':
    main()
