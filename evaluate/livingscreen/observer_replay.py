"""Export real LivingScreen observer requests and replay them on B/lookup.

This is a fixed-input diagnostic, separate from the official closed-loop score.
Image files are portable; prompt tokens, sampling and watch cache boundaries stay
frozen. Uses the existing temporal benchmark transport and timing implementation.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from .recorded import recorded_path
import shutil
from types import SimpleNamespace

from .livestar_model import validate_observer
from .native_model import write_json


def export(run, destination):
    run, destination = recorded_path(run).resolve(), Path(destination).resolve()
    protocol = json.loads((run/'protocol.json').read_text())
    audit = json.loads((run/'adapter_audit.json').read_text())
    if protocol['method'] != 'B' or not audit['passed'] or not audit['complete']:
        raise ValueError('export requires a complete, audited ordinary-B run')
    identities = sorted(run.glob('observer_*.json'))
    identity = json.loads(identities[0].read_text())
    destination.mkdir(parents=True, exist_ok=False)
    (destination/'images').mkdir()
    rows = []
    for task_id in protocol['task_ids']:
        for summary_path in sorted((run/'tasks'/task_id).glob('observer/*/summary.json')):
            summary = json.loads(summary_path.read_text())
            if not summary['complete']:
                continue
            for source in sorted((summary_path.parent/'requests').glob('*.json')):
                item = json.loads(source.read_text())
                if 'error' in item:
                    raise ValueError('cannot export a failed observer request')
                images = []
                for frame in item['images']:
                    src = recorded_path(frame['path'])
                    digest = hashlib.sha256(src.read_bytes()).hexdigest()
                    if digest != frame['sha256']:
                        raise ValueError('frame bytes changed: ' + str(src))
                    relative = 'images/' + digest + '.png'
                    if not (destination/relative).exists():
                        shutil.copyfile(src, destination/relative)
                    images.append(dict(uuid=digest, path=relative))
                output = item['outputs'][0]
                rows.append(dict(type='request', video_id=task_id+'/'+summary_path.parent.name,
                    kind=item['kind'], frame_index=item['frame_index'], source_request=str(source),
                    request=dict(schema_version=1, token_ids=item['token_ids'],
                                 images=images, sampling=item['sampling']),
                    expected_prompt_ids=item['expected_ids'], baseline_output_ids=output['token_ids'],
                    baseline_finish_reason=output['finish_reason'], temporal_draft_ids=[]))
    if not rows:
        raise ValueError('no observer requests to export')
    header = dict(type='header', schema='livingscreen_observer_replay_v1',
                  server_info=identity['info'], source_protocol=protocol,
                  source_protocol_sha256=hashlib.sha256((run/'protocol.json').read_bytes()).hexdigest(),
                  requests=len(rows), clips=len({r['video_id'] for r in rows}))
    with (destination/'corpus.jsonl').open('x') as stream:
        for row in [header, *rows, dict(type='complete')]:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    print(json.dumps(dict(requests=len(rows), clips=header['clips'], destination=str(destination))))


def run(args):
    from .streaming_report import service_provenance
    provenance = service_provenance([args.base_url])
    from backends.vllm_http import EngineCache, ExperimentLock, VLLMHttpClient, experiment
    from evaluate.vllm_eval.benchmark_temporal import model_contract, arm_cache, replay, summarize
    corpus = recorded_path(args.corpus).resolve()
    raw = corpus.read_bytes()
    items = [json.loads(line) for line in raw.splitlines()]
    if (items[0].get('schema') != 'livingscreen_observer_replay_v1'
            or items[-1].get('type') != 'complete'):
        raise ValueError('incomplete or unsupported corpus')
    header, rows = items[0], copy.deepcopy(items[1:-1])
    checked = set()
    for row in rows:
        for part in row['request']['images']:
            path = (corpus.parent/part['path']).resolve(strict=True)
            if path not in checked:
                if hashlib.sha256(path.read_bytes()).hexdigest() != part['uuid']:
                    raise ValueError('fixture image hash changed')
                checked.add(path)
            part['path'] = str(path)
    client = VLLMHttpClient(args.base_url, timeout=600)
    info = client.connect()
    validate_observer(info, args.method)
    expected, actual = model_contract(header['server_info']), model_contract(info)
    # Checkpoint paths may differ across hosts; verify all exposed runtime,
    # model, processor, and cache fields instead.
    expected.pop('path')
    actual.pop('path')
    if expected != actual:
        differing = [k for k in expected if expected[k] != actual.get(k)]
        raise ValueError('service contract differs from corpus: ' + str(differing))
    engine = SimpleNamespace(transport=client, cache=EngineCache(client),
                             session_lock=ExperimentLock(info['server_instance_id']))
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    arm = 'plain' if args.method == 'B' else 'lookup'
    write_json(out/'run_config.json', dict(method=args.method, corpus_sha256=hashlib.sha256(raw).hexdigest(),
        service_provenance=provenance,
        server_info=info, repetitions=3, warmup=1, image_transport='uuid_reuse',
        cache_boundary='fresh per repetition and per watch',
        basis='fixed B requests; no closed-loop quality or token-equivalence claim'))
    results = []
    with experiment(engine, 'livingscreen-observer-replay'):
        with arm_cache(engine, 'warmup'):
            replay(engine, rows, arm, -1, reuse_mm_uuids=True)
        with (out/'requests.jsonl').open('x') as stream:
            for repetition in range(3):
                with arm_cache(engine, 'repeat:%d' % repetition):
                    measured = replay(engine, rows, arm, repetition, reuse_mm_uuids=True)
                for row, result in zip(rows, measured):
                    result['finish_matches_B'] = result['finish_reason'] == row['baseline_finish_reason']
                    stream.write(json.dumps(result)+'\n')
                stream.flush()
                results.extend(measured)
    report = summarize(results)
    report['finish_mismatches'] = sum(not r['finish_matches_B'] for r in results)
    write_json(out/'summary.json', report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    exporter = commands.add_parser('export')
    exporter.add_argument('--run', required=True, type=Path)
    exporter.add_argument('--out', required=True, type=Path)
    runner = commands.add_parser('run')
    runner.add_argument('--corpus', required=True, type=Path)
    runner.add_argument('--base-url', required=True)
    runner.add_argument('--method', required=True, choices=('B', 'lookup'))
    runner.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export(args.run, args.out)
    else:
        run(args)


if __name__ == '__main__':
    main()
