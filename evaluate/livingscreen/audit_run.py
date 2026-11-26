"""Audit saved native, caption bridge and direct action requests."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

from .recorded import recorded_path

from .native_model import write_json
from .sampling import sampling_matches, thinking_matches, audit_messages, response_thinking_matches


def audit_run(root, output=None):
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    root = recorded_path(root).resolve()
    protocol = json.loads((root/'protocol.json').read_text())
    report = json.loads((root/'report.json').read_text())
    spec = importlib.util.spec_from_file_location('living_screen_frozen_agent', root/'source_snapshot/benchmark/agent.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    failures, checked, clips, reuse = [], 0, 0, 0
    media_checked = set()
    def check(condition, task_id, detail):
        if not condition:
            failures.append(dict(task_id=task_id, detail=detail))
    for row in report['tasks']:
        tid = row['task_id']
        directory = root/'tasks'/tid
        history_path = directory/'history.json'
        if not history_path.exists():
            check(row['error'], tid, 'missing history without recorded error')
            continue
        history = json.loads(history_path.read_text())
        assistant_indices = [i for i, m in enumerate(history) if m['role'] == 'assistant']
        for f in sorted((directory/'requests').glob('*.json')):
            request = json.loads(f.read_text())
            i = request['index']
            endpoint = assistant_indices[i] if i < len(assistant_indices) else len(history)
            agent = official.GUIAgent(None, use_video=True, keep_reasoning=protocol.get("keep_reasoning", True),
                                      use_summary=False, keep_tool_rounds=1)
            agent.history = history[:endpoint]
            original = audit_messages(protocol, agent._filter_messages())
            expected = copy.deepcopy(original)
            if protocol.get('native_video_format') == 'internvl_frames':
                from .internvl_native import restore_media, video_messages
                from .native_model import archive_media
                converted, replacements = video_messages(restore_media(original), directory)
                expected = archive_media(converted, directory)
                check(request['request'].get('spaces_between_special_tokens') is False,
                      tid, 'InternLM special-token serialization changed')
                check(request.get('native_video_replacements') == replacements, tid, 'native video conversion differs')
                if replacements:
                    watches = json.loads((directory/'watches.json').read_text())
                    for replacement in replacements:
                        check(any(w.get('mp4_sha256') == replacement['mp4_sha256']
                                  and w['frame_count'] == replacement['frame_count']
                                  and w['ended_unix'] <= request['request_started_unix'] for w in watches),
                              tid, 'native video omitted frames or consumed an unfinished watch')
                        clips += 1
            direct = protocol.get('method') in ('actor_A', 'actor_lookup')
            if direct:
                step = directory/'actor_steps'/('%03d' % i)
                internals = [json.loads(p.read_text()) for p in sorted((step/'internal_requests').glob('*.json'))]
                check(len(internals) == request['internal_requests'], tid, 'internal request count differs')
                for inner in internals:
                    p = inner['request']
                    generating = inner['kind'] == 'generate'
                    check(p['tools'] == official.TOOLS and p['tool_choice'] == 'auto', tid, 'internal tools changed')
                    check(thinking_matches(protocol, p)
                          and p['seed'] == protocol['seed'], tid, 'internal thinking/seed changed')
                    check(sampling_matches(protocol, p, score=not generating)
                          and p['max_tokens'] == (protocol['max_tokens'] if generating else 1),
                          tid, 'internal actor sampling changed')
                    if generating and 'response' in inner and not inner.get('error'):
                        check(response_thinking_matches(protocol, inner['response']), tid, 'unexpected reasoning output')
                    if not generating:
                        check(p['prompt_logprobs'] == 0 and p['add_generation_prompt'] is False,
                              tid, 'action score was not teacher forced')
                if not request.get('mp4_sha256'):
                    check(all(r['kind'] == 'generate' and r['request']['messages'] == original
                              for r in internals), tid, 'direct screenshot request changed history')
                check(request['request']['messages'] == original, tid, 'direct actor changed official input history')
                if request.get('complete'):
                    check(request.get('committed') is True, tid, 'completed direct response was not committed')
                    final_calls = request['response']['choices'][0]['message'].get('tool_calls') or []
                    check(request.get('committed_tool_calls') == final_calls, tid, 'committed action differs from final candidate')
                    if i < len(assistant_indices):
                        check((history[assistant_indices[i]].get('tool_calls') or []) == final_calls,
                              tid, 'official executed batch differs from actor commit')
                if request.get('mp4_sha256'):
                    recording = json.loads((step/'recording/recording.json').read_text())
                    traces = request['frames']
                    if request.get('complete'):
                        check(len(traces) == recording['frame_count'], tid, 'direct actor omitted recorded frames')
                    check([t['frame_index'] for t in traces] == list(range(len(traces))), tid, 'direct actor frame order differs')
                    check(all(t['observed_frames'] == j+1 for j,t in enumerate(traces)), tid, 'noncausal action prefix')
                    watches = json.loads((directory/'watches.json').read_text())
                    check(any(w.get('mp4_sha256') == request['mp4_sha256'] and w['ended_unix'] <= request['request_started_unix']
                              for w in watches), tid, 'actor consumed an unfinished or extra watch')
                    from .action_model import frame_prefix_messages, recording_in_messages, candidate_message
                    import base64
                    # Restoring archived original data URLs creates no new observation.
                    restored = copy.deepcopy(original)
                    for m in restored:
                        if isinstance(m.get('content'),list):
                            for part in m['content']:
                                key = 'image_url' if part.get('type') == 'image_url' else 'video_url' if part.get('type') == 'video_url' else None
                                if key and isinstance(part[key]['url'],dict):
                                    media = part[key]['url']
                                    data = recorded_path(media['artifact']).read_bytes()
                                    check(hashlib.sha256(data).hexdigest() == media['sha256'], tid, 'original media changed')
                                    part[key]['url'] = media['data_url_header'] + base64.b64encode(data).decode()
                    frames = []
                    for frame in recording['frames']:
                        data = recorded_path(frame['path']).read_bytes()
                        check(hashlib.sha256(data).hexdigest() == frame['sha256'], tid, 'actor frame changed')
                        frames.append(dict(frame, data_url='data:image/png;base64,'+base64.b64encode(data).decode()))
                    location = recording_in_messages(restored)
                    previous = None
                    from .native_model import archive_media
                    for inner in internals:
                        prefix = frame_prefix_messages(restored, location, frames[:inner['frame_index']+1])
                        if inner['kind'] != 'generate':
                            check(previous is not None, tid, 'gate without pending candidate')
                            prefix.append(candidate_message(previous))
                        prefix = audit_messages(protocol, prefix)
                        check(inner['request']['messages'] == archive_media(prefix, directory), tid, 'internal actor request violated causal media/history')
                        check(inner['request']['tools'] == official.TOOLS, tid, 'internal tool schema changed')
                        if inner['kind'] == 'generate' and not inner.get('error'):
                            previous = inner['response']
                    clips += 1
            elif protocol.get('method', 'native') != 'native':
                adapter = json.loads((directory/'adapter_requests'/f.name).read_text())
                check(adapter['input'] == original, tid, 'official filtered history differs at request %d' % i)
                for replacement in adapter['replacements']:
                    mi, ci = replacement['message_index'], replacement['content_index']
                    part = original[mi]['content'][ci]
                    check(original[mi]['role'] == 'tool' and part['type'] == 'video_url', tid,
                          'replacement outside an official video tool message')
                    media = part['video_url']['url']
                    path = recorded_path(media['artifact'])
                    if path not in media_checked:
                        check(hashlib.sha256(path.read_bytes()).hexdigest() == media['sha256'], tid, 'media hash changed')
                        media_checked.add(path)
                    check(media['sha256'] == replacement['mp4_sha256'], tid, 'replacement media mismatch')
                    summary = json.loads((directory/'observer'/replacement['observer_key']/'summary.json').read_text())
                    check(summary['complete'] and summary['text'] == replacement['text'], tid, 'unverified observer output')
                    check(summary['ended_unix'] <= request['request_started_unix'], tid, 'actor consumed unfinished observation')
                    expected[mi]['content'][ci] = dict(type='text', text=replacement['text'])
                    reuse += bool(replacement['reused'])
                check(adapter['actor_input'] == expected, tid, 'adapter changed additional context')
            payload = request['request']
            check(payload['messages'] == expected, tid, 'actor transport changed expected messages')
            check(payload['tools'] == official.TOOLS, tid, 'tool schema changed')
            check(sampling_matches(protocol, payload, summary=True)
                  and payload['max_tokens'] == protocol['max_tokens'], tid, 'actor sampling changed')
            if not direct:
                check(thinking_matches(protocol, payload), tid, 'actor thinking policy changed')
                if 'response' in request and not request.get('error'):
                    check(response_thinking_matches(protocol, request['response']), tid, 'unexpected reasoning output')
            checked += 1
        for f in directory.glob('observer/*/summary.json'):
            summary = json.loads(f.read_text())
            if not summary['complete']:
                check(row['error'], tid, 'observer failed without task error')
                continue
            recording = json.loads((f.parent/'recording.json').read_text())
            traces = [json.loads(l) for l in (f.parent/'frame_trace.jsonl').read_text().splitlines()]
            check(len(traces) == recording['frame_count'] == summary['frames'], tid, 'recording frame coverage mismatch')
            check([t['frame_index'] for t in traces] == list(range(recording['frame_count'])), tid, 'frame order mismatch')
            deliveries = [json.loads(l) for l in (f.parent/'deliveries.jsonl').read_text().splitlines()]
            check(len(deliveries) == summary['fires'] and all(d['operation'] == 'append' for d in deliveries), tid, 'unexpected fold or fire count')
            watches = json.loads((directory/'watches.json').read_text())
            matches = [w for w in watches if w.get('mp4_sha256') == recording['mp4_sha256']]
            check(any(w['ended_unix'] <= summary['started_unix'] and w['frame_count'] == summary['frames'] for w in matches), tid, 'observer used unreturned/extra recording frames')
            clips += 1
    result = dict(passed=not failures, complete=report['complete'], checked_tasks=report['completed'],
                  checked_actor_requests=checked, checked_clips=clips, reused_observations=reuse,
                  execution_errors=report['task_macro']['errors'], failures=failures)
    write_json(Path(output) if output is not None else root/'adapter_audit.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path, required=True, help='New audit output; preserve frozen run artifacts')
    args = parser.parse_args()
    result = audit_run(args.run, args.out)
    print(json.dumps(result, ensure_ascii=False))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
