"""Independent saved-trace audit of causal inputs and one-shot streaming actions."""
import argparse
import ast
import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

from .recorded import recorded_path
from types import SimpleNamespace

from .action_model import candidate_message
from .native_model import archive_media, write_json
from .sampling import sampling_matches, thinking_matches, audit_messages, response_thinking_matches
from .state_policy import (STATE_PROMPTS, STATE_PREFIX, state_messages, observation_metadata,
                           prefix_draft, state_fields, native_stream_messages)
from .visual_memory import VisualMemoryPolicy, project_images, watch_scores
from .watch_media import WATCH_MEDIA_PROTOCOL, render_watch_media


def load(path):
    return json.loads(recorded_path(path).read_text())


def restore(value):
    if isinstance(value, dict):
        if 'frame_sequence' in value and 'data_url_header' in value:
            return value['data_url_header'] + ','.join(
                restore(frame).split(',', 1)[1] for frame in value['frame_sequence'])
        if 'artifact' in value and 'data_url_header' in value:
            raw = recorded_path(value['artifact']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != value['sha256']:
                raise ValueError('media hash changed: '+value['artifact'])
            return value['data_url_header']+base64.b64encode(raw).decode()
        return {k:restore(v) for k,v in value.items()}
    if isinstance(value, list):
        return [restore(v) for v in value]
    return value


def audit_run(root, output=None):
    if output is not None and Path(output).exists():
        raise FileExistsError(output)
    root = recorded_path(root).resolve()
    protocol, report = load(root/'protocol.json'), load(root/'report.json')
    if protocol.get('watch_memory'):
        raise ValueError('latest-watch STM is not supported by the legacy trace audit; use --skip-audit')
    state_version = protocol.get('action_policy', {}).get('policy')
    state_policy = state_version in STATE_PROMPTS
    native_stream = protocol.get('action_policy', {}).get('integration') == 'native_stream'
    native_harness = protocol.get('action_policy', {}).get('integration') == 'native_harness'
    watch_media = protocol.get('watch_media_context')
    if watch_media and (not native_harness or watch_media != WATCH_MEDIA_PROTOCOL):
        raise ValueError('unknown harness watch media context')
    task_drafts = protocol.get('action_policy', {}).get('draft_policy') == 'task_previous_output_v1'
    if task_drafts and not native_harness:
        raise ValueError('task-wide drafts require native_harness')
    visual_memory = VisualMemoryPolicy.from_protocol(protocol['visual_memory']) if protocol.get('visual_memory') else None
    if visual_memory and not native_harness:
        raise ValueError('STM visual history requires native_harness')
    temporal = protocol.get('method') == 'actor_temporal'
    spec = importlib.util.spec_from_file_location('frozen_streaming_official_agent', root/'source_snapshot/benchmark/agent.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    tree=ast.parse((root/'source_snapshot/benchmark/main_threaded.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_tool_args')
    scope={'TOOLS':official.TOOLS}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<frozen validator>','exec'),scope)
    validate=scope['validate_tool_args']
    failures, checked_requests, checked_frames, checked_jobs = [], 0, 0, 0
    def check(ok, tid, message):
        if not ok:
            failures.append(dict(task_id=tid, detail=message))
    for row in report['tasks']:
        tid = row['task_id']; task = root/'tasks'/tid
        if not (task/'history.json').exists():
            check(row['error'], tid, 'missing history without error'); continue
        history = load(task/'history.json')
        ai = [i for i,m in enumerate(history) if m['role']=='assistant']
        watches = load(task/'watches.json') if (task/'watches.json').exists() else []
        executions = load(task/'executions.json') if (task/'executions.json').exists() else []
        job_paths = sorted(task.glob('actor_steps/*/job.json'))
        # Derive memory scores from completed request records in job order,
        # never from the saved selection or snapshot's claimed score metadata.
        scores, scores_before_job = {}, {}
        if visual_memory:
            for job_path in job_paths:
                directory = job_path.parent
                scores_before_job[str(directory)] = copy.deepcopy(scores)
                job = load(job_path)
                if job['kind'] == 'watch' and not job.get('error'):
                    snapshot = load(directory/'snapshot.json')
                    mi = len(snapshot['history']) + len(snapshot['previous_results'])
                    records = [load(p) for p in sorted((directory/'internal_requests').glob('*.json'))]
                    scores[str(mi)] = watch_scores(records)
        keys = [(e['step'],e['call_index']) for e in executions]
        check(len(keys)==len(set(keys)),tid,'action executed twice')
        check(keys==sorted(keys),tid,'tool execution order changed')
        for step,index in enumerate(ai):
            expected=[]
            for ci,call in enumerate(history[index].get('tool_calls') or []):
                try:
                    args=json.loads(call['function']['arguments'])
                    if not isinstance(args,dict) or not validate(call['function']['name'],args)[0]: break
                except (ValueError,TypeError): break
                expected.append((step,ci))
            actual=[k for k in keys if k[0]==step]
            check(actual==expected or (row['error'] and expected[:len(actual)]==actual),tid,'valid tools omitted from execution')
        for e in executions:
            check(e['step']<30 and e['step']<len(ai),tid,'action exceeded official decision budget')
            call = history[ai[e['step']]]['tool_calls'][e['call_index']]
            check(call['id']==e['tool_call_id'] and call['function']['name']==e['function']
                  and json.loads(call['function']['arguments'])==e['arguments'],tid,'executed action differs from committed batch')
        for path in sorted((task/'requests').glob('*.json')):
            outer = load(path); i=outer['index']
            check(i<len(ai),tid,'committed response absent from official history')
            if i>=len(ai): continue
            agent = official.GUIAgent(None, keep_reasoning=protocol.get("keep_reasoning", True))
            agent.history = history[:ai[i]]
            if visual_memory:
                raw = restore(agent.history)
                active = len(raw)-1 if outer['kind'] == 'watch' else None
                selection = visual_memory.select(raw, active_tool_index=active,
                    scores=scores_before_job[outer['directory']])
                check(outer.get('visual_selection') == selection, tid, 'STM committed selection mismatch')
                check(load(recorded_path(outer['directory'])/'job.json').get('visual_selection') == selection,
                      tid, 'STM job selection mismatch')
                expected = archive_media(project_images(raw, selection), task)
            else:
                expected = agent._filter_messages()
            if watch_media:
                expected = render_watch_media(expected)
            check(outer['request']['messages']==audit_messages(protocol, expected),tid,'official history filter mismatch')
            check(outer['committed_tool_calls']==history[ai[i]]['tool_calls'],tid,'batch changed at commit')
        task_draft, previous_generation_end = None, None
        for path in job_paths:
            job=load(path); directory=path.parent; checked_jobs+=1
            records=[load(p) for p in sorted((directory/'internal_requests').glob('*.json'))]
            check(len(records)==job['internal_requests'],tid,'internal request cost omitted')
            if job['kind']=='watch':
                w=next(w for w in watches if w['job_directory']==str(directory))
                if native_stream and w.get('mp4_path'):
                    raw=recorded_path(w['mp4_path']).read_bytes()
                    check(hashlib.sha256(raw).hexdigest()==w['mp4_sha256'],tid,'native watch MP4 hash changed')
                    tool=next((m for m in history if m.get('tool_call_id')==w['tool_call_id']),None)
                    check(tool is not None,tid,'native watch feedback missing')
                    if tool is not None:
                        expected=archive_media('data:video/mp4;base64,'+base64.b64encode(raw).decode(),task)
                        actual=[p['video_url']['url'] for p in tool['content'] if p['type']=='video_url']
                        check(actual==[expected],tid,'native formal feedback differs from captured MP4')
                if not w['early_eligible']:
                    check(not records and not job['committed'],tid,'restricted watch produced a candidate')
                    continue
                consumer=load(directory/'consumer.json')
                frames=consumer['frames']; traces=consumer['traces']
                checked_frames+=len(frames)
                check(not consumer['cancelled'] or row['error'],tid,'cancellation not surfaced as error')
                check([t['frame_index'] for t in traces]==list(range(len(traces))),tid,'frame FIFO order changed')
                check(w['frame_count']==len(frames),tid,'capture count changed')
                check(w['uncollected_frames']==w['requested_frame_count']-len(frames),tid,'uncollected frame accounting')
                consumed = len(frames) if native_harness and consumer.get('completion') else len(traces)
                check(w['unconsumed_frames']==list(range(consumed,len(frames))),tid,'unconsumed frame accounting')
                snapshot=restore(load(directory/'snapshot.json'))
                check(archive_media(snapshot['history'],task)==history[:w['history_before_length']],tid,'precompute snapshot changed prior history')
                if visual_memory:
                    score_history = scores_before_job[str(directory)]
                    check(snapshot.get('visual_scores') == score_history, tid, 'STM score history changed')
                    agent = official.GUIAgent(None, keep_reasoning=False)
                    agent.history = copy.deepcopy(snapshot['history'])
                    calls = [SimpleNamespace(id=c['id']) for c in snapshot['tool_calls']]
                    agent.add_tool_responses(calls, [*snapshot['previous_results'], ([], 'frames')])
                    frozen_selection = visual_memory.select(agent.history,
                        active_tool_index=len(agent.history)-1, scores=score_history)
                    check(snapshot.get('visual_selection') == frozen_selection,
                          tid, 'STM watch snapshot selection mismatch')
                    check(job.get('visual_selection') == frozen_selection,
                          tid, 'STM frozen watch selection mismatch')
                all_encoded=[]
                for f in frames:
                    raw=recorded_path(f['path']).read_bytes()
                    check(hashlib.sha256(raw).hexdigest()==f['sha256'],tid,'PNG hash changed')
                    check(f['captured_unix']<=f['published_unix'],tid,'frame published before capture')
                    all_encoded.append(base64.b64encode(raw).decode())
                previous=None
                confirmations=[]
                for r in records:
                    idx=r['frame_index']
                    check(all(f['published_unix']<=r['request_started_unix'] for f in frames[:idx+1]),tid,'request observed future frame')
                    agent=official.GUIAgent(None, keep_reasoning=protocol.get("keep_reasoning", True)); agent.history=copy.deepcopy(snapshot['history'])
                    calls=[SimpleNamespace(id=c['id']) for c in snapshot['tool_calls']]
                    agent.add_tool_responses(calls,[*snapshot['previous_results'],(all_encoded[:idx+1],'frames')])
                    expected=(project_images(agent.history, frozen_selection) if visual_memory
                              else agent._filter_messages())
                    if watch_media:
                        expected = render_watch_media(expected)
                    if r['kind']!='generate':
                        check(previous is not None,tid,'score has no candidate')
                        expected.append(candidate_message(previous))
                    confirming=bool(r.get('native_confirmation'))
                    check(not confirming or native_stream,tid,'unexpected native confirmation')
                    if confirming: confirmations.append(r)
                    if native_harness:
                        observation=r.get('observation')
                        check(observation is not None,tid,'harness request lacks causal observation metadata')
                        if observation is not None:
                            check(observation['phase'] in ('ongoing','complete'),tid,'invalid harness observation phase')
                            check(observation==observation_metadata(frames[:idx+1],w['requested_frame_count'],observation['phase']),
                                  tid,'harness observation metadata changed')
                            if observation['phase']=='complete':
                                check(idx+1==len(frames) and w['capture_ended_unix']<=r['request_started_unix'],
                                      tid,'harness completion saw unfinished observation')
                    if state_policy:
                        observation=r.get('observation')
                        check(observation is not None,tid,'state watch lacks observation status')
                        if observation is not None:
                            check(observation['phase'] in ('ongoing','complete'),tid,'invalid observation phase')
                            check(observation==observation_metadata(frames[:idx+1],w['requested_frame_count'],observation['phase']),tid,'observation timing metadata changed')
                            if observation['phase']=='complete':
                                check(idx+1==len(frames) and w['capture_ended_unix']<=r['request_started_unix'],tid,'completion request used unfinished observation')
                        # Transform official history before adding the candidate,
                        # exactly as the request boundary does.
                        if r['kind']!='generate': expected.pop()
                        expected=(native_stream_messages(expected,observation) if confirming else
                                  state_messages(expected,observation,policy_version=state_version))
                        if r['kind']!='generate': expected.append(candidate_message(previous))
                        elif not confirming: expected.append(dict(role='assistant',content=STATE_PREFIX))
                    expected=audit_messages(protocol, expected)
                    check(r['request']['messages']==archive_media(expected,task),tid,'streaming request changed history or frame prefix')
                    draft=r['request'].get('vllm_xargs',{}).get('livestar_temporal_draft')
                    previous_valid=False
                    if previous is not None:
                        from .streaming_actor import validate_candidate
                        previous_valid=validate_candidate(previous,validate)[0]
                        if state_policy and previous_valid:
                            try: state_fields(candidate_message(previous)['content'])
                            except ValueError: previous_valid=False
                            previous_valid=previous_valid and bool(candidate_message(previous)['tool_calls'])
                    expected_draft=prefix_draft(previous) if temporal and r['kind']=='generate' and previous_valid and not confirming else None
                    if not task_drafts:
                        check(draft==expected_draft,tid,'draft does not match previous valid raw candidate')
                    if r['kind']=='generate' and not r.get('error') and not confirming: previous=r['response']
                if native_stream:
                    check(len(confirmations)<=1,tid,'more than one native confirmation per watch')
                    if not job.get('committed') and not job.get('invalidated') and not row['error']:
                        check(w['frame_count']==w['requested_frame_count'] and w.get('native_fallback'),
                              tid,'native fallback omitted requested frames')
                check(not job.get('committed') or (not consumer['cancelled'] and not consumer['error']),tid,'invalid asynchronous result committed')
                if job.get('committed'):
                    check(w['ended_unix']<=job['committed_unix'],tid,'commit preceded actual watch result')
                    if native_stream:
                        from .streaming_actor import tool_signature, validate_candidate
                        check(len(confirmations)==1,tid,'early native action lacks one confirmation')
                        confirmation=confirmations[-1] if confirmations else {}
                        check(not confirmation.get('error') and bool(consumer.get('native_confirmation',{}).get('accepted')),
                              tid,'failed native confirmation committed')
                        if 'response' in confirmation:
                            native_response=confirmation['response']
                            check(validate_candidate(native_response,validate)[0],tid,'incomplete native confirmation committed')
                            check(tool_signature(native_response)==tool_signature(previous),tid,'native confirmation disagreed with observer')
                            check(job['response']['choices'][0]['message']==native_response['choices'][0]['message'],
                                  tid,'observer state leaked into native commit')
                            check(confirmation['ended_unix']<=w['capture_ended_unix'],tid,'late confirmation bypassed native cap decision')
                    else:
                        check(job['response']['choices'][0]['message']==previous['choices'][0]['message'],tid,'committed candidate differs from generation')
                    calls=job['committed_tool_calls']
                    check(all(validate(c['function']['name'],json.loads(c['function']['arguments']))[0] for c in calls),tid,'invalid streaming batch committed')
                    if w['end_reason']=='candidate_ready':
                        check(any(c['function']['name']!='watch' for c in calls),tid,'pure-watch candidate caused early action')
                    if (state_policy and not native_stream or native_harness) and w['end_reason']=='observation_cap':
                        check(consumer.get('completion') is not None and records[-1].get('observation',{}).get('phase')=='complete',tid,'observation ended without a fresh decision')
                    watch_tool_index=next((i for i,m in enumerate(history) if m.get('tool_call_id')==w['tool_call_id']),None)
                    check(watch_tool_index is not None and watch_tool_index<ai[job['chat_index']],tid,'watch feedback missing before next commit')
                    if watch_tool_index is not None and not native_stream:
                        actual=[p['image_url']['url'] for p in history[watch_tool_index]['content'] if p['type']=='image_url']
                        expected=[archive_media('data:image/png;base64,'+f,task) for f in all_encoded]
                        check(actual==expected,tid,'formal feedback omitted captured frames')
                    next_actions=[e for e in executions if e['step']==job['chat_index']]
                    check(all(e['started_unix']>=job['committed_unix'] for e in next_actions),tid,'action executed before commit')
            else:
                if job.get('committed'):
                    outer=load(task/'requests'/('%03d.json'%job['chat_index']))
                    expected=outer['request']['messages']
                    if state_policy and not native_stream:
                        expected=state_messages(expected,policy_version=state_version)+[dict(role='assistant',content=STATE_PREFIX)]
                    check(len(records)==1 and records[0]['request']['messages']==expected,tid,'ordinary request modified input')
                    if not task_drafts:
                        check(not records[0]['request'].get('vllm_xargs'),tid,'ordinary decision reused a watch draft')
            for r in records:
                checked_requests+=1; p=r['request']; generating=r['kind']=='generate'
                if task_drafts:
                    expected_draft = task_draft if temporal and generating else None
                    expected_extra = {'livestar_temporal_draft': expected_draft} if expected_draft else None
                    check(p.get('vllm_xargs') == expected_extra, tid,
                          'task draft differs from previous completed generation')
                    if generating:
                        check(previous_generation_end is None or previous_generation_end <= r['request_started_unix'],
                              tid, 'task draft used before previous generation completed')
                        task_draft = None
                        previous_generation_end = r['ended_unix']
                        if 'response' in r and not r.get('error'):
                            try:
                                task_draft = prefix_draft(r['response'])
                            except ValueError:
                                pass
                check(p['tools']==official.TOOLS and p['tool_choice']=='auto',tid,'tool schema changed')
                if native_harness:
                    check(not r.get('state_policy_version') and not r.get('native_confirmation'),
                          tid,'harness used a state or confirmation actor')
                    if generating:
                        check(not p.get('continue_final_message'),tid,'harness injected an assistant prefill')
                check(sampling_matches(protocol,p,score=not generating)
                      and p['max_tokens']==(protocol['max_tokens'] if generating else 1)
                      and p['seed']==protocol['seed'] and thinking_matches(protocol,p),tid,'sampling changed')
                if generating and 'response' in r and not r.get('error'):
                    check(response_thinking_matches(protocol,r['response']),tid,'unexpected reasoning output')
                    state_request=state_policy and (not native_stream or
                        (job['kind']=='watch' and not r.get('native_confirmation')))
                    if state_request:
                        check(p.get('add_generation_prompt') is False and p.get('continue_final_message') is True,
                              tid,'state generation prefix not continued')
                        raw=copy.deepcopy(r.get('raw_message',{}))
                        raw['content']=STATE_PREFIX+(raw.get('content') or '')
                        check(r.get('response_content_prefix')==STATE_PREFIX and raw==r['response']['choices'][0]['message'],
                              tid,'state content differs from raw continuation plus fixed syntax prefix')
                if not generating:
                    check(p['prompt_logprobs']==0 and p['add_generation_prompt'] is False,tid,'score not teacher forced')
        check(row['actor_internal_requests']==sum(load(p)['internal_requests'] for p in task.glob('actor_steps/*/job.json')),tid,'report dropped unused work')
    result=dict(passed=not failures,complete=report['complete'],checked_tasks=report['completed'],
                checked_internal_requests=checked_requests,checked_captured_frames=checked_frames,
                checked_jobs=checked_jobs,execution_errors=report['task_macro']['errors'],failures=failures)
    write_json(Path(output) if output is not None else root/'streaming_audit.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('run'); parser.add_argument('--out', type=Path, required=True, help='New audit output; preserve frozen run artifacts'); args=parser.parse_args()
    result=audit_run(args.run, args.out); print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 1)
