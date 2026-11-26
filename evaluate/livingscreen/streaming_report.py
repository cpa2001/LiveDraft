"""Metrics include every streaming job, including unused/invalidated work."""
import json
import os
from pathlib import Path

from .recorded import recorded_path
import subprocess
import time
from urllib.parse import urlparse

from .native_eval import summarize as native_summary
from .native_model import write_json
from .sampling import batch_invariant_protocol


def service_provenance(urls, batch_invariant=True):
    rows = []
    for url in urls:
        parsed = urlparse(url)
        row = dict(url=url, port=parsed.port)
        if parsed.hostname in ('127.0.0.1', 'localhost'):
            found = []
            for proc in Path('/proc').iterdir():
                if not proc.name.isdigit():
                    continue
                try:
                    argv = (proc/'cmdline').read_bytes().decode().split('\0')
                    if 'serve' not in argv or '--port' not in argv or argv[argv.index('--port')+1] != str(parsed.port):
                        continue
                    env = dict(p.split('=', 1) for p in (proc/'environ').read_bytes().decode().split('\0') if '=' in p)
                    found.append(dict(pid=int(proc.name), argv=argv,
                                      cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES'),
                                      vllm_batch_invariant=env.get('VLLM_BATCH_INVARIANT'),
                                      pythonpath=env.get('PYTHONPATH'),
                                      vllm_plugins=env.get('VLLM_PLUGINS')))
                except (OSError, UnicodeError, ValueError, IndexError):
                    continue
            if len(found) != 1 or not found[0]['cuda_visible_devices']:
                raise ValueError('Cannot establish one dedicated GPU service: '+url)
            row.update(found[0])
        rows.append(row)
    local = [r['cuda_visible_devices'] for r in rows if 'cuda_visible_devices' in r]
    if len(local) != len(set(local)):
        raise ValueError('Endpoints share visible GPUs')
    baseline = batch_invariant_protocol(rows, required=batch_invariant)
    return dict(services=rows, **baseline, captured_unix=time.time(), gpu_query=subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'], text=True).strip().splitlines())


def summarize(out, tasks, results, durations):
    report = native_summary(out, tasks, results, durations)
    for row in report['tasks']:
        task = out/'tasks'/row['task_id']
        jobs = [json.loads(p.read_text()) for p in task.glob('actor_steps/*/job.json')]
        watches = json.loads((task/'watches.json').read_text()) if (task/'watches.json').exists() else []
        executions = json.loads((task/'executions.json').read_text()) if (task/'executions.json').exists() else []
        row.update(actor_internal_requests=sum(j['internal_requests'] for j in jobs),
            action_generations=sum(j['candidate_generations'] for j in jobs),
            action_gate_scores=sum(j['gate_scores'] for j in jobs),
            action_rearm_scores=sum(j['rearm_scores'] for j in jobs),
            action_frames=sum(w['frame_count'] for w in watches),
            request_seconds=sum(j['internal_request_seconds'] for j in jobs),
            prompt_tokens=sum(j['usage'].get('prompt_tokens', 0) for j in jobs),
            completion_tokens=sum(j['usage'].get('completion_tokens', 0) for j in jobs),
            watch_count=len(watches), early_watch_count=sum(w['end_reason']=='candidate_ready' for w in watches),
            restricted_watch_count=sum(w['restriction']=='watch_not_last_in_batch' for w in watches),
            budget_restricted_watch_count=sum(w['restriction'] in ('no_next_decision_budget', 'batch_already_finished') for w in watches),
            captured_frames=sum(w['frame_count'] for w in watches),
            consumed_frames=sum(w.get('consumed_frames', 0) for w in watches),
            unconsumed_frames=sum(len(w.get('unconsumed_frames', [])) for w in watches),
            uncollected_frames=sum(w['uncollected_frames'] for w in watches),
            actual_sampling_seconds=sum(w['actual_sampling_seconds'] for w in watches),
            inference_overlap_seconds=sum(w.get('inference_overlap_seconds', 0) for w in watches),
            max_backlog=max([w.get('max_backlog', 0) for w in watches] or [0]),
            executed_tools=len(executions), invalidated_jobs=sum(bool(j.get('invalidated')) for j in jobs),
            all_jobs=len(jobs))
        # Preserve timing for each committed streaming action batch.
        row['watch_latencies'] = []
        stream_path = task/'stream.json'
        if stream_path.exists():
            stream = json.loads(stream_path.read_text())
            row['episode_stream'] = {key: value for key, value in stream.items()
                                     if key != 'events'}
            row['episode_stream']['gate_fires'] = sum(
                event['kind'] == 'gate' and event['fired']
                for event in stream['events'])
        for w in watches:
            if 'committed_unix' not in w:
                continue
            job = json.loads((recorded_path(w['job_directory'])/'job.json').read_text())
            first = next((e for e in executions if e['step']==job['chat_index']), None)
            item = {k:w[k] for k in ('tool_call_id', 'watch_return_to_commit_seconds',
                    'ready_to_commit_seconds', 'commit_frame_age_seconds', 'decision_frame_index')}
            item['watch_return_to_ready_seconds'] = w['ready_unix']-w['ended_unix']
            if first:
                item['watch_return_to_action_seconds'] = first['started_unix']-w['ended_unix']
                item['ready_to_action_seconds'] = first['started_unix']-w['ready_unix']
            row['watch_latencies'].append(item)
    fields = list(report['cost_totals'])+['watch_count', 'early_watch_count', 'restricted_watch_count',
        'budget_restricted_watch_count', 'captured_frames', 'consumed_frames', 'unconsumed_frames',
        'uncollected_frames', 'actual_sampling_seconds', 'inference_overlap_seconds', 'executed_tools', 'invalidated_jobs', 'all_jobs']
    report['cost_totals'] = {k:sum(r.get(k, 0) for r in report['tasks']) for k in fields}
    report['streaming'] = True
    episode_rows = [r['episode_stream'] for r in report['tasks'] if 'episode_stream' in r]
    if episode_rows:
        report['episode_stream'] = dict(
            tasks=len(episode_rows),
            terminations={reason: sum(r['termination'] == reason for r in episode_rows)
                          for reason in sorted({r['termination'] for r in episode_rows})},
            captured_frames=sum(r['captured_frames'] for r in episode_rows),
            missed_ticks=sum(r['missed_ticks'] for r in episode_rows),
            gate_fires=sum(r['gate_fires'] for r in episode_rows),
            max_capture_gap_seconds=max(r['max_capture_gap_seconds'] for r in episode_rows))
    report['wr_definition'] = 'sum(actual captured page PNG frame_count / requested fps) / full feed duration; no clamping'
    if episode_rows:
        report['wr_definition'] = 'watch WR is not applicable to episode mode; task capture is reported separately in episode_stream'
    report['ns_definition'] = 'official tool calls emitted in history; executed_tools separately excludes validation failures'
    report['updated_unix'] = time.time()
    write_json(out/'report.json', report)
    with (out/'report.md').open('a') as f:
        f.write('\nTask capture: `episode_stream`; watch WR is not applicable.\n'
                if episode_rows else '\nStreaming PNG observations; WR uses actual captured frames.\n')
        f.write('\nAll generation and score costs (including unused work): `report.json`.\n')
    return report
