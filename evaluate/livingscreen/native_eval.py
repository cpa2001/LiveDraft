"""Run the released LivingScreen worker with native or LiveStar observations.

Native mode preserves model messages. B/lookup replace only current watch media
inside the model adapter. All modes retain the official worker and scorer.
"""

import argparse
import functools
import hashlib
import json
import math
import os
from pathlib import Path

from .recorded import recorded_path
from queue import Queue, Empty
import shutil
import subprocess
import sys
import threading
import time

from .native_model import NativeChat, archive_media, write_json
from .sampling import SAMPLING_PROTOCOL, greedy_sampling, nonthinking_protocol
from .browser_startup import BrowserStartup, add_browser_arguments

CATEGORIES = ('gui_action', 'cross_source_understanding', 'close_end_application')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(out, tasks, results, durations):
    previous = out / 'report.json'
    cached = {r['task_id']: r for r in json.loads(previous.read_text())['tasks']} if previous.exists() else {}
    rows = []
    for item in tasks:
        tid = item['task_id']
        if tid not in results:
            continue
        result, status = results[tid]
        if tid in cached and cached[tid]['status'] == status:
            rows.append(cached[tid])
            continue
        directory = out / 'tasks' / tid
        log_file = directory / 'log.json'
        partial = directory / 'history.json'
        history = (json.loads(log_file.read_text())['history'] if log_file.exists()
                   else json.loads(partial.read_text()) if partial.exists() else [])
        calls = [c for m in history for c in (m.get('tool_calls') or [])]
        watch_file = directory / 'watches.json'
        watches = json.loads(watch_file.read_text()) if watch_file.exists() else []
        feed_seconds = sum(durations[v] for v in item['video_feed'])
        encoded_seconds = sum(w['encoded_seconds'] for w in watches if w.get('completed'))
        requests = [json.loads(p.read_text()) for p in sorted((directory / 'requests').glob('*.json'))]
        timing_path = directory / 'timing.json'
        timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        observer = [json.loads(p.read_text()) for p in directory.glob('observer/*/summary.json')]
        rows.append(dict(task_id=tid, category=item['_category'], subcategory=tid.rsplit('_', 1)[0],
                         score=float(result or 0), error=result is None, status=status,
                         ns=len(calls), wr=encoded_seconds / feed_seconds,
                         watch_encoded_seconds=encoded_seconds, feed_seconds=feed_seconds,
                         watch_requested_seconds=sum(w['seconds'] for w in watches),
                         request_count=len(requests),
                         actor_internal_requests=sum(r.get('internal_requests', 0) for r in requests),
                         action_generations=sum(r.get('candidate_generations', 0) for r in requests),
                         action_gate_scores=sum(r.get('gate_scores', 0) for r in requests),
                         action_rearm_scores=sum(r.get('rearm_scores', 0) for r in requests),
                         action_frames=sum(r.get('frame_count', 0) for r in requests),
                         request_seconds=sum(r['request_seconds'] for r in requests),
                         prompt_tokens=sum((r.get('response', {}).get('usage') or {}).get('prompt_tokens', 0) for r in requests),
                         completion_tokens=sum((r.get('response', {}).get('usage') or {}).get('completion_tokens', 0) for r in requests),
                         length_finishes=sum(c.get('finish_reason') == 'length' for r in requests for c in r.get('response', {}).get('choices', [])),
                         observer_clips=len(observer),
                         observer_errors=sum(not r.get('complete', False) for r in observer),
                         observer_frames=sum(r.get('frames', 0) for r in observer),
                         observer_fires=sum(r.get('fires', 0) for r in observer),
                         observer_seconds=sum(r.get('total_seconds', 0) for r in observer),
                         observer_request_seconds=sum(r.get('request_seconds', 0) for r in observer),
                         observer_request_count=sum(r.get('request_count', 0) for r in observer),
                         observer_prompt_tokens=sum(r.get('prompt_tokens', 0) for r in observer),
                         observer_completion_tokens=sum(r.get('completion_tokens', 0) for r in observer),
                         **timing))
    def aggregate(group):
        n = len(group)
        return dict(n=n, errors=sum(r['error'] for r in group),
                    sr=sum(r['score'] for r in group) / n if n else None,
                    ns=sum(r['ns'] for r in group) / n if n else None,
                    wr=sum(r['wr'] for r in group) / n if n else None)
    tiers = {c: aggregate([r for r in rows if r['category'] == c]) for c in CATEGORIES}
    populated = [v for v in tiers.values() if v['n']]
    protocol_path = out / 'protocol.json'
    method = json.loads(protocol_path.read_text()).get('method', 'native') if protocol_path.exists() else 'native'
    cost_fields = ('request_seconds', 'request_count', 'prompt_tokens', 'completion_tokens',
                   'actor_internal_requests', 'action_generations', 'action_gate_scores', 'action_rearm_scores', 'action_frames',
                   'observer_seconds', 'observer_request_seconds', 'observer_request_count',
                   'observer_prompt_tokens', 'observer_completion_tokens', 'observer_frames', 'observer_fires')
    report = dict(method=method, completed=len(rows), total=len(tasks), complete=len(rows) == len(tasks),
                  cost_totals={k: sum(r.get(k, 0) for r in rows) for k in cost_fields},
                  task_macro=aggregate(rows), tiers=tiers,
                  subcategories={c: aggregate([r for r in rows if r['subcategory'] == c])
                                 for c in sorted({r['subcategory'] for r in rows})},
                  tier_macro={k: sum(v[k] for v in populated)/len(populated)
                              for k in ('sr', 'ns', 'wr')} if populated else {},
                  wr_definition='sum(completed recording frame_count / requested fps) / full feed media duration; no clamping',
                  error_policy='Infrastructure/model errors remain in denominator with score zero; no retries',
                  tasks=rows)
    write_json(out / 'report.json', report)
    model_name = json.loads(protocol_path.read_text()).get('model', 'Native model') if protocol_path.exists() else 'Native model'
    lines = ['# ' + model_name + ' LivingScreen: ' + method, '',
             'Completed: %d / %d. %s' % (len(rows), len(tasks),
                'Final task results.' if report['complete'] else 'Partial results; not a full-benchmark score.'), '',
             '| Group | Tasks | Errors | SR (%) | NS | WR (%) |',
             '|---|---:|---:|---:|---:|---:|']
    for name, values in [('task macro', report['task_macro'])] + list(tiers.items()):
        if values['n']:
            lines.append('| %s | %d | %d | %.2f | %.2f | %.2f |' % (
                name, values['n'], values['errors'], 100*values['sr'], values['ns'], 100*values['wr']))
    lines += ['', 'Errors remain in the denominator with score zero. Original released grader retained.',
              '', 'WR = sum(completed recording frames / requested fps) / full feed duration.',
              '', '[Protocol](protocol.json) · [Per-task results](report.json) · [Completion log](results.jsonl)', '']
    (out / 'report.md').write_text('\n'.join(lines))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--livingscreen', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--base-url', nargs='+', required=True)
    ap.add_argument('--model', default='qwen35-livingscreen-native')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--base-port', type=int, default=5700)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--native-video-format', choices=('mp4', 'internvl_frames'), default='mp4')
    ap.add_argument('--method', choices=('native', 'B', 'lookup', 'actor_A', 'actor_lookup'), default='native')
    ap.add_argument('--action-alpha', type=float, default=1.03)
    ap.add_argument('--action-theta', type=float, default=4.0)
    ap.add_argument('--observer-base-url', nargs='+')
    ap.add_argument('--model-path', type=Path)
    ap.add_argument('--wait-timeout-policy', choices=('original', 'duration-plus-30'), default='duration-plus-30')
    ap.add_argument('--seed', type=int, choices=(0,), default=0)
    ap.add_argument('--batch-invariant', choices=('on', 'off'), default='on',
                    help='verify this setting in every serving process')
    ap.add_argument('--task-ids', nargs='+')
    ap.add_argument('--browser-executable', type=Path, required=True)
    ap.add_argument('--lucide-script', type=Path, required=True)
    ap.add_argument('--data-audit', type=Path, required=True)
    ap.add_argument('--skip-audit', action='store_true',
                    help='Retain source checks and logs; skip the exhaustive offline request audit')
    add_browser_arguments(ap)
    args = ap.parse_args()
    args.data_audit = recorded_path(args.data_audit)
    args.lucide_script = recorded_path(args.lucide_script)
    if len(args.base_url) not in (1, args.threads):
        ap.error('Supply one shared endpoint or one endpoint per worker')
    direct_actor = args.method in ('actor_A', 'actor_lookup')
    if args.method in ('B', 'lookup') and (not args.observer_base_url or len(args.observer_base_url) != args.threads
            or len(set(args.observer_base_url)) != args.threads):
        ap.error('LiveStar requires one distinct observer endpoint per worker')
    if (args.method == 'native' or direct_actor) and args.observer_base_url:
        ap.error('native/direct actor does not consume an observer endpoint')
    if direct_actor and (not math.isfinite(args.action_alpha) or not math.isfinite(args.action_theta)
                         or args.action_alpha <= 0 or args.action_theta < 0):
        ap.error('Invalid action gate threshold')
    if direct_actor and (len(args.base_url) != args.threads or len(set(args.base_url)) != args.threads):
        ap.error('Direct actor requires one distinct dedicated endpoint per worker')
    if args.native_video_format != 'mp4' and args.method != 'native':
        ap.error('Model-specific native video transport requires --method native')
    repo = Path(__file__).resolve().parents[2]
    model_path = (args.model_path or repo.parent / 'models/qwen3.5-9b').resolve(strict=True)
    benchmark = args.livingscreen.resolve(strict=True)
    out = args.out.resolve()
    browser = args.browser_executable.resolve(strict=True)
    lucide = args.lucide_script.resolve(strict=True)
    audit_path = args.data_audit.resolve(strict=True)
    if out.exists():
        raise FileExistsError('Use a new output directory: %s' % out)
    out.mkdir(parents=True)
    startup = BrowserStartup.from_args(args, repo, out)
    tasks = []
    for category in CATEGORIES:
        for original in json.loads((benchmark / 'data' / (category + '.json')).read_text()):
            if args.task_ids and original['task_id'] not in args.task_ids:
                continue
            tasks.append(dict(original, _category=category))
    if args.task_ids and set(args.task_ids) != {t['task_id'] for t in tasks}:
        raise ValueError('Unknown or duplicate task selection')
    if len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('Non-unique task IDs')
    audit = json.loads(audit_path.read_text())
    durations = {m['reference']: m['duration_s'] for m in audit['media'] if m['ok']}
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=benchmark).decode().split('\0')
    sources = {name: sha(benchmark/name) for name in tracked if name and (benchmark/name).is_file()}
    for name, expected in audit['task_sha256'].items():
        if sha(benchmark / 'data' / name) != expected:
            raise ValueError('Task source changed since data audit: ' + name)
    protocol = dict(method=args.method, model=args.model, base_url=args.base_url, checkpoint=str(model_path),
                    browser_startup=startup.protocol(),
                    observer_base_url=args.observer_base_url,
                    observer_policy=(None if args.method == 'native' or direct_actor else dict(
                        state='fresh per watch tool_call_id + MP4 sha256; cached within episode',
                        media='all decoded MP4 frames, chronological PTS, no extra captures or replay sleeps',
                        history='replace current tool video in request copy; original history unchanged',
                        gate_k=1, gate_theta=4, l_max=2520, max_new_tokens=64,
                        thinking=False, sampling='existing GREEDY_CAPTION_SAMPLING, repetition_penalty=1.05',
                        prompt_sha256=sha(repo/'evaluate/prompts/qwen3vl_1s_syntax_detail.txt'),
                        temporal_client_drafts=False, fold=False)),
                    wait_timeout_policy=args.wait_timeout_policy,
                    **greedy_sampling(args.seed), sampling_protocol=SAMPLING_PROTOCOL,
                    **nonthinking_protocol(), max_tokens=args.max_tokens,
                    video_decode=dict(video_backend='opencv', num_frames=-1, fps=-1, do_sample_frames=False),
                    native_video_format=args.native_video_format,
                    prefix_cache_isolation='SHA256 of absolute run output directory as per-request cache_salt; native endpoint has no cache-reset route',
                    exhaustive_audit='skipped_user_request' if args.skip_audit else 'enabled',
                    max_steps=30, use_video=True, keep_tool_rounds=1,
                    use_summary=False, observation_mode='default', threads=args.threads,
                    task_ids=[t['task_id'] for t in tasks], benchmark_source_sha256=sources,
                    benchmark_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=benchmark, text=True).strip(),
                    wrapper_sha256={p.name: sha(p) for p in Path(__file__).parent.glob('*.py')},
                    browser=str(browser), lucide_sha256=sha(lucide), data_audit_sha256=sha(audit_path),
                    compatibility=['existing Chromium executable', 'exact cached lucide script',
                                   'remove unsupported Page.evaluate timeout kwarg', 'drain backend stdout/stderr pipes'],
                    scorer='released unchanged including zero-index extra-action-check limitation')
    if direct_actor:
        protocol['action_policy'] = dict(
            role='direct actor; no caption bridge', gate='mean_ppl' if args.method == 'actor_A' else 'top1',
            alpha=args.action_alpha, theta=args.action_theta,
            decoding='ordinary' if args.method == 'actor_A' else 'temporal_gpu K=4 n=1..4',
            observation='all chronological frame prefixes of returned recording as timestamped images',
            score_span='tool names, parameter names and values; no reasoning in conditioning',
            reference='teacher-force candidate in birth observation; no duplicated frame or committed candidate',
            state='fresh pending candidate per official decision; execute final batch once',
            history='official filtered history only; no resurrection of omitted media',
            score_cache='unique cache salt per score request to obtain complete prompt logprobs',
            fold=False, calibration='initial uncalibrated alpha=1.03 and theta=4; no task-score tuning')
        protocol['action_source_sha256'] = {name: sha(repo/'inference'/name)
            for name in ('streaming_gate.py', 'gate_core.py', 'streaming_config.py')}
        protocol['model_template_sha256'] = {p.name: sha(p) for name in
            ('chat_template.jinja', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json')
            for p in [model_path/name] if p.is_file()}
        protocol['prefix_cache_isolation'] = 'Clear dedicated endpoint once before run; unique run generation salt and per-score salt'
    protocol['model_template_sha256'] = {p.name: sha(p) for name in
        ('config.json', 'chat_template.jinja', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json')
        for p in [model_path/name] if p.is_file()}
    from .streaming_report import service_provenance
    protocol['service_provenance'] = service_provenance(
        args.base_url + (args.observer_base_url or []), batch_invariant=args.batch_invariant == 'on')
    protocol['service_template_sha256'] = {}
    for service in protocol['service_provenance']['services']:
        argv = service.get('argv', [])
        if '--chat-template' in argv:
            template = Path(argv[argv.index('--chat-template') + 1]).resolve(strict=True)
            digest = sha(template)
            protocol['service_template_sha256'][str(template)] = digest
            destination = out / 'source_snapshot' / 'service_templates' / (digest + '.jinja')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(template, destination)
    protocol['numerical_protocol'] = protocol['service_provenance']['numerical_protocol']
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'tasks.json', tasks)
    for name in sources:
        destination = out / 'source_snapshot' / 'benchmark' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(benchmark/name, destination)
    for path in Path(__file__).parent.glob('*.py'):
        destination = out / 'source_snapshot' / 'wrapper' / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    for name in protocol.get('action_source_sha256', {}):
        destination = out / 'source_snapshot' / 'inference' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo/'inference'/name, destination)
    os.chdir(benchmark)
    sys.path.insert(0, str(benchmark))
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    from playwright.sync_api import Browser, BrowserType
    import env as env_module
    import llms
    import main_threaded as mt
    from .smoke_env import patch_evaluate
    launch_original = BrowserType.launch
    def launch(self, *a, **kw):
        kw.setdefault('executable_path', str(browser))
        return launch_original(self, *a, **kw)
    BrowserType.launch = launch
    context_original = Browser.new_context
    def new_context(self, *a, **kw):
        context = context_original(self, *a, **kw)
        startup.configure_context(context)
        return context
    Browser.new_context = new_context
    patch_evaluate(env_module)
    if args.wait_timeout_policy == 'duration-plus-30':
        from .livestar_model import patch_wait_timeout
        patch_wait_timeout(env_module)
    local = threading.local()
    startup.install(env_module, lambda: local.task_dir, lambda: local.started)
    class Tasks(Queue):
        def get_nowait(self):
            task = super().get_nowait()
            local.task_dir = out / 'tasks' / task['task_id']
            local.task_dir.mkdir(parents=True, exist_ok=True)
            local.watches = []
            local.started = time.time()
            return task
    endpoints = Queue()
    actor_urls = args.base_url * args.threads if len(args.base_url) == 1 else args.base_url
    for i, url in enumerate(actor_urls):
        endpoints.put((url, args.observer_base_url[i] if args.observer_base_url else None))
    class Model:
        def __init__(self):
            actor_url, observer_url = endpoints.get_nowait()
            actor = NativeChat(actor_url, args.model, local, llms, args.max_tokens, args.seed,
                               video_format=args.native_video_format)
            if args.method == 'native':
                self.inner = actor
            elif direct_actor:
                import requests
                from transformers import AutoTokenizer
                from .action_model import ActionBackend, DirectActionChat
                session = requests.Session()
                session.trust_env = False
                info_response = session.get(actor_url.rstrip('/').removesuffix('/v1') + '/v1/livestar/info', timeout=30)
                info_response.raise_for_status()
                info = info_response.json()
                spec = info['model']['speculative_decoding']
                if args.method == 'actor_A' and spec.get('method') is not None:
                    raise ValueError('actor A requires ordinary decoding')
                if args.method == 'actor_lookup' and (spec.get('method') != 'temporal_gpu'
                        or spec.get('num_speculative_tokens') != 4 or spec.get('temporal_lookup') != [1, 4]):
                    raise ValueError('actor lookup requires temporal_gpu K=4 n=1..4')
                if info['model']['max_model_len'] != 131072:
                    raise ValueError('Direct actor requires the frozen 131072 context limit')
                write_json(out/('actor_endpoint_%s.json' % actor_url.split(':')[-1].split('/')[0]), info)
                clear = session.post(actor_url.rstrip('/') + '/livestar/cache/clear', json=dict(
                    schema_version=info['schema_version'], request_id='actor-run-' + out.name,
                    reason='dedicated direct actor run boundary', multimodal=True), timeout=120)
                clear.raise_for_status()
                write_json(out/('actor_cache_clear_%s.json' % actor_url.split(':')[-1].split('/')[0]), clear.json())
                if not clear.json()['success']:
                    raise RuntimeError('Direct actor run-boundary cache clear failed')
                tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
                backend = ActionBackend(actor_url, args.model, tokenizer, args.max_tokens, args.seed)
                self.inner = DirectActionChat(backend, local, llms, args.method, args.action_alpha, args.action_theta)
            else:
                from .livestar_model import ClipObserver, LiveStarChat
                self.inner = LiveStarChat(actor, ClipObserver(model_path, observer_url, args.method, out), local)
        def chat(self, *a, **kw):
            return self.inner.chat(*a, **kw)
    mt.NativeQwen35 = Model
    original_record = env_module.VideoAgentEnv.get_recording
    @functools.wraps(original_record)
    def recording(self, seconds, fps=2, use_video=True):
        row = dict(seconds=seconds, fps=fps, started_unix=time.time(), completed=False)
        local.watches.append(row)
        try:
            result = original_record(self, seconds, fps=fps, use_video=use_video)
            row.update(completed=True, frame_count=len(result['frames']),
                       encoded_seconds=len(result['frames']) / fps)
            if result.get('video'):
                import base64
                row['mp4_sha256'] = hashlib.sha256(base64.b64decode(result['video'])).hexdigest()
            return result
        finally:
            row['ended_unix'] = time.time()
            write_json(local.task_dir / 'watches.json', local.watches)
    env_module.VideoAgentEnv.get_recording = recording
    original_run = mt.run_task
    @functools.wraps(original_run)
    def run_task(env, agent, *a, **kw):
        try:
            return original_run(env, agent, *a, **kw)
        finally:
            write_json(local.task_dir / 'history.json', archive_media(agent.history, local.task_dir))
            write_json(local.task_dir / 'timing.json', dict(
                task_started_unix=local.started, agent_loop_ended_unix=time.time(),
                episode_to_agent_end_seconds=time.time()-local.started))
    mt.run_task = run_task
    original_start = mt.start_backend_server
    def start_backend(port):
        process = original_start(port)
        def drain(stream, name):
            with (out / ('backend_%s_%s.log' % (port, name))).open('wb') as f:
                for line in iter(stream.readline, b''):
                    f.write(line)
                    f.flush()
        for stream, name in [(process.stdout, 'stdout'), (process.stderr, 'stderr')]:
            threading.Thread(target=drain, args=(stream, name), daemon=True).start()
        return process
    mt.start_backend_server = start_backend
    for i in range(args.threads):
        if not mt.check_port_available(args.base_port+i):
            raise RuntimeError('Backend port occupied')
    queue, result_queue = Tasks(), Queue()
    for task in tasks:
        queue.put(task)
    threads = []
    for i in range(args.threads):
        t = threading.Thread(target=mt.worker, args=(queue, result_queue, i, args.base_port,
            True, False, False, 1, 30, str(out / 'tasks'), 'all', 'NativeQwen35', 'default'))
        t.start()
        threads.append(t)
    results = {}
    while len(results) < len(tasks):
        try:
            tid, result, status = result_queue.get(timeout=10)
        except Empty:
            if any(t.is_alive() for t in threads):
                continue
            for task in tasks:
                results.setdefault(task['task_id'], (None, 'worker exited without result'))
            break
        results[tid] = (result, status)
        with (out / 'results.jsonl').open('a') as f:
            f.write(json.dumps(dict(task_id=tid, score=result, status=status, unix=time.time()), ensure_ascii=False)+'\n')
        report = summarize(out, tasks, results, durations)
        print(json.dumps(dict(completed=len(results), total=len(tasks), task_id=tid,
                              result=result, errors=report['task_macro']['errors']), ensure_ascii=False), flush=True)
    for t in threads:
        t.join()
    report = summarize(out, tasks, results, durations)
    startup.save_resources()
    after = {name: sha(benchmark/name) for name in sources}
    write_json(out / 'verification.json', dict(complete=report['complete'],
               browser_resources_unchanged=startup.verify_resources(),
               official_sources_unchanged=after == sources,
               wrapper_sources_unchanged=all(sha(Path(__file__).parent/name) == value
                                            for name, value in protocol['wrapper_sha256'].items()),
               action_sources_unchanged=all(sha(repo/'inference'/name) == value
                                            for name, value in protocol.get('action_source_sha256', {}).items()),
               model_templates_unchanged=all(sha(model_path/name) == value
                                            for name, value in protocol.get('model_template_sha256', {}).items()),
               service_templates_unchanged=all(sha(name) == value
                                              for name, value in protocol['service_template_sha256'].items()),
               errors=report['task_macro']['errors'], finished_unix=time.time()))
    if args.skip_audit:
        write_json(out / 'audit_skipped_user_request.json', dict(
            audit_status='skipped_user_request', validated=False,
            reason='Explicit --skip-audit; source checks and original task/request logs retained',
            inference_rerun=False))
    else:
        from .audit_run import audit_run
        audit_run(out)
    print(json.dumps({k: v for k, v in report.items() if k != 'tasks'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
