"""Streaming actor entrypoint with the explicit LivingScreen greedy contract."""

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
from .sampling import (SAMPLING_PROTOCOL, greedy_sampling, nonthinking_protocol,
                       validate_action_decoder)
from .state_policy import POLICY_VERSION, STATE_PROMPT, STATE_PREFIX, STATE_REMINDER
from .watch_media import WATCH_MEDIA_PROTOCOL
from .browser_startup import BrowserStartup, add_browser_arguments

CATEGORIES = ('gui_action', 'cross_source_understanding', 'close_end_application')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


from .streaming_report import summarize
from .progress_report import ProgressReporter


def main(harness=False):
    ap = argparse.ArgumentParser()
    ap.add_argument('--livingscreen', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--base-url', nargs='+', required=True)
    ap.add_argument('--model', default='qwen35-livingscreen-native')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--base-port', type=int, default=5700)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--temporal-k', type=int, default=32,
                    help='expected prefix draft width of the serving processes (1..128)')
    ap.add_argument('--temporal-mode', choices=('prefix', 'lookup'), default='prefix',
                    help='lookup uses request-local n=1..4; no previous-output drafts')
    ap.add_argument('--batch-invariant', choices=('on', 'off'), default='on',
                    help='verify this setting in every serving process')
    ap.add_argument('--draft-scope', choices=('task', 'watch'), default=None,
                    help='native_harness defaults to task; watch reproduces the earlier draft scope')
    ap.add_argument('--method', choices=('actor_A', 'actor_temporal'), required=not harness,
                    default='actor_temporal' if harness else None)
    ap.add_argument('--actor-policy', choices=('legacy', 'state', 'native_stream', 'native_harness'),
                    default='native_harness' if harness else 'state')
    ap.add_argument('--gate-kind', choices=('action', 'state', 'every_frame'), default='action' if harness else 'state')
    ap.add_argument('--state-theta', type=float, default=.1)
    ap.add_argument('--action-alpha', type=float, default=1.03)
    ap.add_argument('--action-theta', type=float, default=None,
                    help='action gate threshold; native_harness defaults to 2.0, historical actors to 4.0')
    ap.add_argument('--history-policy', choices=('native', 'stm', 'latest_watch_stm', 'episode_recent'), default=None,
                    help='native_harness defaults to latest-watch STM; older watches are omitted')
    ap.add_argument('--stream-mode', choices=('watch', 'episode'), default='watch',
                    help='episode captures throughout the task; only the gate triggers later decisions')
    ap.add_argument('--stream-fps', type=float, default=1.0)
    ap.add_argument('--task-timeout-seconds', type=float, default=120.0)
    ap.add_argument('--l-max', type=int, default=None,
                    help='STM visual token budget; model defaults: Qwen 2520, InternVL3 2560, LiveStar 160')
    ap.add_argument('--watch-context', choices=('native', 'progress', 'evidence'), default='native',
                    help='optional watch tool feedback describing received versus requested frames')
    ap.add_argument('--gate-context', choices=('native', 'tools_only'), default='native',
                    help='optionally omit the pending candidate explanation from native action scoring only')
    ap.add_argument('--early-action-policy', choices=('all', 'defer_answers'), default='all',
                    help='optionally defer answer/finish batches until the requested watch completes')
    ap.add_argument('--tool-feedback', choices=('native', 'explicit', 'truncation', 'choice_submit'), default='native',
                    help='optional missing-tool feedback; truncation only changes length-limited replies')
    ap.add_argument('--tool-recovery', choices=('native', 'required', 'truncation_required'), default='native',
                    help='require tools after a tool-less reply, optionally only after length truncation')
    ap.add_argument('--min-watch-frames', type=int, default=1,
                    help='frames before the first watch candidate; never extends the requested watch')
    ap.add_argument('--watch-start-policy', choices=('generate', 'gate', 'decision_gate'), default=None,
                    help='native_harness defaults to gate: first frame only establishes the reference; '
                         'generate and decision_gate retain historical first-frame behavior')
    ap.add_argument('--watch-transport', choices=('images', 'video_frames'), default='images',
                    help='render current watch PNGs as a native video sequence with timestamps; history stays PNG')
    ap.add_argument('--skip-audit', action='store_true',
                    help='skip the exhaustive saved-trace audit; preserve all results and record this choice')
    ap.add_argument('--observer-base-url', nargs='+')
    ap.add_argument('--model-path', type=Path)
    ap.add_argument('--wait-timeout-policy', choices=('original', 'duration-plus-30'), default='duration-plus-30')
    ap.add_argument('--seed', type=int, choices=(0,), default=0)
    ap.add_argument('--task-ids', nargs='+')
    ap.add_argument('--browser-executable', type=Path, required=True)
    ap.add_argument('--lucide-script', type=Path, required=True)
    ap.add_argument('--data-audit', type=Path, required=True)
    add_browser_arguments(ap)
    args = ap.parse_args()
    args.data_audit = recorded_path(args.data_audit)
    args.lucide_script = recorded_path(args.lucide_script)
    harness_mode = args.actor_policy == 'native_harness'
    args.watch_start_policy = args.watch_start_policy or ('gate' if harness_mode else 'generate')
    draft_scope = args.draft_scope or ('task' if harness_mode else 'watch')
    if not 1 <= args.temporal_k <= 128:
        ap.error('--temporal-k must be in 1..128')
    if args.temporal_mode == 'lookup' and (args.method != 'actor_temporal' or args.temporal_k != 4):
        ap.error('lookup requires --method actor_temporal --temporal-k 4')
    if draft_scope == 'task' and not harness_mode:
        ap.error('task-wide drafts require the full native_harness')
    if harness_mode:
        from .native_harness import DEFAULT_ACTION_THETA, DEFAULT_HISTORY_POLICY
    if args.action_theta is None:
        args.action_theta = DEFAULT_ACTION_THETA if harness_mode else 4.0
    history_policy = args.history_policy or ('episode_recent' if args.stream_mode == 'episode'
        else DEFAULT_HISTORY_POLICY if harness_mode else 'native')
    if args.stream_mode == 'episode':
        if (not harness_mode or args.gate_kind != 'action' or draft_scope != 'task'
                or history_policy != 'episode_recent' or args.watch_transport != 'images'
                or args.watch_context != 'native' or args.early_action_policy != 'all'
                or args.min_watch_frames != 1 or args.watch_start_policy != 'gate'
                or args.tool_feedback != 'native' or args.tool_recovery != 'native'):
            ap.error('episode requires native_harness/action, task drafts, episode_recent PNG memory and default watch/tool options')
        if not args.skip_audit:
            ap.error('episode requires --skip-audit; the legacy watch auditor does not support task streams')
        if any(not math.isfinite(v) or v <= 0 for v in
               (args.stream_fps, args.task_timeout_seconds)):
            ap.error('episode sampling cadence and deadline must be positive')
    elif history_policy == 'episode_recent':
        ap.error('episode_recent requires --stream-mode episode')
    if history_policy in ('stm', 'latest_watch_stm') and not harness_mode:
        ap.error('visual memory requires the full native_harness')
    if args.l_max is not None and (args.l_max < 1 or history_policy not in ('stm', 'latest_watch_stm', 'episode_recent')):
        ap.error('--l-max requires STM history and a positive token budget')
    if harness and not harness_mode:
        ap.error('harness_eval requires native_harness policy')
    if harness_mode and args.gate_kind not in ('action', 'every_frame'):
        ap.error('native_harness requires native action scoring or the every-frame control')
    if not harness_mode and (args.watch_context != 'native' or args.early_action_policy != 'all'):
        ap.error('watch delivery options require native_harness')
    if args.gate_context != 'native' and (not harness_mode or args.gate_kind != 'action'):
        ap.error('tools-only gate context requires native_harness action scoring')
    if not harness_mode and args.tool_feedback != 'native':
        ap.error('explicit tool feedback requires native_harness')
    if not harness_mode and args.tool_recovery != 'native':
        ap.error('required tool recovery requires native_harness')
    if args.min_watch_frames < 1 or (args.min_watch_frames != 1 and not harness_mode):
        ap.error('minimum watch frames requires native_harness and a positive count')
    if args.watch_start_policy != 'generate' and (not harness_mode or args.gate_kind != 'action' or args.min_watch_frames != 1):
        ap.error('gate watch start requires native_harness, action gate and min-watch-frames=1')
    if args.watch_transport != 'images' and not harness_mode:
        ap.error('video frame transport requires native_harness')
    if history_policy == 'latest_watch_stm':
        if args.watch_transport != 'images' or args.watch_context != 'native':
            ap.error('latest-watch STM requires PNG transport and native watch text')
        if not args.skip_audit:
            ap.error('latest-watch STM requires --skip-audit; legacy history audit does not support this policy')
    if len(args.base_url) not in (1, args.threads):
        ap.error('Supply one shared endpoint or one endpoint per worker')
    direct_actor = True
    if args.actor_policy == 'legacy' and args.gate_kind != 'action':
        ap.error('legacy policy requires action gate')
    if args.actor_policy == 'native_stream' and args.gate_kind != 'state':
        ap.error('native_stream requires state gate for its watch observer')
    if not math.isfinite(args.state_theta) or args.state_theta < 0:
        ap.error('Invalid state threshold')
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
    repo = Path(__file__).resolve().parents[2]
    model_path = (args.model_path or repo.parent / 'models/qwen3.5-9b').resolve(strict=True)
    model_config = json.loads((model_path/'config.json').read_text())
    internlm = model_config.get('model_type') == 'internvl_chat'
    context_limit = 65536 if internlm else 131072
    visual_memory = None
    if history_policy in ('stm', 'latest_watch_stm', 'episode_recent'):
        from .visual_memory import checkpoint_visual_memory
        visual_memory = checkpoint_visual_memory(model_path, args.l_max)
        if history_policy == 'latest_watch_stm':
            from .watch_memory import LatestWatchPolicy
            visual_memory = LatestWatchPolicy(visual_memory.l_max, visual_memory.image_tokens)
    if args.watch_transport == 'video_frames' and internlm:
        ap.error('video frame transport currently supports Qwen only')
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
                    exhaustive_audit='skipped_user_request' if args.skip_audit else 'enabled',
                    model_context_limit=context_limit, tool_dialect='internlm' if internlm else 'hermes',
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
                    prefix_cache_isolation='SHA256 of absolute run output directory as per-request cache_salt; native endpoint has no cache-reset route',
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
            role='direct actor; no caption bridge', gate=args.gate_kind,
            policy=POLICY_VERSION if args.actor_policy in ('state', 'native_stream') else None,
            integration=args.actor_policy,
            state_theta=args.state_theta,
            state_prompt=STATE_PROMPT if args.actor_policy in ('state', 'native_stream') else None,
            state_generation_prefix=STATE_PREFIX if args.actor_policy in ('state', 'native_stream') else None,
            state_observation_reminder=STATE_REMINDER if args.actor_policy in ('state', 'native_stream') else None,
            alpha=args.action_alpha, theta=args.action_theta,
            decoding='ordinary' if args.method == 'actor_A' else 'temporal_gpu prefix K=%d' % args.temporal_k,
            temporal_k=args.temporal_k if args.method == 'actor_temporal' else 0,
            draft_policy='task_previous_output_v1' if draft_scope == 'task' else 'watch_previous_candidate_v1',
            draft_scope=('previous completed generation in same task; raw tokens capped at 512'
                         if draft_scope == 'task' else
                         'previous complete valid candidate in same watch; raw tokens capped at 512'),
            observation=('native ordinary decisions and official MP4 feedback; watch-scoped PNG observer; '
                         'one independent native confirmation, exact tool agreement required; fallback at cap'
                         if args.actor_policy == 'native_stream' else
                         'published page PNG prefixes while recording, no MP4 encoding or extra captures'),
            score_span='state field values' if args.gate_kind == 'state' else 'tool names and arguments',
            reference='teacher-force candidate in birth observation; no duplicated frame or committed candidate',
            state=('watch observer is private; native-confirmed identical tools may end watch once; otherwise full native MP4 decision'
                   if args.actor_policy == 'native_stream' else
                   'watch-scoped consumer; first complete validated non-watch-only batch ends watch; deliver once'),
            history='official filtered history only; no resurrection of omitted media',
            score_cache='unique cache salt per score request to obtain complete prompt logprobs',
            fold=False, calibration='external frozen calibration required; this entrypoint does not verify a calibration artifact')
        protocol['action_source_sha256'] = {name: sha(repo/'inference'/name)
            for name in ('streaming_gate.py', 'gate_core.py', 'streaming_config.py')}
        protocol['model_template_sha256'] = {p.name: sha(p) for name in
            ('chat_template.jinja', 'tokenizer_config.json', 'processor_config.json', 'preprocessor_config.json')
            for p in [model_path/name] if p.is_file()}
        protocol['prefix_cache_isolation'] = 'Clear dedicated endpoint once before run; unique run generation salt and per-score salt'
    protocol['streaming_policy'] = dict(version=1,
        runner='evaluate.livingscreen.streaming_eval',
        capture='official frame count max(1,int(seconds*fps)), original interval seconds/count; event-interruptible sleeps',
        commit='first complete valid batch with any non-watch tool; pure-watch batch remains pending until cap',
        frame_source='page screenshot PNG bytes; formal feedback uses official frames observation; no MP4 encoding',
        multi_tool='disable precompute when watch is not last; preserve original batch order and all feedbacks',
        budget='disable precompute after final decision or already-finished batch; 30 official decisions',
        overload='FIFO prefixes; stop unstarted work on valid action; count captured-unconsumed and uncollected frames',
        cleanup='drain in-flight HTTP on error, invalidate result, join consumer before next task',
        control='no fold, no raw-video input, no change to grader; state policy is an explicit method extension',
        observation_completion='fresh decision on final captured prefix' if args.actor_policy == 'state' else 'historical candidate delivery')
    if args.actor_policy == 'native_stream':
        protocol['streaming_policy'].update(
            version=2,
            commit='one fresh native confirmation on the same causal PNG prefix; exact validated tool agreement; commit once before capture ends',
            frame_source='page screenshot PNG bytes for private observer; official MP4 encoder for formal native tool feedback',
            overload='FIFO prefixes while capture is ongoing; stop unstarted observer work at cap; drain in-flight request',
            observation_completion='full original watch frames encoded as MP4, then fresh ordinary native decision; no state candidate delivery',
            control='no fold, no raw-video input, unchanged grader; ordinary native policy and watch-scoped state observer')
    if harness_mode:
        if visual_memory:
            protocol['watch_memory' if history_policy == 'latest_watch_stm' else 'visual_memory'] = visual_memory.protocol()
            protocol['action_source_sha256']['tshm.py'] = sha(repo/'inference/tshm.py')
        protocol['action_policy'].update(
            role='single native model; whole task loop owned by LiveStarHarness',
            gate_k=1, gate_reference='candidate birth; fixed native tool-name/argument token NLL',
            observation='one growing official frames tool observation; no state prompt or confirmation actor',
            state='watch candidates stay private; one validated action commit; fresh native decode at capture cap',
            calibration=('user-selected fixed theta=2.0; '
                         'not calibrated for GUI action tokens' if args.action_theta == DEFAULT_ACTION_THETA else
                         'explicit theta override; not calibrated for GUI action tokens'))
        protocol['streaming_policy'].update(
            version=3, runner='evaluate.livingscreen.native_harness.LiveStarHarness.run',
            ownership='harness owns history, frame acquisition, gate, decoding, tool execution and feedback',
            commit='native candidate committed once; pure watch continues current capture until cap',
            overload='stop unstarted intermediate work at cap; one fresh decode on full captured prefix',
            observation_completion='fresh native decision from full official frames observation',
            context='native instructions and official history policy; single context builder for score and generation')
        protocol['harness_source_sha256'] = sha(repo/'evaluate/livingscreen/native_harness.py')
        if visual_memory:
            protocol['streaming_policy'].update(version=4,
                context='native message structure and text; budgeted historical PNGs frozen through each watch commit')
            protocol['action_policy']['history'] = 'native messages and full transcript; LiveStar selects historical images'
        if draft_scope == 'task':
            protocol['streaming_policy']['version'] = 5
    protocol['hostname'] = __import__('socket').gethostname()
    if harness_mode:
        protocol['watch_delivery'] = dict(watch_context=args.watch_context,
            early_action_policy=args.early_action_policy, min_watch_frames=args.min_watch_frames,
            watch_start_policy=args.watch_start_policy)
        if args.watch_context != 'native' or args.early_action_policy != 'all':
            protocol['streaming_policy']['version'] = 6
            protocol['streaming_policy']['commit'] = (
                'defer any answer/finish batch until watch cap; other validated actions may end capture'
                if args.early_action_policy == 'defer_answers' else
                'first validated non-watch action may end capture')
        protocol['tool_feedback'] = dict(policy=args.tool_feedback,
            trigger=('complete single-letter option from the task, no tools and no prior answer call'
                     if args.tool_feedback == 'choice_submit' else
                     'length-truncated assistant reply without tool calls' if args.tool_feedback == 'truncation'
                     else 'assistant reply without tool calls'), synthetic_tool_calls=False,
            extra_decisions=0)
        if args.tool_feedback != 'native':
            protocol['streaming_policy']['version'] = 7
            protocol['streaming_policy']['context'] = (
                'native instructions and agentic history; STM images; completion-aware missing-tool feedback')
        protocol['tool_recovery'] = dict(policy=args.tool_recovery, synthetic_tool_calls=False,
            trigger=('next ordinary decision after a committed length-truncated reply without tools'
                     if args.tool_recovery == 'truncation_required' else
                     'next ordinary decision after a committed reply without tool calls'),
            extra_decisions=0, watch_tool_choice='auto',
            required_request_draft='disabled: runtime structured-output grammar incompatibility')
        protocol['streaming_policy']['completed_toolless_truncation'] = (
            'preserve original text in native history and consume one ordinary decision; never execute incomplete tools')
        if args.tool_recovery != 'native':
            protocol['streaming_policy']['version'] = 8
        if args.min_watch_frames != 1:
            protocol['streaming_policy']['version'] = 9
        if args.watch_start_policy != 'generate':
            protocol['streaming_policy'].update(version=10,
                watch_initial_reference='current issued watch call, scored at first frame; never recommitted',
                watch_first_frame=('reference only; no generation or early delivery'
                                   if args.watch_start_policy == 'gate' else 'gate check against decision birth'),
                watch_generation='gate-triggered regeneration or fresh decision at capture cap',
                commit='early action requires gate-triggered generation; watch cap always decides on full prefix')
        if args.tool_feedback == 'truncation':
            protocol['streaming_policy']['version'] = 11
        if args.watch_start_policy == 'decision_gate':
            protocol['streaming_policy'].update(version=12,
                watch_initial_reference='current issued watch call scored in its actual filtered decision input; frame_index=-1; never recommitted',
                watch_generation='gate-triggered regeneration starting with first frame, or fresh decision at capture cap')
        protocol['watch_transport'] = dict(policy=args.watch_transport,
            history='original PNG frames and original STM', current_watch='causal prefix only')
        if args.watch_transport == 'video_frames':
            protocol['watch_transport'].update(
                video_frame_encoding='lossless PNG through video/jpeg sequence loader',
                single_frame='duplicate same frame at timestamp0 for temporal patch size2; observed count stays1',
                sampling='all captured frames; explicit requested fps and frame indices; no MP4 encoding')
            protocol['streaming_policy']['version'] = 13
        protocol['gate_context'] = dict(policy=args.gate_context,
            candidate_content='omitted only for scoring' if args.gate_context == 'tools_only' else 'preserved',
            history='unchanged', generation='unchanged', draft='previous complete raw output unchanged')
        if args.watch_context == 'evidence' or args.gate_context != 'native':
            protocol['streaming_policy']['version'] = 14
        protocol['watch_media_context'] = dict(WATCH_MEDIA_PROTOCOL)
        protocol['streaming_policy']['version'] = 15
        if history_policy == 'latest_watch_stm':
            protocol['streaming_policy'].update(version=16,
                context='native text and ordinary screenshot filtering; older watches omitted; latest watch incrementally uses STM',
                observation_completion='fresh native decision from the STM view of the complete captured prefix',
                overload='stop unstarted work at cap; pending commit retains its exact STM view, excluding unconsumed frames')
            protocol['action_policy']['history'] = 'latest watch STM; prior watches omitted; ordinary tools use native media filtering'
            protocol['watch_transport']['history'] = 'PNG; latest watch STM, prior watches omitted'
    if args.stream_mode == 'episode':
        from .episode_harness import STREAM_INSTRUCTION
        for key in ('watch_memory', 'visual_memory', 'watch_delivery',
                    'watch_media_context', 'tool_recovery'):
            protocol.pop(key, None)
        protocol['streaming_policy'] = dict(
            version=17, mode='episode',
            runner='evaluate.livingscreen.episode_harness.EpisodeHarness.run',
            ownership='harness owns task capture, context, gate, generation and serial action commits',
            generation='one initial generation; subsequent generations require a gate fire',
            reference='fixed candidate tokens and pre-decision text context; replace only recent visual window',
            commit='validate once; reject expired results; serialize inference and actions',
            overload='bounded recent frames; score latest available window after the last action commit',
            termination='finish, decision limit, explicit deadline, invalid/unscorable generation or error; no rescue generation',
            stream_fps=args.stream_fps, task_timeout_seconds=args.task_timeout_seconds)
        protocol['episode_memory'] = dict(
            policy='episode_recent_v1', l_max=visual_memory.l_max,
            budget='evict oldest frames; retain one frame if it alone exceeds l_max',
            history='all committed text; all historical media replaced by recent task frames')
        protocol['action_policy'].update(
            observation='task-owned recent PNG window with actual capture timestamps',
            state='previous committed decision is a private score candidate, never reexecuted',
            history=protocol['episode_memory']['history'])
        protocol['watch_transport'] = dict(policy='images',
            watch_wait='immediate continue-observing acknowledgements; seconds/fps do not schedule decisions')
        protocol['episode_instruction'] = STREAM_INSTRUCTION
        protocol['harness_source_sha256'] = sha(repo/'evaluate/livingscreen/episode_harness.py')
    protocol['started_unix'] = time.time()
    if args.temporal_mode == 'lookup':
        protocol['action_policy'].update(
            decoding='temporal_gpu lookup K=4 n=1..4', temporal_mode='lookup',
            draft_policy='request_local_ngram_v1',
            draft_scope='current request prompt and generated tokens only; no cross-request draft')
        protocol.get('gate_context', {})['draft'] = 'request-local ngram; no previous output'
    from .streaming_report import service_provenance
    protocol['service_provenance'] = service_provenance(
        args.base_url + (args.observer_base_url or []), batch_invariant=args.batch_invariant == 'on')
    if visual_memory:
        # The token counter uses the frozen checkpoint's PNG processor config.
        # Overrides would change that cost and must not silently misbudget STM.
        for service in protocol['service_provenance']['services']:
            argv = service['argv']
            for i, arg in enumerate(argv):
                if arg == '--mm-processor-kwargs' or arg.startswith('--mm-processor-kwargs='):
                    overrides = json.loads(argv[i+1] if arg == '--mm-processor-kwargs' else arg.split('=', 1)[1])
                    if set(overrides) - {'do_sample_frames'}:
                        raise ValueError('STM token accounting does not support image processor overrides')
    protocol['numerical_protocol'] = protocol['service_provenance']['numerical_protocol']
    protocol['service_template_sha256'] = {}
    for service in protocol['service_provenance']['services']:
        argv = service['argv']
        if '--chat-template' in argv:
            template = Path(argv[argv.index('--chat-template')+1])
            protocol['service_template_sha256'][str(template)] = sha(template)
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
    import agent as official_agent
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
    # Resolve transformers' lazy tokenizer imports before starting workers.
    # Concurrent first imports can observe a partially initialized module.
    tokenizers = [None] * args.threads
    if direct_actor:
        from transformers import AutoTokenizer
        tokenizers = [AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=internlm)
                      for _ in range(args.threads)]
    for i, url in enumerate(actor_urls):
        endpoints.put((url, args.observer_base_url[i] if args.observer_base_url else None, tokenizers[i]))
    class Model:
        def __init__(self):
            actor_url, observer_url, tokenizer = endpoints.get_nowait()
            actor = None if harness_mode else NativeChat(actor_url, args.model, local, llms, args.max_tokens, args.seed)
            if args.method == 'native':
                self.inner = actor
            elif direct_actor:
                import requests
                from .action_model import ActionBackend
                from .streaming_actor import StreamingActionChat
                session = requests.Session()
                session.trust_env = False
                info_response = session.get(actor_url.rstrip('/').removesuffix('/v1') + '/v1/livestar/info', timeout=30)
                info_response.raise_for_status()
                info = info_response.json()
                spec = info['model']['speculative_decoding']
                validate_action_decoder(spec, args.method, args.temporal_k, args.temporal_mode)
                if info['model']['max_model_len'] != context_limit:
                    raise ValueError('Direct actor requires context limit %d' % context_limit)
                write_json(out/('actor_endpoint_%s.json' % actor_url.split(':')[-1].split('/')[0]), info)
                clear = session.post(actor_url.rstrip('/') + '/livestar/cache/clear', json=dict(
                    schema_version=info['schema_version'], request_id='actor-run-' + out.name,
                    reason='dedicated direct actor run boundary', multimodal=True), timeout=120)
                clear.raise_for_status()
                write_json(out/('actor_cache_clear_%s.json' % actor_url.split(':')[-1].split('/')[0]), clear.json())
                if not clear.json()['success']:
                    raise RuntimeError('Direct actor run-boundary cache clear failed')
                backend = ActionBackend(actor_url, args.model, tokenizer, args.max_tokens, args.seed,
                    state_policy=args.actor_policy in ('state', 'native_stream'),
                    temporal=args.method == 'actor_temporal' and args.temporal_mode == 'prefix',
                    gate_kind=args.gate_kind, native_decisions=args.actor_policy == 'native_stream',
                    tool_dialect='internlm' if internlm else 'hermes', watch_transport=args.watch_transport,
                    gate_context=args.gate_context)
                if harness_mode:
                    self.backend = backend
                else:
                    self.inner = StreamingActionChat(backend, local, llms, 'actor_A', mt.validate_tool_args,
                        args.action_alpha, args.action_theta, gate_kind=args.gate_kind, state_theta=args.state_theta)
            else:
                from .livestar_model import ClipObserver, LiveStarChat
                self.inner = LiveStarChat(actor, ClipObserver(model_path, observer_url, args.method, out), local)
        def chat(self, *a, **kw):
            if harness_mode:
                raise RuntimeError('LiveStarHarness owns inference; native model.chat must not drive the episode')
            return self.inner.chat(*a, **kw)
    mt.NativeQwen35 = Model
    from .streaming_runner import run_task as original_run
    if harness_mode:
        from .native_harness import LiveStarHarness
        def create_harness(model, use_video=True, keep_reasoning=False, use_summary=False,
                           keep_tool_rounds=1, observation_mode='default'):
            if keep_reasoning or use_summary or observation_mode != 'default':
                raise ValueError('native harness requires the frozen nonthinking native protocol')
            if args.stream_mode == 'episode':
                from .episode_harness import EpisodeHarness
                return EpisodeHarness(
                    model.backend, local, official_agent.SYSTEM_PROMPT_NO_SUMMARY,
                    official_agent.TOOLS, mt.validate_tool_args,
                    theta=args.action_theta, stream_fps=args.stream_fps,
                    task_timeout_seconds=args.task_timeout_seconds,
                    l_max=visual_memory.l_max, image_tokens=visual_memory.image_tokens)
            return LiveStarHarness(model.backend, local, official_agent.SYSTEM_PROMPT_NO_SUMMARY,
                official_agent.TOOLS, mt.validate_tool_args, args.gate_kind, args.action_theta, keep_tool_rounds,
                history_policy=history_policy, draft_scope=draft_scope,
                watch_context=args.watch_context, early_action_policy=args.early_action_policy,
                tool_feedback=args.tool_feedback,
                tool_recovery=args.tool_recovery,
                min_watch_frames=args.min_watch_frames,
                watch_start_policy=args.watch_start_policy,
                **(dict(l_max=visual_memory.l_max, image_tokens=visual_memory.image_tokens) if visual_memory else {}))
        # The released worker only provisions tasks/environments and invokes
        # the unchanged grader. The object and the whole episode loop are ours.
        mt.GUIAgent = create_harness
    @functools.wraps(original_run)
    def run_task(env, agent, *a, **kw):
        try:
            if harness_mode:
                return agent.run(env, max_steps=kw.get('max_steps', 30),
                                 progress_callback=kw.get('progress_callback'))
            return original_run(env, agent, *a, **kw)
        finally:
            if not harness_mode:
                agent.model.inner.discard_pending('task_end')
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
    reporter = ProgressReporter(summarize)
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
        report = reporter(out, tasks, results, durations)
        print(json.dumps(dict(completed=len(results), total=len(tasks), task_id=tid,
                              result=result, errors=report['task_macro']['errors']), ensure_ascii=False), flush=True)
    for t in threads:
        t.join()
    report = reporter(out, tasks, results, durations)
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
               errors=report['task_macro']['errors'], finished_unix=time.time()))
    if args.skip_audit:
        write_json(out / 'audit_status.json', dict(status='skipped_user_request', passed=None))
    else:
        from .streaming_audit import audit_run
        audited = audit_run(out)
        if not audited['passed']:
            raise RuntimeError('Streaming audit failed; see streaming_audit.json')
    print(json.dumps({k: v for k, v in report.items() if k != 'tasks'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
