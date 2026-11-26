"""Evaluate GW RT / LS periodic / LS gated on one identical real-time game task."""
from __future__ import annotations

import argparse
import asyncio
import copy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import requests

from runtime import source_identity as release_source
from runtime import model_capabilities, experiment_config, service_contract
from catalog import build_runtime_config
from runtime.realtime_common import PROTOCOL, save_json
from runtime.realtime_actor import ACTION_MESSAGE_CONTRACT, ACTION_OUTPUT_CONTRACT
from runtime.realtime_supervisor import RealtimeSupervisor
from utils import setup_logging

ROOT = Path(__file__).resolve().parent
TOKENIZER_CACHE_MODE = 'static word-start and special-id metadata cached once per resident client; tokenization delegated'


class TokenizerMetadataCache:
    """Cache immutable vocabulary metadata before the game clock starts."""
    def __init__(self, wrapped):
        self._wrapped = wrapped
        self._word_start_ids = frozenset(wrapped.word_start_ids)
        self._special_ids = frozenset(wrapped.special_ids)

    @property
    def word_start_ids(self):
        return set(self._word_start_ids)

    @property
    def special_ids(self):
        return set(self._special_ids)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def __call__(self, *args, **kwargs):
        return self._wrapped(*args, **kwargs)


def parser():
    from runtime.harnesses.livestar_native import ACTIVE_HARNESS_MODES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="game+task+registered General model")
    p.add_argument('--policy-profile', help='Named policy configuration to validate and record')
    p.add_argument("--harness", choices=["gameworld", "gameworld-gated", "livestar-periodic", "livestar-gated", "livestar-stream-action", *ACTIVE_HARNESS_MODES], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--wall-budget-sec", type=float, default=60,
        help="External wall budget; 0 runs until the decision budget or task termination")
    p.add_argument("--action-budget", type=int, default=400)
    p.add_argument("--model-endpoint", default="http://127.0.0.1:19020", help="service root URL")
    p.add_argument("--served-model", default="gameworld-qwen3vl-8b")
    p.add_argument('--allow-speculative-runtime', action='store_true',
        help='Evaluate an explicitly recorded speculative vLLM runtime')
    p.add_argument("--model-path", type=Path, default=None)
    p.add_argument("--livestar-root", type=Path, default=None)
    p.add_argument("--min-pixels", type=int, default=65536)
    p.add_argument("--max-pixels", type=int, default=262144)
    p.add_argument("--experiment-profile", type=Path)
    p.add_argument("--expected-engine-fingerprint")
    p.add_argument("--games-root", type=Path, help="External GameWorld-Games root")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--capture-fps", type=float, default=2)
    p.add_argument("--png-encoding", choices=["default", "speed"], default="default",
        help="Lossless screenshot PNG encoding; speed trades larger files for lower encoding latency")
    p.add_argument("--stream-context", choices=["history", "feedback", "stateful", "predictive", "grounded"], default="history")
    p.add_argument("--stream-history-frames", type=int, default=0,
        help="0 preserves the full bounded STM; positive values cap frames submitted per action")
    p.add_argument("--stream-history-stride", type=int, default=1,
        help="Recent-context frame spacing; 2 at 4 FPS preserves the 2 FPS temporal span")
    p.add_argument('--stream-context-span-sec', type=float, default=0,
        help='Positive values select recent images by actual capture times instead of frame stride')
    p.add_argument('--stream-crop', choices=['none', 'pillarbox', 'uniform'], default='none')
    p.add_argument("--frame-queue-size", type=int, default=2)
    p.add_argument("--max-evidence-age-sec", type=float, default=3,
        help="Maximum screenshot-to-submission age; 0 disables age expiry, preserving episode/version checks")
    p.add_argument("--gate-theta", type=float, default=2.0)
    p.add_argument('--stm-token-budget', type=int, default=4096,
        help='LiveStar Ours game clip STM budget: actual frame tokens plus closed-response tokens')
    p.add_argument('--ours-memory-mode', choices=['clip_stm', 'native_recent', 'native_recent_stm1'], default='clip_stm',
        help='Ours game history: original clip STM or native latest two submitted rounds')
    p.add_argument('--native-history-update', choices=['legacy', 'submitted', 'completed_decisions'], default='legacy',
        help='Native history before validation after episode/frame/version acceptance; legacy preserves evaluated timing')
    p.add_argument('--wait-reference-mode', choices=['last_executed_wait', 'full_wait_self_check'],
        default='last_executed_wait',
        help='Wait gate reference: legacy canonical arrival score or full actual output with original self-check')
    p.add_argument('--wait-observation-mode', choices=['async', 'action_complete'], default='async',
        help='Wait gate: historical concurrent observer or fresh capture only after completed execution')
    p.add_argument('--action-gate-poll-sec', type=float, default=0.1,
        help='Minimum interval between silent action-gate observations')
    p.add_argument('--action-gate-max-idle-sec', type=float, default=1.0,
        help='Force a new decision after this idle time since completed input')
    p.add_argument('--intent-gate-threshold', type=float, default=0.5,
        help='Binary intent gate: P(1 | label in {0,1}) must exceed this value')
    p.add_argument('--gate-stall-timeout-sec', type=float, default=0,
        help='Shared-context gate: terminate after this many seconds without a completed action decision; 0 disables')
    p.add_argument("--periodic-sec", type=float, default=1)
    p.add_argument("--poll-interval-sec", type=float, default=0.1)
    p.add_argument("--actor-max-tokens", type=int, default=2048)
    p.add_argument("--caption-max-tokens", type=int, default=96)
    p.add_argument("--observation-history", type=int, default=8)
    p.add_argument("--request-timeout-sec", type=float, default=20)
    p.add_argument("--port", type=int, default=18120)
    p.add_argument("--headed", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    return p


def source_identity(root, patterns):
    files = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def game_library_identity(root=None):
    """Records the external game repository without a historical checkout."""
    if root is None:
        root = ROOT / "games/gameworld-games"
    return release_source.game_identity(root)


def validate_policy_runtime(profile, engine):
    for capability in profile.get('required_service_capabilities', []):
        if not engine.server_info.get('capabilities', {}).get(capability):
            raise ValueError('Policy requires service capability: ' + capability)
    model = engine.server_info['model']
    for key, value in profile['speculative_decoding'].items():
        if model.get('speculative_decoding', {}).get(key) != value:
            raise ValueError(f'Policy runtime mismatch for {key}')
    for key, value in profile.get('server_expectations', {}).items():
        if model.get(key) != value:
            raise ValueError(f'Policy runtime mismatch for {key}: {model.get(key)!r}')


def connect_observer(args):
    if not (args.model_path / "config.json").is_file():
        raise FileNotFoundError("A local Qwen checkpoint is required")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.livestar_root is not None:
        sys.path.insert(0, str(args.livestar_root.resolve()))
    from evaluate.sentinel.agent import parser as observer_parser
    from evaluate.vllm_eval.eval_qwen3vl_vllm import build_engine
    from streaming_config import DEFAULT_MAX_PIXELS, streaming_config_from_args
    obs = observer_parser().parse_args(["--url", "http://unused.local", "--prompt", "pixels only",
        "--model-path", str(args.model_path.resolve()), "--vllm-base-url", args.model_endpoint,
        "--vllm-model", args.served_model, "--gate-theta", str(args.gate_theta),
        "--max-new-tokens", str(args.caption_max_tokens), "--max-pixels", str(args.max_pixels),
        "--l-max", "4096", "--vllm-timeout", str(args.request_timeout_sec)])
    obs.min_pixels = args.min_pixels
    model_type = json.loads((args.model_path / 'config.json').read_text()).get('model_type')
    if model_type in {'qwen3_5', 'qwen3_5_moe'}:
        obs.backend = 'qwen35'
    engine = build_engine(obs)
    if getattr(args, "experiment_profile", None) is not None:
        profile = experiment_config.read_config(args.experiment_profile)
        service_contract.validate(
            engine.server_info, profile,
            getattr(args, "expected_engine_fingerprint", None),
        )
    speculative = engine.server_info.get("model", {}).get("speculative_decoding", {})
    if (speculative.get("method") or speculative.get("num_speculative_tokens", 0)) and not getattr(args, 'allow_speculative_runtime', False):
        raise ValueError("This protocol requires plain decoding")
    engine.tokenizer = TokenizerMetadataCache(engine.tokenizer)
    return engine, obs, streaming_config_from_args(obs)


def run_once(args, observer_bundle=None):
    """Fresh per-game state, optionally reusing only the CPU model client/processor."""
    experiment_profile_path = getattr(args, "experiment_profile", None)
    if experiment_profile_path is not None:
        experiment_profile = experiment_config.read_config(experiment_profile_path)
        expected = {
            "ours_memory_mode": experiment_profile.memory,
            "native_history_update": experiment_profile.history_update,
            "gate_theta": experiment_profile.theta,
            "action_budget": experiment_profile.action_budget,
            "actor_max_tokens": experiment_profile.output_tokens,
            "request_timeout_sec": experiment_profile.http_timeout_seconds,
            "min_pixels": experiment_profile.min_pixels, "max_pixels": experiment_profile.max_pixels,
        }
        if (args.config.split('+')[-1] != experiment_profile.model_id
                or any(getattr(args, key) != value for key, value in expected.items())):
            raise ValueError("Worker arguments differ from experiment profile")
    if args.wall_budget_sec < 0:
        raise ValueError('wall_budget_sec must be nonnegative; 0 disables the wall deadline')
    if args.gate_stall_timeout_sec < 0:
        raise ValueError('gate_stall_timeout_sec must be nonnegative')
    if args.gate_stall_timeout_sec and args.harness not in {'livestar-intent-shared-async', 'livestar-think-then-gate-async', 'livestar-ours-game','livestar-wait-gate'}:
        raise ValueError('gate_stall_timeout_sec requires the shared-context intent gate')
    if not math.isfinite(args.max_evidence_age_sec) or args.max_evidence_age_sec < 0:
        raise ValueError('max_evidence_age_sec must be finite and nonnegative; 0 disables age expiry')
    if not 0 <= args.intent_gate_threshold <= 1:
        raise ValueError('intent_gate_threshold must lie in [0,1]')
    for name in ("action_budget", "capture_fps", "frame_queue_size",
                 "periodic_sec", "poll_interval_sec", "actor_max_tokens",
                 "caption_max_tokens", "observation_history", "request_timeout_sec",
                 "action_gate_poll_sec", "action_gate_max_idle_sec", "stm_token_budget"):
        if getattr(args, name) <= 0:
            raise ValueError(name + " must be positive")
    model_id = args.config.split('+')[-1]
    if args.wait_observation_mode != 'async' and args.harness != 'livestar-wait-gate':
        raise ValueError('wait_observation_mode applies only to livestar-wait-gate')
    if model_id not in model_capabilities.SUPPORTED_MODELS:
        raise ValueError('Unsupported native General model: ' + model_id)
    if model_id.startswith('qwen3.5-') and args.harness not in {'livestar-top1-revise', 'livestar-action-gated', 'livestar-thought-gated-async', 'livestar-intent-gated-async', 'livestar-intent-shared-async', 'livestar-think-then-gate-async', 'livestar-ours-game','livestar-wait-gate'}:
        raise ValueError('Qwen3.5 currently supports the native-loop thought-revise policy')
    policy_profile = None
    if getattr(args, 'policy_profile', None):
        profile_path = ROOT / 'benchmark/policy_profiles' / (args.policy_profile + '.json')
        policy_profile = json.loads(profile_path.read_text())
        for key, value in policy_profile['parameters'].items():
            if getattr(args, key) != value:
                raise ValueError(f'Policy profile mismatch for {key}: {getattr(args, key)!r}')
    args.out_dir = args.out_dir.resolve()
    if args.stream_context_span_sec < 0 or args.stream_history_stride < 1 or args.stream_history_frames < 0 or (
            args.stream_context in {"feedback", "stateful", "predictive"} and args.stream_history_frames < 1):
        raise ValueError("Recent context requires positive frame count and stride")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / "run_config.json").exists():
        raise FileExistsError("Refusing to merge trajectories: " + str(args.out_dir))
    cfg = build_runtime_config(args.config)
    if cfg.agent_count != 1:
        raise ValueError("v1 requires a single-role task")
    cfg.pause_during_inference = False
    cfg.speed_multiplier = 1.0
    cfg.random_seed = args.seed
    cfg.max_steps = args.action_budget
    cfg.log_root = str(args.out_dir)
    setup_logging()
    sources = source_identity(ROOT, ["runtime/*.py", "runtime/harnesses/*.py", "env/*.py",
        "env/browser_scripts/*.js", "agents/mm_agents/qwen_common/*.py", "agents/mm_agents/base/*.py",
        "agents/mm_agents/qwen3_vl_general/*", "agents/mm_agents/qwen35_general/*",
        "agents/harness/*.py", "agents/templates/*.j2", "catalog/**/*.py", "catalog/**/*.yaml", "run_harness_rt.py"])
    meta = dict(protocol=PROTOCOL, action_output_contract=ACTION_OUTPUT_CONTRACT,
        action_message_contract=ACTION_MESSAGE_CONTRACT,
        action_system_prompt_role="system",
        action_system_prompt_sha256=hashlib.sha256(cfg.system_prompts[0].encode()).hexdigest(),
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        execution_mode="resident" if observer_bundle is not None else "subprocess",
        journal_mode="asynchronous bounded writer; mandatory flush after browser/model cleanup",
        capture_io_mode="browser-lock capture only; background durable PNG write; age bound from capture start; mandatory flush",
        capture_png_encoding=getattr(args, "png_encoding", "default"),
        tokenizer_metadata_cache=TOKENIZER_CACHE_MODE,
        worker_pid=os.getpid(),
        runtime=asdict(cfg), source_sha256=sources,
        experiment_profile=(asdict(experiment_profile) if experiment_profile_path is not None else None),
        game_library=game_library_identity(args.games_root),
        git_commit=release_source.identify(ROOT).git_commit,
        source_identity=asdict(release_source.identify(ROOT)),
        queue_policy="bounded FIFO, drop oldest pending frame; expired frames rejected; no catch-up captures",
        scheduling="actor priority; one non-preemptive observer frame transaction; one service request at a time",
        memory_policy="same two-round native actor memory, fresh per episode; LS adds bounded STM and delivered observations",
        evaluation_channel="gameAPI only to supervisor; pixels and delivered descriptions only to models")
    if model_id.startswith('qwen3.5-'):
        meta.update(action_output_contract='gameworld_qwen35_native_function_xml_v1',
            action_message_contract='gameworld_qwen35_native_chat_history_v1',
            action_enable_thinking=args.harness in {'livestar-thought-gated-async', 'livestar-intent-gated-async', 'livestar-think-then-gate-async'})
    if policy_profile:
        meta['policy_profile'] = policy_profile
    save_json(args.out_dir / "run_config.json", meta)
    from runtime.harnesses.livestar_native import HARNESS_MODES, NATIVE_DRAFT_POLICY_VERSION
    if args.harness in HARNESS_MODES:
        meta.update(scheduling='LiveStar serial native turns; capture after each finite action completes',
            queue_policy='no independent sampler, pending action queue, or token-stream execution',
            memory_policy='unchanged native two-round actor memory; current request includes prior executed actions',
            native_draft=dict(mode=HARNESS_MODES[args.harness], gate_k=observer_bundle[2].gate.k if observer_bundle else 1,
                gate_theta=args.gate_theta, reference='NLL of the latest generated response; rearmed after generation',
                policy_version=NATIVE_DRAFT_POLICY_VERSION, full_response_reuse=False, action_replay=False,
                reference_self_check=False,
                gate_false=('greedy-accepted thought prefix only; generate complete action'
                    if HARNESS_MODES[args.harness] == 'verified' else 'generate a full fresh response'),
                prefix_policy='first threshold crossing or greedy agreement; word boundary; capped before any action',
                local_optimizations=['bounded immutable PNG decode cache (64 frames)',
                    'render native prompt once per turn', 'reuse generation NLL instead of extra reference request',
                    'path/UUID image transport without unused data-URL construction'],
                generation_budget='retained prefix plus generated suffix <= actor_max_tokens',
                greedy_verification_is_separate_from_top1=True))
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness == 'livestar-thought-gated-async':
        meta.update(scheduling='observe during finite native execution; thought gate precomputes one next action; completion wakes immediately',
            queue_policy='latest observation only; one candidate; single non-preemptive model queue, actor priority',
            memory_policy='native two-round memory; candidate-local copy committed on first submitted input',
            action_gate=dict(enabled=True, policy_version='thought_gate_async_no_revise_v1',
                k=1, theta=args.gate_theta, poll_sec=args.action_gate_poll_sec,
                reference='completed explicit native thinking token span; exact generation NLL, frozen request/history, replace last screenshot only',
                false_behavior='continue native action and observing; no early generation',
                wakeups=['bootstrap', 'gate', 'action_end'], check_during_action=True,
                action_completion='native release; merge with pending generation, otherwise generate immediately',
                action_replay=False, stream_action=False, draft_revision=False,
                interrupt_action=False, abort_generation=False, max_pending_candidates=1))
        meta['native_draft'].update(prefix_policy='none; revise disabled', gate_false='fresh generation on action completion',
            reference='thinking only, used for early generation admission; never retained as output prefix')
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness == 'livestar-intent-gated-async':
        from runtime.harnesses.livestar_intent_gated_async import INTENT_PROMPT
        meta.update(scheduling='observe during and after finite actions; binary intent alone admits post-bootstrap native turns',
            queue_policy='latest observation; at most one pending complete candidate; one non-preemptive model transaction',
            memory_policy='native two-round actor memory committed only on input; independent binary judge sees current and last submitted screenshot plus executor status',
            action_gate=dict(enabled=True, policy_version='binary_intent_gate_only_v1',
                kind='conditional_binary_label_probability', labels={'0':'no new action', '1':'new action needed'},
                threshold=args.intent_gate_threshold, comparison='strictly greater than threshold',
                judge_prompt=INTENT_PROMPT, judge_thinking=False, actor_thinking=True,
                poll_sec=args.action_gate_poll_sec, top1_nll_rise=False,
                wakeups=['bootstrap_once_per_episode','intent_gate'],
                action_completion='release input and continue checking; never admit generation',
                check_during_action=True, timeout_wakeup=False, check_count_limit=None,
                action_replay=False, stream_action=False, draft_revision=False,
                interrupt_action=False, abort_generation=False))
        meta['native_draft'].update(gate_k=None, gate_theta=None, reference=None,
            prefix_policy='none; revise disabled', gate_false='observe without generation or new input')
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness == 'livestar-intent-shared-async':
        from runtime.harnesses.livestar_intent_shared_async import SHARED_INTENT_PROMPT
        meta.update(scheduling='shared assistant turn: score binary first token, then continue native action suffix only after admission',
            queue_policy='one non-preemptive model transaction; observation and native execution run concurrently',
            action_output_contract='shared_binary_prefix_native_function_xml_v1',
            action_message_contract='shared_no_thinking_native_history_v1', action_enable_thinking=False,
            action_system_prompt_sha256=hashlib.sha256((cfg.system_prompts[0]+SHARED_INTENT_PROMPT).encode()).hexdigest(),
            memory_policy='one shared native two-round executed history; commit complete 1+action only on input; discard silent checks',
            action_gate=dict(enabled=True, policy_version='shared_binary_intent_gate_only_v1',
                kind='conditional_binary_first_token_probability', labels={'0':'stop without action', '1':'continue same reply with action'},
                threshold=args.intent_gate_threshold, comparison='strictly greater than threshold',
                shared_prompt_suffix=SHARED_INTENT_PROMPT, shared_context=True,
                judge_thinking=False, actor_thinking=False, output_budget_includes_decision_token=True,
                poll_sec=args.action_gate_poll_sec, top1_nll_rise=False,
                wakeups=['bootstrap_once_per_episode','intent_gate'], bootstrap='force initial 1 prefix once per episode',
                action_completion='release input and continue checking; never admit generation',
                check_during_action=True, timeout_wakeup=False, check_count_limit=None,
                action_replay=False, stream_action=False, draft_revision=False,
                interrupt_action=False, abort_generation=False))
        meta['native_draft'].update(gate_k=None, gate_theta=None, reference=None,
            prefix_policy='current-turn decision token 1 only; no previous output retained',
            gate_false='end current reply; observe without action generation, input or memory commit')
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness == 'livestar-think-then-gate-async':
        from runtime.harnesses.livestar_think_then_gate_async import THINK_THEN_GATE_PROMPT
        meta.update(scheduling='one frozen assistant turn: native thinking, binary intent, then action suffix',
            queue_policy='one model queue; thinking and gate precede action continuation; observation and finite action execution run concurrently',
            action_output_contract='shared_thinking_binary_native_function_xml_v1',
            action_message_contract='shared_thinking_native_history_v1', action_enable_thinking=True,
            action_system_prompt_sha256=hashlib.sha256((cfg.system_prompts[0]+THINK_THEN_GATE_PROMPT).encode()).hexdigest(),
            memory_policy='native two-round executed history plus current screenshot; commit whole reply on input; discard silent thinking',
            evidence_age_expiry_enabled=args.max_evidence_age_sec > 0,
            action_gate=dict(enabled=True, policy_version='shared_think_then_gate_v1',
                kind='conditional_binary_probability_after_native_thinking',
                labels={'0':'stop without action','1':'continue same reply with native action'},
                threshold=args.intent_gate_threshold, comparison='strictly greater than threshold',
                shared_prompt_suffix=THINK_THEN_GATE_PROMPT, shared_context=True,
                judge_thinking=True, actor_thinking=True, output_budget_includes_decision_token=True,
                output_budget_includes_thinking=True, output_budget_includes_separator=True,
                incomplete_thinking='failed decision consumes one step; no input or history commit',
                poll_sec=args.action_gate_poll_sec, top1_nll_rise=False,
                wakeups=['bootstrap_once_per_episode','intent_gate'],
                bootstrap='native thinking then force one initial 1; failed thinking does not bypass gate on retry',
                action_completion='release input and continue checking; never admit generation',
                check_during_action=True, timeout_wakeup=False, check_count_limit=None,
                stall_timeout_sec=args.gate_stall_timeout_sec,
                stall_timeout_behavior='terminate unsuccessful task; never grant an action',
                action_replay=False, stream_action=False, draft_revision=False,
                interrupt_action=False, abort_generation=False))
        meta['native_draft'].update(gate_k=None, gate_theta=None, reference=None,
            prefix_policy='current-turn thinking and decision token only; no earlier output retained',
            gate_false='end current reply; no action generation, input or history commit',
            generation_budget='current thinking + separator + decision + action <= actor_max_tokens')
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness == 'livestar-action-gated':
        meta.update(scheduling='serial native finite actions; observe and gate before generating each new action',
            memory_policy='native two-round history; silent checks neither generate nor update memory',
            action_gate=dict(enabled=True, policy_version='action_gate_v1', k=1, theta=args.gate_theta,
                poll_sec=args.action_gate_poll_sec, max_idle_sec=args.action_gate_max_idle_sec,
                reference='last executed response exact token IDs and generation NLL; fixed generating request/history; replace only latest screenshot',
                false_behavior='no generation and no input; observe again',
                wakeups=['bootstrap_or_invalid', 'gate', 'max_idle'],
                action_completion='native release; starts idle timer, does not immediately force generation',
                max_idle_anchor='completion of last executed action',
                check_during_action=False, action_replay=False, stream_action=False,
                draft_revision='separate existing thought-only revision after action-gate admission'))
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness in {'livestar-ours-game', 'livestar-wait-gate'}:
        meta.update(action_message_contract='livestar_clip_stm_native_general_v1', action_enable_thinking=False,
            scheduling='observe during native finite actions; Top1 score/generate transaction; explicit completion renewal',
            queue_policy='latest causal observation, one pending candidate, one serial model queue',
            memory_policy='original LiveStar clip STM; self-check before compression; commit only on input submission',
            native_draft=dict(mode='ours_game', full_response_reuse=False, action_replay=False,
                reference_self_check=True, prefix_policy='none', generation_budget=args.actor_max_tokens),
            action_gate=dict(policy_version='livestar_ours_game_v1', k=1, theta=args.gate_theta,
                reference='fixed original complete response tokens, independent birth-frame self-check NLL',
                scored_span='all response tokens excluding stop and tokenizer special tokens',
                false_behavior='append silent frame to active STM clip; no generation or input',
                wakeups=['bootstrap', 'nll_gate', 'action_completion', 'decision_retry'],
                action_completion='explicit game adaptation; fresh post-completion screenshot unless a gate candidate exists',
                server_orchestration='score old response then generate from identical unlabelled context only on fire',
                self_check='output in history and birth frame repeated in question; fixed until next committed output',
                stm_token_budget=args.stm_token_budget, poll_sec=args.action_gate_poll_sec,
                action_replay=False, stream_action=False, interrupt_action=False, draft_revision=False,
                max_pending_candidates=1, stall_timeout_sec=args.gate_stall_timeout_sec))
        if args.harness == 'livestar-wait-gate':
            from runtime.livestar_wait_reference import INITIAL_WAIT_NLL, native_wait_output
            meta.update(scheduling='gate-only admission, including first turn; finite action completion only resumes observation',
                action_message_contract='native_wait_last_executed_reference_v1')
            meta['native_draft']['reference_self_check'] = False
            meta['memory_policy'] = 'original clip STM pruning; executed action precedes its later silent frames'
            meta['action_gate'].update(policy_version='native_wait_last_executed_reference_v5',
                reference_mode='last_executed_wait', initial_reference_nll=INITIAL_WAIT_NLL,
                reference='negative initial floor; only actual native wait submission installs its admitting frame score; otherwise fixed',
                fixed_wait_output=native_wait_output(model_id),
                candidate_format='native function call only; no Action prose before the function name',
                history_order='action after birth evidence and before subsequent silent observations',
                wakeups=['nll_gate'], action_completion='observe again; no independent generation',
                self_check=False,
                server_orchestration='teacher-force wait on each arriving frame; generate on fire; reuse its score without an extra reference request')
            if args.wait_reference_mode == 'full_wait_self_check':
                meta['native_draft']['reference_self_check'] = True
                meta['action_message_contract'] = 'native_full_wait_self_check_v1'
                meta['action_gate'].update(policy_version='native_full_wait_self_check_v1',
                    reference_mode='full_wait_self_check',
                    reference='full original output of last actually submitted wait; fixed independent birth-frame self-check NLL',
                    candidate_format='all raw generated response tokens except final stop; prose and arguments retained',
                    fixed_wait_output_usage='initial negative-floor placeholder only; replaced after first executed wait',
                    self_check='actual full output in history; birth frame repeated; before compression; install only on wait submission',
                    server_orchestration='score full last wait then generate on fire; separate self-check only for new valid wait candidates')
        meta['action_gate']['memory_mode'] = args.ours_memory_mode
        if args.ours_memory_mode in {'native_recent', 'native_recent_stm1'}:
            from runtime.native_recent_history import native_history_layout, native_history_update
            history_layout = native_history_layout(model_id)
            history_update = native_history_update(model_id)
            if args.harness != 'livestar-wait-gate' or args.wait_reference_mode != 'full_wait_self_check':
                raise ValueError('Native recent mode is evaluated only with full wait self-check')
            meta.update(memory_policy='native General latest two submitted multimodal rounds; silence does not enter history',
                memory_mode='native_recent', stm_enabled=False, memory_rounds=cfg.memory_rounds)
            meta['action_gate'].update(stm_token_budget=None, memory_rounds=cfg.memory_rounds,
                native_history_layout=history_layout,
                native_history_update=history_update,
                false_behavior='no generation or input; native history unchanged',
                history_order=('native inline screenshot and parsed action history, latest two submitted rounds'
                    if history_layout == 'inline_action_history' else
                    'native user screenshot and full assistant reply, latest two submitted rounds'),
                self_check='candidate added with native two-round retention; birth frame repeated; install only on wait submission')
            meta['action_enable_thinking'] = None if history_layout == 'inline_action_history' else False
            if history_update == 'completed_decisions':
                meta['memory_policy'] = ('native General latest two completed interaction rounds; '
                    'invalid replies retain native observation/parsed-action memory; silence and expiry excluded')
                meta['action_gate']['history_order'] = ('native inline screenshot and parsed action history; '
                    'latest two completed interactions including invalid replies; no added error feedback')
        meta['action_gate']['history_update'] = args.native_history_update
        if args.native_history_update == 'completed_decisions':
            meta['memory_policy'] = 'Native latest two completed interactions; accept before validation; native parsed actions and screenshots, no synthetic feedback'
            meta['action_gate']['history_acceptance'] = 'after episode/frame/action-version checks, before semantic/executor validation'
        if args.ours_memory_mode == 'native_recent_stm1':
            if args.native_history_update != 'completed_decisions':
                raise ValueError('One-image STM requires completed decision acceptance')
            meta.update(memory_mode='native_recent_stm1', stm_enabled=True,
                memory_policy='one protected completed Native round plus one older STM-selected round; current screenshot separate',
                protected_rounds=1, stm_max_images=1, max_input_images=3,
                stm_budget_unit='images', stm_selection='existing low-PPL pruning, newest tie',
                stm_score_source='admitting gate wait-reference PPL; no added model requests')
            meta['action_gate'].update(memory_mode='native_recent_stm1', stm_token_budget=None,
                protected_rounds=1, stm_max_images=1, max_input_images=3,
                history_order='STM-selected older completed round, newest completed round, current screenshot',
                self_check='same staged STM selection; candidate birth screenshot repeated; at most three images')
        if args.harness == 'livestar-wait-gate':
            meta['action_gate']['observation_mode'] = args.wait_observation_mode
            if args.wait_observation_mode == 'action_complete':
                meta.update(scheduling='serial fresh capture, NLL gate/generation, completed execution including input release; no background screenshots',
                    queue_policy='one completed action before each fresh observation; no frame or candidate backlog')
                meta['action_gate'].update(
                    action_completion='fresh post-completion capture and gate check; no independent generation',
                    max_pending_candidates=0)
        save_json(args.out_dir/'run_config.json', meta)
    if args.harness in {'gameworld', 'gameworld-gated'}:
        meta.update(scheduling='serial capture, optional gate, native inference, completed execution; no independent sampler',
            queue_policy='one native step at a time; no frame or action backlog',
            memory_policy='unchanged native actor memory; skipped gate checks do not update actor memory',
            native_gate=dict(enabled=args.harness == 'gameworld-gated',
                target='last_native_response', reference_context='last native request, replacing only its current screenshot',
                false_behavior='skip inference and submit no input; capture again',
                rearm='score the accepted native response after its action completes',
                observation_descriptions=False, action_replay=False))
        save_json(args.out_dir / 'run_config.json', meta)
    if args.harness == "livestar-stream-action":
        from runtime.harnesses.stream_action import action_context, action_prompt
        meta.update(controller_prompt=action_prompt(cfg), controller_prompt_role="system",
            controller_user_context=action_context(cfg, args.stream_context),
            stream_context=dict(style=args.stream_context, max_frames=args.stream_history_frames,
                stride=args.stream_history_stride, span_sec=args.stream_context_span_sec,
                crop=args.stream_crop),
            queue_policy="capture FIFO size 2 by default; consume latest pending frame; action queue size 1, replace pending action; reject expired evidence",
            scheduling="independent sampler, one streaming action generator, one serial executor; latest pending frame/action wins",
            memory_policy="LiveStar bounded STM of timestamped frames and proposed actions; fresh session per episode; no retrieval",
            evaluation_channel="gameAPI only to supervisor; model sees pixels, task, controls and executor acknowledgements",
            action_decode=dict(temperature=0, repetition_penalty=1.0, presence_penalty=0, frequency_penalty=0,
                max_tokens=args.actor_max_tokens, output_contract=ACTION_OUTPUT_CONTRACT,
                short_think_in_output=True, caption_token_suppression=False, gate=False, rearm=False),
            stream_semantics="finite requests with persistent frame/action STM; new images enter the next request")
        save_json(args.out_dir / "run_config.json", meta)
    try:
        response = requests.get(args.model_endpoint.rstrip("/")+"/v1/models", timeout=10)
        response.raise_for_status()
        models = response.json()
        if args.served_model not in [x["id"] for x in models["data"]]:
            raise ValueError("served model does not match /v1/models")
        engine, obs_args, obs_config = observer_bundle or connect_observer(args)
        if args.harness == 'livestar-wait-gate':
            meta['action_gate']['fixed_wait_token_ids'] = list(
                engine.tokenizer.encode(meta['action_gate']['fixed_wait_output'], add_special_tokens=False))
            if args.wait_reference_mode == 'full_wait_self_check':
                meta['action_gate']['excluded_token_ids'] = sorted(engine.tokenizer.special_ids)
        if args.harness in {'livestar-ours-game', 'livestar-wait-gate'}:
            if not engine.server_info.get('capabilities', {}).get('top1_gated_generate_v1'):
                raise ValueError('Start the paired LiveStar service worktree before using livestar-ours-game')
            if not math.isfinite(args.gate_theta):
                raise ValueError('Top1 threshold must be finite')
        if policy_profile:
            validate_policy_runtime(policy_profile, engine)
            if engine.max_pixels != policy_profile['image_pixels'][1]:
                raise ValueError('Resident client image budget differs from the selected policy')
        # A session may retain config references; no session/actor state crosses runs.
        obs_args, obs_config = copy.deepcopy(obs_args), copy.deepcopy(obs_config)
        engine.calls.clear()
        meta.update(server_info=engine.server_info, observer_config=asdict(obs_config),
            observer_image_processing=dict(client_max_pixels=engine.max_pixels,
                mode=(policy_profile or {}).get('image_pixels', [65536, 262144])),
            livestar_source_sha256=(source_identity(args.livestar_root, ["inference/*.py", "inference/backends/*.py", "evaluate/sentinel/*.py"]) if args.livestar_root is not None else release_source.livestar_sources()),
            models=models, actor_prompt=cfg.system_prompts[0])
        save_json(args.out_dir / "run_config.json", meta)
        from backends.vllm_http import experiment
        # Same per-run cache policy and identical warmup for all three arms.
        with experiment(engine, reason="gameworld_rt_warmup"):
            engine.generate(engine.prepare([], "Reply with OK.", []), 8)
        engine.calls.clear()
        with experiment(engine, reason="gameworld_rt_run"):
            result = asyncio.run(RealtimeSupervisor(cfg,args,engine,obs_args,obs_config).run())
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return 1 if result["error"] else 0
    except Exception:
        if not (args.out_dir / "summary.json").exists():
            save_json(args.out_dir / "summary.json", dict(status="error", success=False,
                progress=0, error=traceback.format_exc(), stop_reason="setup_error"))
        raise


def main():
    args = parser().parse_args()
    model_capabilities.get_model(args.config.split('+')[-1])
    if args.validate_only:
        print(json.dumps({"config": args.config, "harness": args.harness,
                          "source": asdict(release_source.identify(ROOT))}))
        return 0
    if args.harness == "gameworld":
        raise ValueError("Native uses gameworld-native with a clean upstream registry")
    if args.model_path is None or args.games_root is None:
        raise ValueError("Execution requires --model-path and --games-root")
    return run_once(args)


if __name__ == "__main__":
    raise SystemExit(main())
