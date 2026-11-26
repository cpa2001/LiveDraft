"""Qwen Thinking arrival inference on vLLM, with ordinary short CoT requests.

One engine, one outstanding request. Reuses the existing gate, STM, causal
manifest, FIFO and budget controller. Blocking completion exposes whole-caption
latency only; it does not pretend that request completion is first-token time.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

from evaluate import REPO_ROOT as ROOT

import online_transcript
from streaming_vllm import VLLMArrivalSession, VLLMThoughtCoordinator
from streaming_arrival import ServiceClock, ArrivalFIFO, load_manifest, load_fire_replay
from streaming_config import (StreamingProfile, add_streaming_arguments, add_arrival_arguments,
    apply_pro_preset, streaming_config_from_args, arrival_config_from_args, DEFAULT_MAX_PIXELS)
from streaming_cot import COT_PROMPT
from streaming_infer import TASK_PROMPT
from streaming_planner import snapshot_blueprint
from evaluate.common.eval_io import read_video_ids
from backends.vllm_http import experiment


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def append_rows(path, rows):
    with Path(path).open("a") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def quantiles(values):
    import numpy as np
    values = list(values)
    return {"n": len(values), **({k: float(np.percentile(values, p))
            for k, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))} if values else {})}


#: Backbones this driver can put behind the arrival session. Both are served
#: by the same backbone-agnostic LiveStar endpoint plugin; what differs is the
#: engine module that builds prompts for it.
VLLM_BACKENDS = ("qwen3vl", "internvl3", "internvl35", "qwen35", "livestar_vllm")
#: The InternVL checkpoints this driver serves through one engine module. They
#: differ only in the LLM behind the shared vision stack, so they share every
#: refusal below; ``build_engine`` hands the family name down. ``livestar_vllm``
#: is LiveStar-8B behind vllm serve (integrations/vllm_livestar_model). It is not
#: ``livestar``: that is the HF path and the shared parser's default, so reusing
#: it here would route any parser that left --backend unset to this engine.
INTERNVL_BACKENDS = ("internvl3", "internvl35", "livestar_vllm")


def engine_arguments(parser):
    parser.add_argument("--history-session", choices=("inference", "public", "public-clip"),
                        default="public-clip")
    parser.add_argument("--revision-ratio", type=float, default=0.1)
    parser.add_argument("--revision-off", action="store_true")
    parser.add_argument("--vllm-spec-decode", choices=("off", "temporal"), default="off",
                        help="native Qwen3-VL Instruct / Qwen3.5 / InternVL3 / LiveStar temporal draft decoding; requires a matching service")
    parser.add_argument("--model-kind", choices=("thinking", "instruct"), default="thinking")
    parser.add_argument("--model-path", default=os.environ.get("LIVEDRAFT_MODEL_PATH"))
    parser.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL"),
                        help="service root URL; do not append /v1")
    parser.add_argument("--vllm-model", default=None, help="optional served-model-name check")
    parser.add_argument("--vllm-timeout", type=float, default=600)
    parser.add_argument("--engine-max-model-len", type=int, default=None,
                        help="optional expected server max_model_len")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None,
                        help="optional expected server gpu_memory_utilization")
    parser.add_argument("--no-prefix-cache", action="store_true",
                        help="optional: require the server prefix cache to be off")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="optional: require server enforce_eager")
    parser.add_argument("--think-chunk-tokens", type=int, default=8)
    parser.add_argument("--task-prompt-file", default=None,
                        help="caption, gate and history task instruction file")


def apply_task_prompt(text):
    if not text.endswith("\n"):
        text += "\n"
    global TASK_PROMPT
    import streaming_infer
    import streaming_vllm
    TASK_PROMPT = text
    streaming_infer.TASK_PROMPT = text
    streaming_vllm.TASK_PROMPT = text
    return text


def apply_task_prompt_file(path):
    return apply_task_prompt(Path(path).read_text(encoding="utf-8"))


RETRIEVAL_KNOBS = ("sigma", "beta", "beam_k", "max_recall", "recall_verbatim", "recall_min_gap")


def inert_knobs(args, config):
    """HF cache and inactive gate/retrieval knobs recorded as null."""
    names = ["kv", "no_kv", "no_viscache"]
    if config.gate.k > 0:
        names.append("alpha")
    if not config.memory.retrieval_enabled:
        names.extend(RETRIEVAL_KNOBS)
    return [name for name in names if name in vars(args)]


def null_inert(run, args, config):
    """Null the inert knobs in the args and streaming blocks of a run_config."""
    names = inert_knobs(args, config)
    for name in names:
        run["args"][name] = None
    streaming = run["streaming"]
    streaming["memory"]["kv_enabled"] = None
    streaming["memory"]["viscache_enabled"] = None
    if config.gate.k > 0:
        streaming["gate"]["alpha"] = None
    if not config.memory.retrieval_enabled:
        for name in RETRIEVAL_KNOBS:
            streaming["memory"][name] = None
    run["inert_knobs"] = names
    return run


def summarize_engine_calls(calls):
    by_kind = {}
    for call in calls:
        kind = call.get("kind") or "unknown"
        bucket = by_kind.setdefault(kind, {
            "n": 0, "seconds": 0.0, "prompt_tokens": 0,
            "cached_tokens": 0, "output_tokens": 0,
            "_cached_known": True, "_output_known": True,
        })
        bucket["n"] += 1
        seconds = call.get("seconds")
        if seconds is not None:
            bucket["seconds"] += float(seconds)
        prompt_tokens = call.get("prompt_tokens")
        if prompt_tokens is not None:
            bucket["prompt_tokens"] += int(prompt_tokens)
        cached = call.get("cached_tokens")
        if cached is None:
            bucket["_cached_known"] = False
        elif bucket["_cached_known"]:
            bucket["cached_tokens"] += int(cached)
        output = call.get("output_tokens")
        if output is None:
            bucket["_output_known"] = False
        elif bucket["_output_known"]:
            bucket["output_tokens"] += int(output)
    public = {}
    for kind, bucket in by_kind.items():
        public[kind] = dict(
            n=bucket["n"], seconds=bucket["seconds"], prompt_tokens=bucket["prompt_tokens"],
            cached_tokens=bucket["cached_tokens"] if bucket["_cached_known"] else None,
            output_tokens=bucket["output_tokens"] if bucket["_output_known"] else None,
        )
    return {"by_kind": public}


def token_totals_from_calls(calls):
    summary = summarize_engine_calls(calls)
    cached_known = True
    cached_total = 0
    generated = 0
    beam_decode = None
    for kind, bucket in summary["by_kind"].items():
        if bucket["cached_tokens"] is None:
            cached_known = False
        else:
            cached_total += bucket["cached_tokens"]
        if kind == "beam":
            beam_decode = bucket["output_tokens"]
            continue
        if bucket["output_tokens"] is not None:
            generated += bucket["output_tokens"]
    return {
        "cached_tokens": cached_total if cached_known else None,
        "generated_tokens": generated,
        "beam_decode_tokens": beam_decode,
    }


def reject_instruct_cot(parser, args, ac):
    if getattr(args, "model_kind", "thinking") == "instruct" and ac.cot_mode != "off":
        parser.error("Instruct vLLM does not run silent CoT; use --cot-mode off")
    if getattr(args, "backend", "qwen3vl") in INTERNVL_BACKENDS and ac.cot_mode != "off":
        parser.error("InternVL has no reasoning turn; use --cot-mode off")
    if getattr(args, "backend", "qwen3vl") == "qwen35" and ac.cot_mode != "off":
        parser.error("Qwen3.5 phase 1 is non-thinking; use --cot-mode off")


def build_engine(args):
    """The engine for this arm's backbone. Two backbones, no shared class.

    ``backends/internvl3_vllm.py`` is a sibling of ``qwen3vl_vllm.py`` rather
    than a subclass: the prompt contract, the frame tiling and the answer policy
    all differ, and keeping them apart is what stops an InternVL3 arm's
    provenance from depending on the Qwen module's hash.
    """
    if not args.model_path or not Path(args.model_path).is_dir():
        raise ValueError("set --model-path to a local model directory")
    if not args.vllm_base_url:
        raise ValueError("set --vllm-base-url to your own runtime endpoint")
    backend = getattr(args, "backend", "qwen3vl")
    common = dict(
        base_url=args.vllm_base_url, served_model=getattr(args, "vllm_model", None),
        timeout=getattr(args, "vllm_timeout", 600),
        expect_max_model_len=getattr(args, "engine_max_model_len", None),
        expect_gpu_memory_utilization=getattr(args, "gpu_memory_utilization", None),
        expect_no_prefix_cache=getattr(args, "no_prefix_cache", False),
        expect_enforce_eager=getattr(args, "enforce_eager", False))
    if backend in INTERNVL_BACKENDS:
        from backends.internvl3_vllm import (
            build_internvl3_vllm_engine)
        engine = build_internvl3_vllm_engine(
            args.model_path, model_kind=backend, **common)
    elif backend == "qwen35":
        from backends.qwen3vl_vllm import build_qwen_vllm_engine
        engine = build_qwen_vllm_engine(
            args.model_path, model_kind="qwen35",
            max_pixels=getattr(args, "max_pixels", 262144), **common)
    else:
        from backends.qwen3vl_vllm import build_qwen_vllm_engine
        engine = build_qwen_vllm_engine(
            args.model_path, model_kind=getattr(args, "model_kind", "thinking"),
            max_pixels=getattr(args, "max_pixels", 262144), **common)
    return engine


def _http_profile_matches(profile, engine):
    transport = profile.get("transport") or {}
    if transport.get("kind") != "livestar_http" or transport.get("schema") != 1:
        return False
    fingerprint = engine.settings.get("engine_fingerprint")
    return fingerprint is not None and profile.get("engine_fingerprint") == fingerprint


#: Hashed into every arm's run_config. The backbone pair is arm-specific so an
#: InternVL3 arm does not record a Qwen module it never loaded, and vice versa.
SHARED_PROVENANCE = (
    "inference/revise.py",
    "inference/public_history_session.py",
    "inference/public_history_memory.py",
    "evaluate/vllm_eval/history.py",
    "evaluate/vllm_eval/eval_histories_public_budget.py",
    "inference/online_transcript.py", "inference/backends/beam_results.py",
    "inference/backends/vllm_http.py", "inference/streaming_vllm.py",
    "inference/streaming_config.py", "inference/streaming_infer.py",
    "inference/streaming_gate.py", "inference/streaming_arrival.py",
    "inference/streaming_planner.py", "inference/streaming_cot.py",
    "evaluate/vllm_eval/eval_qwen3vl_vllm.py")
BACKEND_PROVENANCE = {
    "qwen3vl": ("inference/backends/qwen3vl_vllm.py",
                "inference/backends/qwen3vl_prompt.py"),
    "internvl3": ("inference/backends/internvl3_vllm.py",
                  "inference/backends/internvl3_prompt.py",
                  "inference/conversation.py"),
    "internvl35": ("inference/backends/internvl3_vllm.py",
                   "inference/backends/internvl3_prompt.py",
                   "inference/conversation.py"),
    "livestar_vllm": ("inference/backends/internvl3_vllm.py",
                      "inference/backends/internvl3_prompt.py",
                      "inference/conversation.py",
                      "integrations/vllm_livestar_model/livestar_vllm_model/model.py",
                      "integrations/vllm_livestar_model/livestar_vllm_model/tome.py",
                      "integrations/vllm_livestar_model/livestar_vllm_model/checkpoint.py"),
    "qwen35": ("inference/backends/qwen3vl_vllm.py",
               "inference/backends/qwen3vl_prompt.py",
               "inference/backends/qwen35_prompt.py"),
}


def provenance(engine, backend="qwen3vl"):
    backend_paths = BACKEND_PROVENANCE.get(backend)
    if backend_paths is None:
        raise SystemExit("no vLLM provenance list for --backend %r" % backend)
    paths = [ROOT / path for path in backend_paths + SHARED_PROVENANCE]
    client_versions = {}
    try:
        client_versions["transformers"] = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        pass
    server = getattr(engine, "server_info", None) or {}
    return dict(
        engine=engine.settings,
        server=dict(
            versions=server.get("versions"),
            gpu=server.get("gpu"),
            server_instance_id=server.get("server_instance_id"),
            engine_fingerprint=server.get("engine_fingerprint"),
            plugin=server.get("plugin"),
        ),
        client={"versions": client_versions},
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        transport={"kind": "livestar_http", "schema": 1,
                   "base_url": getattr(engine, "base_url", None)},
        cuda_path=os.environ.get("CUDA_PATH"),
        ld_library_path=os.environ.get("LD_LIBRARY_PATH"))


def run_video(engine, args, config, ac, video_id, arrivals, manifest_hash, replay, profile,
              task_prompt=None):
    clock = ServiceClock(ac.clock)
    from evaluate.vllm_eval import history
    session_class = history.session_class(args, VLLMArrivalSession)
    if (getattr(args, "history_session", "inference") != "inference"
            or getattr(args, "history_audit", False)):
        engine.reset_cache(multimodal=True)
    session = session_class(engine, args, config, clock, replay_fires=replay,
                          task_prompt=task_prompt)
    session.video_id = video_id
    planner = None
    if ac.cot_mode != "off":
        planner = VLLMThoughtCoordinator(engine, ac, profile, clock, manifest_hash,
                                          chunk_tokens=args.think_chunk_tokens)
        session.planner = planner
    clock.origin = clock._anchor = time.perf_counter()
    clock.account_overhead = True
    fifo = ArrivalFIFO(arrivals, clock)
    session.fifo = fifo
    traces, deliveries, snapshots = [], [], []
    calls_start = len(engine.calls)
    try:
        for t in range(len(arrivals)):
            released = fifo.pop()
            arrival = released.arrival
            started = clock.now()
            row = dict(video_id=video_id, frame_id=arrival.frame_id, manifest_hash=manifest_hash,
                source_seconds=arrival.sample_time, evidence_source_time=arrival.evidence_source_time,
                scheduled_arrival=arrival.scheduled_arrival_offset, actual_release=released.actual_release,
                foreground_start=started, backlog_at_start=fifo.backlog())
            session.current_trace = row
            def foreground():
                image = engine.load_frame(arrival.path, arrival.image_sha256)
                fired = session.step_arrival(released, image, started)
                if not fired and getattr(args, "dump_planner_snapshots", False):
                    snapshots.append(snapshot_blueprint(session, manifest_hash))
                return fired
            fired, seconds = clock.measure(foreground)
            deadline = arrivals[t + 1].scheduled_arrival_offset if t + 1 < len(arrivals) else None
            is_last = t + 1 == len(arrivals)
            row.update(foreground_end=clock.now(), foreground_seconds=seconds, fire=fired,
                caption_epoch=len(session.fires), backlog_after_foreground=fifo.backlog(),
                next_arrival=deadline, grid=list(session.backend.loader.grid),
                tokens_per_frame=session.backend.tokens_per_frame, active_tokens=session.stm.token_count(),
                foreground_crossed_next_arrival=deadline is not None and clock.now() > deadline,
                raw_slack_seconds=0 if fired or deadline is None or fifo.backlog()
                                  else max(0, deadline - clock.now()))
            if fired:
                deliveries.append({**{k: row[k] for k in ("video_id", "frame_id", "manifest_hash",
                    "source_seconds", "scheduled_arrival", "actual_release", "foreground_start",
                    "fire_decision", "whole_caption_ready", "delivery_time")},
                    "caption": session.fires[-1].text, "fire_kind": session.fires[-1].kind,
                    "caption_epoch": len(session.fires)})
            traces.append(row)
            if planner is not None:
                planner.tick(session, row, fifo, deadline, is_last)
            clock.settle()
        session._validate_replay_completeness()
        clock.settle()
        drain = clock.now()
    except Exception as exc:
        partial = Path(args.out_dir) / (video_id + "_partial")
        partial.mkdir(exist_ok=True)
        write_json(partial / "failed_frame.json", dict(session.current_trace, error=repr(exc)))
        append_rows(partial / "frame_trace.jsonl", traces)
        append_rows(partial / "engine_calls.jsonl", engine.calls[calls_start:])
        if planner is not None:
            append_rows(partial / "planner_trace.jsonl", planner.trace)
        raise
    finally:
        fifo.close()
    calls = engine.calls[calls_start:]
    token_summary = summarize_engine_calls(calls)
    totals = token_totals_from_calls(calls)
    prompt_tokens = sum(c["prompt_tokens"] for c in calls if c.get("prompt_tokens") is not None)
    fires = [dict(frame_id=arrivals[int(f.t)].frame_id,
                  source_seconds=arrivals[int(f.t)].sample_time,
                  evidence_source_time=arrivals[int(f.t)].evidence_source_time, caption=f.text,
                  kind=f.kind)
             for f in session.fires]
    for event, record_fire in zip(session.fires, fires):
        if event.committed_prefix:
            record_fire['committed_prefix'] = event.committed_prefix
    if session.temporal_enabled or session.public_history_enabled:
        evidence_by_frame = {r["frame_id"]: r["revise_evidence"] for r in traces if r["fire"]}
        for record_fire in fires:
            record_fire["revise_evidence"] = evidence_by_frame[record_fire["frame_id"]]
    # Keep the historical fires/lines output schema. Ordinary sessions emit
    # only birth/commit, so each line has the same start and final timestamp.
    lines = [dict(source_seconds=arrivals[int(u.t_start)].sample_time,
                  final_source_seconds=arrivals[int(u.t_final)].sample_time,
                  caption=u.text, n_revisions=u.n_revisions)
             for u in session.narration]
    record = dict(schema="source_seconds_emissions_v1", video_id=video_id,
        manifest_hash=manifest_hash, fires=fires, lines=lines,
        source_result=[[f["source_seconds"], f["caption"]] for f in fires],
        legacy_matcher_compatible=False)
    delays = [d["delivery_time"] - d["scheduled_arrival"] for d in deliveries]
    summary = dict(video_id=video_id, frames=len(arrivals), fires=len(fires),
        executor_service_seconds=clock.service_seconds, drain_seconds=drain,
        foreground_service_seconds=sum(r["foreground_seconds"] for r in traces),
        background_seconds=planner.background_seconds if planner else 0,
        max_backlog=max(max(r["backlog_at_start"], r["backlog_after_foreground"],
                            r.get("backlog_after_background", 0)) for r in traces),
        arrival_to_commit=quantiles(delays),
        queue_seconds=quantiles(r["foreground_start"] - r["actual_release"] for r in traces),
        caption_cap_hits=sum(r.get("answer_hit_cap", False) for r in traces),
        foreground_next_arrival_misses=sum(r["foreground_crossed_next_arrival"] for r in traces),
        score_cache_fallbacks=sum(c["kind"] == "score_cache_fallback" for c in calls),
        cached_tokens=totals["cached_tokens"],
        prompt_tokens=prompt_tokens,
        generated_tokens=totals["generated_tokens"],
        engine_calls_by_kind=token_summary["by_kind"],
        beam_decode_tokens=totals["beam_decode_tokens"],
        first_token_latency_available=False,
        first_visible_token_ready=False,
        engine_prefill_decode_split="unavailable")
    kinds = [f.kind for f in session.fires]
    summary.update(commits=kinds.count(online_transcript.COMMIT), revises=kinds.count(online_transcript.REVISE),
                   revise_unchanged=session.stats.revise_unchanged, lines=len(session.narration))
    if session.temporal_enabled:
        metrics = [c["speculative_decoding"] for c in calls
                   if c.get("speculative_decoding") and c["kind"] == "answer"]
        proposed = sum(m["num_draft_tokens"] for m in metrics)
        accepted = sum(m["num_accepted_draft_tokens"] for m in metrics)
        summary["temporal_speculative"] = dict(
            requests_with_draft=sum(m.get("source_draft_tokens", 0) > 0 for m in metrics),
            proposed=proposed, accepted=accepted,
            acceptance_rate=accepted / proposed if proposed else None,
            first_token_generated_normally=True)
    artifacts = {"frame_trace.jsonl": traces, "delivered_wall.jsonl": deliveries,
                 "planner_snapshots.jsonl": snapshots,
                 "engine_calls.jsonl": [dict(c, video_id=video_id) for c in calls]}
    if planner is not None:
        summary["planner"] = planner.summary()
        for thought in planner.reasoning:
            thought["think_text"] = engine.tokenizer.decode(thought["think_ids"])
        artifacts.update({"planner_trace.jsonl": planner.trace, "planner_jobs.jsonl": planner.jobs,
                          "planner_fire_checks.jsonl": planner.fire_checks,
                          "reasoning_diagnostics.jsonl": planner.reasoning})
    if (getattr(args, "history_session", "inference") != "inference"
            or getattr(args, "history_audit", False)):
        try:
            history.annotate(record, summary, artifacts, args)
        except ValueError as error:
            partial = Path(args.out_dir) / (video_id + "_history_audit_failed")
            partial.mkdir(exist_ok=False)
            write_json(partial / "audit_error.json", dict(error=str(error)))
            append_rows(partial / "online_eval_result.jsonl", [record])
            append_rows(partial / "video_summary.jsonl", [summary])
            for name, rows in artifacts.items():
                append_rows(partial / name, rows)
            raise
    return record, summary, artifacts


def require_vllm_eval_identity(parser, args, config, ac):
    """vLLM eval: top-1 or mean-ppl, explicit gate knob, no retrieval/spec/planner."""
    from evaluate.vllm_eval import history
    history.validate(parser, args, config, ac)
    explicit_gate = (
        getattr(args, "gate_theta", None) is not None
        or getattr(args, "gate_alpha", None) is not None
    )
    if getattr(args, "vllm_spec_decode", "off") == "temporal" and (
            (args.backend not in ("qwen35", "internvl3", "livestar_vllm")
             and (args.backend != "qwen3vl" or args.model_kind != "instruct"))
            or ac.cot_mode != "off"):
        parser.error("--vllm-spec-decode temporal requires Qwen3-VL Instruct, Qwen3.5, InternVL3 or LiveStar-8B "
                     "with CoT off")
    if getattr(config.gate, "max_silence_seconds", 0.0) and (
            args.backend != "qwen35" or ac.cot_mode != "off"
            or getattr(args, "replay_fires", None)):
        parser.error("max silence needs plain --backend qwen35, CoT off and no replay")
    if (args.backend not in VLLM_BACKENDS or args.pro or config.memory.retrieval_enabled
            or config.spec_decode.enabled or config.spec_oracle.enabled or config.gate.recall_in_context
            or ac.planner_mode != "off" or ac.clock == "off" or config.gate.num_runs != 1
            or config.gate.k not in (0, 1, 2, 4) or config.gate.normalised or not explicit_gate):
        parser.error("select --backend %s, explicit clock and --gate-theta or --gate-alpha, "
                     "mean-ppl or top-1/2/4 gate; retrieval/spec/JSON planner off"
                     % "|".join(VLLM_BACKENDS))


def main(argv=None, *, defaults=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    engine_arguments(parser)
    parser.set_defaults(backend="qwen3vl", model_kind="instruct", vllm_spec_decode="temporal",
                        max_new_tokens=64, kv=True, no_retrieval=True,
                        gate_k=1, gate_exclude_special=True, l_max=2520)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--video-ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--replay-fires")
    parser.add_argument("--dump-planner-snapshots", action="store_true")
    if defaults:
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if getattr(args, "task_prompt_file", None):
        apply_task_prompt_file(args.task_prompt_file)
    apply_pro_preset(args)
    config, ac = streaming_config_from_args(args), arrival_config_from_args(args)
    reject_instruct_cot(parser, args, ac)
    require_vllm_eval_identity(parser, args, config, ac)
    if args.backend in INTERNVL_BACKENDS and getattr(args, "max_pixels", DEFAULT_MAX_PIXELS) != DEFAULT_MAX_PIXELS:
        # --max-pixels is Qwen's knob: InternVL tiles to 448x448 and its
        # per-frame cost is fixed by the service's max_dynamic_patch instead.
        parser.error("--max-pixels has no effect on --backend %s" % args.backend)
    if args.think_chunk_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("chunk size and video limit must be positive")
    if (not config.memory.kv_enabled or not config.memory.viscache_enabled
            or ac.planner_cache_limit_mib != 1024):
        parser.error("HF cache flags and per-task KV limits are not implemented here; prefix cache is a vllm serve setting")
    videos, manifest_hash = load_manifest(ac.manifest)
    subset = read_video_ids(args.video_ids)
    if subset:
        if set(subset) - set(videos):
            parser.error("subset contains videos absent from manifest")
        videos = {vid: videos[vid] for vid in subset}
    if args.limit:
        videos = dict(list(videos.items())[:args.limit])
    for frames in videos.values():
        if (frames[0].input_fps, frames[0].playback_rate) != (ac.input_fps, ac.playback_rate):
            parser.error("requested FPS/playback rate differs from manifest")
    replay = load_fire_replay(args.replay_fires, videos, manifest_hash) if args.replay_fires else {}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "frame_manifest.jsonl").write_bytes(Path(ac.manifest).read_bytes())
    if args.replay_fires:
        (out / "replay_fires.jsonl").write_bytes(Path(args.replay_fires).read_bytes())
    profile = json.loads(Path(ac.cost_profile).read_text()) if ac.cost_profile else None
    if ac.cot_mode != "off" and (not profile or profile.get("schema") != "qwen3vl_vllm_chunk_cost_v1"
        or profile.get("chunk_tokens") != args.think_chunk_tokens or profile.get("prompt") != COT_PROMPT
        or profile.get("think_cap") != ac.think_max_new_tokens):
        parser.error("CoT requires a matching vLLM chunk cost profile; HF profiles cannot be reused")
    engine = build_engine(args)
    if profile and not _http_profile_matches(profile, engine):
        raise ValueError("old in-process cost profile cannot be used for HTTP transport")
    args_dump = dict(vars(args))
    run = dict(protocol="qwen3vl_vllm_chunks_v1", args=args_dump, streaming=asdict(config),
        arrival=asdict(ac), manifest_hash=manifest_hash, selected_videos=list(videos),
        task_prompt=TASK_PROMPT, cot_prompt=COT_PROMPT,
        **provenance(engine, getattr(args, "backend", "qwen3vl")),
        timing="blocking engine calls plus executor overhead; startup/warmup excluded; no TTFT observation",
        cache_policy="engine-owned multimodal and prefix caches; fresh fallback if score labels were cached",
        thinking_policy="greedy chunks on immutable snapshot; exact text IDs resubmitted; no HF KV",
        hf_feature_cache=False, per_task_hf_cache_limit_applied=False,
        quality_scoring="none")
    if (args.history_session != "inference" or getattr(args, "history_audit", False)):
        from evaluate.vllm_eval import history
        run["history_ablation"] = history.protocol(args)
    write_json(out / "run_config.json", null_inert(run, args, config))
    if profile:
        (out / "cost_profile.json").write_bytes(Path(ac.cost_profile).read_bytes())
    with experiment(engine, "eval"):
        engine.reset_cache(multimodal=True)
        from PIL import Image
        warm = out / "warmup.jpg"
        Image.new("RGB", (720, 1280), (70, 100, 140)).save(warm)
        frame = engine.load_frame(warm)
        question = "Describe briefly. <image>\n"
        answer = engine.generate(engine.prepare([], question, [frame]), max_tokens=16)
        engine.score(engine.prepare([], question, [frame], caption=answer["text"]))
        engine.reset_cache()
        summaries = []
        for vid, arrivals in videos.items():
            engine.reset_cache()
            try:
                record, summary, artifacts = run_video(engine, args, config, ac, vid, arrivals,
                                                       manifest_hash, replay.get(vid), profile)
            except Exception as exc:
                append_rows(out / "failures.jsonl", [dict(video_id=vid, error=repr(exc))])
                raise
            for name, rows in artifacts.items():
                append_rows(out / name, rows)
            append_rows(out / "online_eval_result.jsonl", [record])
            append_rows(out / "video_summary.jsonl", [summary])
            summaries.append(summary)
            service = sum(r["executor_service_seconds"] for r in summaries)
            total = dict(completed_videos=len(summaries), requested_videos=len(videos),
                frames=sum(r["frames"] for r in summaries), fires=sum(r["fires"] for r in summaries),
                executor_service_seconds=service, processing_fps_by_service=sum(r["frames"] for r in summaries) / service,
                background_seconds=sum(r["background_seconds"] for r in summaries),
                score_cache_fallbacks=sum(r["score_cache_fallbacks"] for r in summaries),
                cot_consumed_fires=sum(r.get("planner", {}).get("cot_consumed_fires", 0) for r in summaries),
                max_backlog=max(r["max_backlog"] for r in summaries),
                note="development timing; compare only matched manifests/fire rates; no quality claim")
            write_json(out / "summary.json", total)
            print(vid, summary["frames"], "frames", summary["fires"], "fires", round(summary["executor_service_seconds"], 3), "s", flush=True)


if __name__ == "__main__":
    main()
