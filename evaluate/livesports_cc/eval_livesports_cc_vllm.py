#!/usr/bin/env python3
"""LiveSports-3K-CC generation for Qwen3.5 / InternVL3 vLLM backends."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import (
    PREDICTION_NAME,
    STATS_NAME,
    TRACE_NAME,
    compute_semantic_run_hash,
    write_atomic_event,
    write_failed_event,
)
from evaluate.livesports_cc.protocol import (
    INSTRUCTED_PROMPT_VERSION,
    PROMPT_VERSION,
    SAMPLE_RULE_VERSION,
    SCHEMA_VERSION,
    ProtocolError,
    pred_from_vllm_off,
    prediction_row,
    prompt_for_event,
    render_prompt,
    sha256_file,
    sha256_text,
)
from evaluate.livesports_cc.runutil import (
    add_common_generate_arguments,
    env_versions,
    event_dir,
    file_sha256_map,
    git_identity,
    gpu_identity,
    load_assigned_events,
    skip_complete,
    write_run_config_or_resume,
)

from streaming_arrival import load_manifest
from streaming_config import (
    DEFAULT_MAX_PIXELS,
    StreamingProfile,
    add_arrival_arguments,
    add_streaming_arguments,
    apply_pro_preset,
    arrival_config_from_args,
    streaming_config_from_args,
)
from backends.vllm_http import experiment
from evaluate.vllm_eval import eval_qwen3vl_vllm as V


CC_SOURCE = (
    "evaluate/livesports_cc/eval_livesports_cc_vllm.py",
    "evaluate/livesports_cc/protocol.py",
    "evaluate/livesports_cc/artifacts.py",
)


def cc_source_files(backend):
    """CC files plus the shared vLLM driver's own per-backend provenance list."""
    if backend not in V.BACKEND_PROVENANCE:
        raise SystemExit("no vLLM provenance list for --backend %r" % backend)
    files = CC_SOURCE + V.SHARED_PROVENANCE + V.BACKEND_PROVENANCE[backend]
    return tuple(dict.fromkeys(files))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    V.engine_arguments(parser)
    add_common_generate_arguments(parser)
    parser.set_defaults(
        backend="qwen3vl", model_kind="instruct", vllm_spec_decode="temporal",
        max_new_tokens=64, kv=True, no_retrieval=True,
        gate_k=1, gate_exclude_special=True, l_max=2520,
        clock="virtual", playback_rate=1.0, input_fps=1.0,
        caption_sampling="greedy", cot_mode="off", planner_mode="off",
        dump_planner_snapshots=False,
    )
    return parser


def read_instruction(args):
    """The system's own task instruction (--task-prompt-file), newline-normalised."""
    path = getattr(args, "task_prompt_file", None)
    return render_prompt(Path(path).read_text(encoding="utf-8")) if path else None


def resolve_configs(args):
    apply_pro_preset(args)
    config = streaming_config_from_args(args)
    ac = arrival_config_from_args(args)
    return config, ac.__class__(**{**asdict(ac), "manifest": args.frame_manifest})


def run_semantics(args, config, ac, manifest_hash, instruction):
    """Everything that can change a prediction. Resume refuses on any difference.

    The service URL is scheduling, not semantics: the engine is pinned by its
    configuration fingerprint in run_config instead.
    """
    semantic = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION if instruction is None else INSTRUCTED_PROMPT_VERSION,
        "task_instruction_sha256": None if instruction is None else sha256_text(instruction),
        "sample_rule_version": SAMPLE_RULE_VERSION,
        "backend": args.backend,
        "model_identity": {
            "model_path": args.model_path,
            "model_kind": getattr(args, "model_kind", None),
        },
        "source_sha256": file_sha256_map(ROOT, cc_source_files(args.backend)),
        "events_sha256": sha256_file(args.events),
        "frame_manifest_sha256": manifest_hash,
        "event_ids_sha256": sha256_file(args.event_ids),
        "streaming": json.loads(json.dumps(asdict(config), default=str)),
        "decode_params": {
            "gate_k": args.gate_k,
            "gate_theta": args.gate_theta,
            "gate_alpha": getattr(args, "gate_alpha", None),
            "vllm_spec_decode": getattr(args, "vllm_spec_decode", "off"),
            "history_session": getattr(args, "history_session", "inference"),
            "revision_ratio": getattr(args, "revision_ratio", 0.1),
            "revision_off": getattr(args, "revision_off", False),
            "max_new_tokens": args.max_new_tokens,
            "l_max": args.l_max,
            "caption_sampling": "greedy",
            "max_pixels": getattr(args, "max_pixels", None),
        },
        "clock_params": {
            "clock": ac.clock,
            "input_fps": ac.input_fps,
            "playback_rate": ac.playback_rate,
            "eof_policy": "flush_after_last_sample",
            "deadline_admission": "required",
            "realtime": False,
        },
    }
    semantic["semantic_run_hash"] = compute_semantic_run_hash(semantic)
    return semantic


def pin_engine(run_path, provenance):
    """Record the engine once; a resume on a differently configured engine fails."""
    merged = json.loads(run_path.read_text(encoding="utf-8"))
    pinned = merged.get("engine_provenance")
    fingerprint = provenance["server"].get("engine_fingerprint")
    if pinned and pinned["server"].get("engine_fingerprint") != fingerprint:
        raise SystemExit("engine fingerprint differs from the one this run started on")
    merged["engine_provenance"] = pinned or provenance
    instances = merged.setdefault("server_instances", [])
    instance = dict(id=provenance["server"].get("server_instance_id"),
                    base_url=provenance["transport"].get("base_url"))
    if instance not in instances:
        instances.append(instance)
    run_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.backend not in V.VLLM_BACKENDS:
        parser.error("--backend must be one of: " + ", ".join(V.VLLM_BACKENDS))
    if args.pro:
        parser.error("vLLM CC driver does not use --pro")
    instruction = read_instruction(args)
    config, ac = resolve_configs(args)
    V.reject_instruct_cot(parser, args, ac)
    V.require_vllm_eval_identity(parser, args, config, ac)
    if args.backend in V.INTERNVL_BACKENDS and getattr(args, "max_pixels", DEFAULT_MAX_PIXELS) != DEFAULT_MAX_PIXELS:
        parser.error("--max-pixels has no effect on InternVL-family backends")
    if ac.clock != "virtual" or ac.playback_rate != 1 or ac.input_fps != 1:
        parser.error("first-edition CC vLLM arms use --clock virtual --playback-rate 1 --input-fps 1")
    assigned = load_assigned_events(args.events, args.event_ids, args.shard_id, args.num_shards)
    videos, manifest_hash = load_manifest(args.frame_manifest)
    missing = [item.key for item in assigned if item.key not in videos]
    if missing:
        raise SystemExit("frame manifest missing events: %s" % missing[:5])
    for item in assigned:
        frames = videos[item.key]
        if (frames[0].input_fps, frames[0].playback_rate) != (ac.input_fps, ac.playback_rate):
            parser.error("requested FPS/playback rate differs from manifest")
    semantic = run_semantics(args, config, ac, manifest_hash, instruction)
    run_config = dict(semantic)
    run_config.update({
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "out_dir": str(Path(args.out_dir).resolve()),
        "task_prompt_file": getattr(args, "task_prompt_file", None),
        "task_instruction": instruction,
        "git": git_identity(ROOT),
        "gpu": gpu_identity(),
        "env": env_versions(),
        "empty_output_policy": "successful empty pred is scored; exceptions are FAILED",
    })
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "n_assigned": len(assigned),
            "semantic_run_hash": semantic["semantic_run_hash"],
            "backend": args.backend,
            "prompt_version": semantic["prompt_version"],
        }, indent=2))
        return
    write_run_config_or_resume(args.out_dir, run_config, resume=args.resume)
    args.out_dir = str(Path(args.out_dir).resolve())
    engine = V.build_engine(args)
    if args.backend == "internvl3":
        tiling = engine.settings.get("mm_processor_kwargs") or {}
        for key, expected in (
            ("min_dynamic_patch", 1),
            ("max_dynamic_patch", 1),
            ("dynamic_image_size", False),
            ("use_thumbnail", False),
        ):
            if tiling.get(key) != expected:
                raise SystemExit("InternVL3 tiling %s=%r != %r" % (key, tiling.get(key), expected))
    pin_engine(Path(args.out_dir) / "run_config.json", V.provenance(engine, args.backend))

    with experiment(engine, "livesports_cc"):
        engine.reset_cache(multimodal=True)
        for item in assigned:
            dest = event_dir(args.out_dir, item.key)
            if args.resume and skip_complete(args.out_dir, item, semantic["semantic_run_hash"]):
                print("skip", item.key, flush=True)
                continue
            engine.reset_cache()
            arrivals = videos[item.key]
            prompt, rendered = prompt_for_event(item, instruction)
            try:
                record, summary, artifacts = V.run_video(
                    engine, args, config, ac, item.key, arrivals, manifest_hash,
                    None, None, task_prompt=rendered,
                )
                pred_text = ("\n".join(row["caption"] for row in record["public_lines"])
                             if "public_lines" in record else pred_from_vllm_off(record))
                if item.event.preasr_text and item.event.preasr_text in pred_text:
                    raise ProtocolError("prediction leaked preasr on %s" % item.key)
                pred = prediction_row(item.event, pred_text)
                stats = dict(summary)
                stats.update({
                    "event_key": item.key,
                    "index": item.index,
                    "n_delivered": len(record.get("utterances") or record.get("fires") or []),
                    "n_words": len(pred_text.split()) if pred_text else 0,
                    "empty_pred": pred_text == "",
                    "eof_policy": "flush_after_last_sample",
                    "wm_calls": (summary.get("engine_calls_by_kind") or {}).get("beam", {}).get("n", 0),
                    "wm_seconds": summary.get("wm_seconds", 0.0),
                    "drain_seconds": summary.get("drain_seconds", 0.0),
                })
                trace = {
                    "event_key": item.key,
                    "prompt_sha256": sha256_text(prompt),
                    "task_prompt": rendered,
                    "record": record,
                    "wm_trace": artifacts.get("wm_trace.jsonl") or [],
                    "engine_calls": artifacts.get("engine_calls.jsonl") or [],
                    "delivered_wall": artifacts.get("delivered_wall.jsonl") or [],
                    "frame_trace": artifacts.get("frame_trace.jsonl") or [],
                }
                write_atomic_event(
                    dest,
                    {PREDICTION_NAME: pred, STATS_NAME: stats, TRACE_NAME: trace},
                    {
                        "run_hash": semantic["semantic_run_hash"],
                        "event_key": item.key,
                        "index": item.index,
                        "prompt_sha256": sha256_text(prompt),
                        "n_frames": len(arrivals),
                    },
                    event=item.event,
                )
                print("ok", item.key, "frames", len(arrivals),
                      "fires", summary.get("fires"), flush=True)
            except Exception as exc:
                write_failed_event(dest, {
                    "event_key": item.key,
                    "error": repr(exc),
                    "failed_frame": None,
                })
                raise


if __name__ == "__main__":
    main()
