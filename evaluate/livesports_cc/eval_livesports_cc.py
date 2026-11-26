#!/usr/bin/env python3
"""LiveSports-3K-CC generation with the existing three HF backends."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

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
    PROMPT_VERSION,
    INSTRUCTED_PROMPT_VERSION,
    SAMPLE_RULE_VERSION,
    SCHEMA_VERSION,
    ProtocolError,
    pred_from_livestar_narration,
    prediction_row,
    sha256_file,
    sha256_text,
    prompt_for_event,
    render_prompt,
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
    StreamingProfile,
    add_streaming_arguments,
    apply_pro_preset,
    resolve_backend_args,
    streaming_config_from_args,
    validate_config,
)
from streaming_infer import StreamingSession
from backends import make_backend
from evaluate.common.eval_io import _retry
from PIL import Image
import online_transcript


LIVE_SOURCE = (
    "inference/streaming_infer.py",
    "inference/streaming_config.py",
    "inference/streaming_gate.py",
    "inference/backends/__init__.py",
    "inference/backends/livestar.py",
    "evaluate/livesports_cc/eval_livesports_cc.py",
    "evaluate/livesports_cc/protocol.py",
    "evaluate/livesports_cc/artifacts.py",
    "evaluate/livesports_cc/runutil.py",
)


def hf_source_files():
    # Include the shared gate/memory/model helpers actually available to HF.
    paths = set(LIVE_SOURCE)
    for folder in (ROOT / "inference", ROOT / "inference/backends"):
        paths.update(str(p.relative_to(ROOT)) for p in folder.glob("*.py"))
    return tuple(sorted(paths))


def synchronize(backend):
    import torch
    device = backend.model.device
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


@contextmanager
def record_model_calls(model):
    """Host call timings; only event boundaries synchronize CUDA.

    Vision calls can enqueue asynchronous work. These are not GPU kernel times
    and need not sum to synchronized event time. No per-token synchronization.
    """
    calls, originals = [], {}
    for method, kind in (("_score_chat", "score"),
                         ("_generate_chat", "answer"),
                         ("extract_feature", "vision")):
        original = getattr(model, method)
        originals[method] = original
        def wrapped(*args, _fn=original, _kind=kind, **kwargs):
            started = time.perf_counter()
            result = _fn(*args, **kwargs)
            elapsed = time.perf_counter() - started
            row = {"kind": _kind, "host_seconds": elapsed}
            prepared = getattr(result, "prepared", None)
            ids = getattr(prepared, "input_ids", None)
            if ids is not None:
                row["prompt_tokens"] = int(ids.shape[-1])
            ids = getattr(result, "output_ids", None)
            if ids is not None:
                row["output_tokens"] = int(ids.shape[-1])
            ids = getattr(result, "token_ids", None)
            if ids is not None:
                row["scored_caption_tokens"] = len(ids)
            if _kind == "score":
                row["self_check"] = bool(kwargs.get("self_check"))
            calls.append(row)
            return result
        setattr(model, method, wrapped)
    try:
        yield calls
    finally:
        for method, original in originals.items():
            setattr(model, method, original)


def _retry_open(path):
    return _retry(lambda: Image.open(path).convert("RGB"), what="read %s" % path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_common_generate_arguments(parser)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--task-prompt-file")
    parser.add_argument("--progress-path", help="small status file outside timed work")
    parser.set_defaults(backend="livestar", max_new_tokens=64, max_num=1)
    return parser


def semantic_fields(args, config, events_hash, manifest_hash, event_ids_hash,
                    source_sha256, model_identity):
    decode = {
        "alpha": args.alpha,
        "gate_k": args.gate_k,
        "max_new_tokens": args.max_new_tokens,
        "max_num": args.max_num,
        "tshm": config.memory.tshm_enabled,
        "retrieval": config.memory.retrieval_enabled,
        "kv": config.memory.kv_enabled,
        "viscache": config.memory.viscache_enabled,
        "l_max": config.memory.l_max,
        "recall_min_gap": config.memory.recall_min_gap,
        "repetition_penalty": 1.05,
        "caption_sampling": "greedy",
    }
    fields = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "sample_rule_version": SAMPLE_RULE_VERSION,
        "backend": args.backend,
        "model_identity": model_identity,
        "source_sha256": source_sha256,
        "events_sha256": events_hash,
        "frame_manifest_sha256": manifest_hash,
        "event_ids_sha256": event_ids_hash,
        "decode_params": decode,
        "wm_params": {"wm_mode": "off"},
        "clock_params": {"clock": "off"},
        "streaming": asdict(config),
        "max_pixels": args.max_pixels,
        "tokens_per_frame": args.tokens_per_frame,
        "timing_protocol": "hf_event_cuda_boundaries_v1",
        "output_overlap_policy": "retain_generated_text_and_flag_v1",
    }
    instruction = (render_prompt(Path(args.task_prompt_file).read_text())
                   if args.task_prompt_file else None)
    fields["task_instruction_sha256"] = sha256_text(instruction) if instruction else None
    if instruction:
        fields["prompt_version"] = INSTRUCTED_PROMPT_VERSION
    fields["semantic_run_hash"] = compute_semantic_run_hash(fields)
    return fields


def model_identity_from_path(model_path: Path) -> dict:
    names = ["config.json", "tokenizer_config.json", "model.safetensors.index.json"]
    files = {}
    for name in names:
        path = model_path / name
        if path.is_file():
            files[name] = sha256_file(path)
    snap = model_path / "snapshot_manifest.json"
    snapshot = json.loads(snap.read_text(encoding="utf-8")) if snap.is_file() else None
    return {"model_path": str(model_path.resolve()), "files": files, "snapshot": snapshot}


def run_one(backend, args, config, prepared, arrivals):
    synchronize(backend)
    event_started = time.perf_counter()
    paths = [row.path for row in arrivals]
    frames_px = backend.load_frames_list(paths, "", max_num=args.max_num)
    frame_load_seconds = time.perf_counter() - event_started
    if len(frames_px) != len(arrivals):
        raise ProtocolError("loaded %d frames, manifest has %d" % (len(frames_px), len(arrivals)))
    gen_cfg = dict(
        temperature=0.0, max_new_tokens=args.max_new_tokens,
        top_p=0.1, num_beams=1, repetition_penalty=1.05,
    )
    instruction = (render_prompt(Path(args.task_prompt_file).read_text())
                   if args.task_prompt_file else None)
    prompt, rendered = prompt_for_event(prepared, instruction)
    started = time.perf_counter()
    sess = StreamingSession(
        backend.model, backend.tokenizer, dict(gen_cfg), frames_px, args,
        config=config, backend=backend, task_prompt=rendered,
    )
    sess.video_id = prepared.key
    with record_model_calls(backend.model) as calls:
        summary = sess.run(len(frames_px))
        synchronize(backend)
    elapsed = time.perf_counter() - started
    pred = pred_from_livestar_narration(sess.narration)
    row = prediction_row(prepared.event, pred)
    stats = dict(summary)
    by_kind = {}
    for call in calls:
        bucket = by_kind.setdefault(call["kind"], {"n": 0, "host_seconds": 0.0,
                                                   "prompt_tokens": 0, "output_tokens": 0})
        bucket["n"] += 1
        for name in ("host_seconds", "prompt_tokens", "output_tokens"):
            bucket[name] += call.get(name, 0)
    stats.update({
        "event_key": prepared.key,
        "index": prepared.index,
        "n_frames": len(arrivals),
        "n_delivered": len(sess.narration),
        "n_fires": len(sess.fires),
        "n_words": len(pred.split()) if pred else 0,
        "empty_pred": pred == "",
        "seconds": elapsed,
        "session_seconds": elapsed,
        "frame_load_seconds": frame_load_seconds,
        "executor_service_seconds": time.perf_counter() - event_started,
        "t_gen": sess.stats.t_gen,
        "t_ppl": sess.stats.t_ppl,
        "t_vit": sess.stats.t_vit,
        "timing_protocol": "hf_event_cuda_boundaries_v1",
        "timing_note": "session_seconds includes vision; executor includes frame preprocessing; model host calls are not GPU kernel times",
        "fps": len(arrivals) / elapsed,
        "backend_config": backend.run_config(),
        "engine_calls_by_kind": by_kind,
        "caption_cap_hits": sum(c.get("output_tokens", 0) >= args.max_new_tokens
                                for c in calls if c["kind"] == "answer"),
        "eof_policy": "session_run_complete",
    })
    # pred is joined exclusively from model-generated narration. Repeating
    # supplied context is a model quality outcome, not a transport/schema
    # failure. Keep it verbatim in the scored denominator, with an audit flag.
    stats["output_overlap"] = {
        "full_prompt": prepared.prompt in pred or prompt in pred,
        "full_preasr": bool(prepared.event.preasr_text
                            and prepared.event.preasr_text in pred),
        "policy": "retain_generated_text_and_flag_v1",
    }
    trace = {
        "event_key": prepared.key,
        "prompt_sha256": sha256_text(prompt),
        "rendered_prompt_sha256": sha256_text(rendered),
        "engine_calls": calls,
        "fires": [asdict(event) for event in sess.fires],
        "narration": online_transcript.as_dicts(sess.narration),
        "task_prompt": rendered,
    }
    return row, stats, trace


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.backend not in ("livestar", "internvl3", "qwen3vl"):
        parser.error("HF driver supports livestar, internvl3 and qwen3vl")
    apply_pro_preset(args)
    validate_config(args, parser=parser)
    resolve_backend_args(parser, args, stage1_base_driver=True)
    if args.pro and args.no_tshm:
        parser.error("do not pass --no-tshm with --pro; the preset does not undo it")
    config = streaming_config_from_args(args)
    assigned = load_assigned_events(args.events, args.event_ids, args.shard_id, args.num_shards)
    videos, manifest_hash = load_manifest(args.frame_manifest)
    missing = [item.key for item in assigned if item.key not in videos]
    if missing:
        raise SystemExit("frame manifest missing events: %s" % missing[:5])
    source_sha256 = file_sha256_map(ROOT, hf_source_files())
    model_identity = model_identity_from_path(Path(args.model_path))
    semantic = semantic_fields(
        args, config, sha256_file(args.events), manifest_hash,
        sha256_file(args.event_ids), source_sha256, model_identity,
    )
    run_config = dict(semantic)
    run_config.update({
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "out_dir": str(Path(args.out_dir).resolve()),
        "pro": bool(args.pro),
        "git": git_identity(ROOT),
        "gpu": gpu_identity(),
        "env": env_versions(),
        "empty_output_policy": "successful empty pred is scored; exceptions are FAILED",
        "args": {
            "alpha": args.alpha,
            "gate_k": args.gate_k,
            "max_new_tokens": args.max_new_tokens,
            "l_max": args.l_max,
            "pro": bool(args.pro),
            "no_tshm": bool(args.no_tshm),
            "no_retrieval": bool(args.no_retrieval),
            "kv": bool(args.kv),
            "recall_min_gap": args.recall_min_gap,
        },
    })
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "n_assigned": len(assigned),
            "semantic_run_hash": semantic["semantic_run_hash"],
            "manifest_hash": manifest_hash,
        }, indent=2))
        return
    write_run_config_or_resume(args.out_dir, run_config, resume=args.resume)
    backend = None
    completed = 0
    import torch
    with torch.no_grad():
        for item in assigned:
            dest = event_dir(args.out_dir, item.key)
            if args.resume and skip_complete(args.out_dir, item, semantic["semantic_run_hash"]):
                print("skip", item.key, flush=True)
                continue
            if backend is None:
                backend = make_backend(
                    args.backend, args.model_path, device="cuda", opener=_retry_open,
                    max_pixels=args.max_pixels, tokens_per_frame=args.tokens_per_frame,
                )
            try:
                pred, stats, trace = run_one(backend, args, config, item, videos[item.key])
                write_atomic_event(
                    dest,
                    {PREDICTION_NAME: pred, STATS_NAME: stats, TRACE_NAME: trace},
                    {
                        "run_hash": semantic["semantic_run_hash"],
                        "event_key": item.key,
                        "index": item.index,
                        "prompt_sha256": trace["prompt_sha256"],
                        "n_frames": len(videos[item.key]),
                    },
                    event=item.event,
                )
                print("ok", item.key, "frames", len(videos[item.key]),
                      "delivered", stats["n_delivered"], flush=True)
                completed += 1
                if args.progress_path:
                    from evaluate.livesports_cc.artifacts import atomic_write_json
                    atomic_write_json(args.progress_path, {
                        "last_event": item.key, "updated_unix": time.time(),
                        "completed_events": completed,
                        "last_seconds": stats["executor_service_seconds"],
                    })
            except Exception as exc:
                write_failed_event(dest, {
                    "event_key": item.key,
                    "error": repr(exc),
                    "failed_frame": None,
                })
                raise


if __name__ == "__main__":
    main()
