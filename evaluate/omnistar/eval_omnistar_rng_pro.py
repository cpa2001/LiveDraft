"""Run the OmniStar-RNG online protocol through the LiveStarPro harness.

`inference/streaming_infer.py` is the released LiveStar/LiveStarPro entry point,
but it reads a video file. The RNG benchmark instead supplies a per-sample list
of pre-extracted frames, so this driver feeds those frames to the same
`StreamingSession` and writes `online_eval_result.jsonl` in the format
`evaluate/omnistar/score_rng.py` expects.

    # LiveStarPro: peak-end STM + recursive event tree + gated recall + KV cache
    python -m evaluate.omnistar.eval_omnistar_rng_pro --pro --alpha 1.03 --out-dir eval_result/pro_a1.03

    # same harness with the Pro machinery off (LiveStar control)
    python -m evaluate.omnistar.eval_omnistar_rng_pro --no-tshm --no-retrieval --alpha 1.03 \
        --out-dir eval_result/proharness_base_a1.03

Frames are sampled at 1 fps, so frame index == second == the timestamp the
scorer expects.
"""

import argparse
import os
import sys
import types

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from evaluate import REPO_ROOT as _REPO_PATH
REPO_ROOT = str(_REPO_PATH)

import streaming_infer  # noqa: E402
from backends import make_backend  # noqa: E402
from backends.livestar import LiveStarBackend  # noqa: E402
from streaming_config import (StreamingProfile, DEFAULT_MAX_PIXELS,  # noqa: E402
                              add_streaming_arguments, apply_pro_preset,
                              resolve_backend_args, streaming_config_from_args,
                              validate_config)
from streaming_infer import StreamingSession  # noqa: E402
from streaming_observability import RiseTraceSink, SpecOracleSink  # noqa: E402
from evaluate.common.eval_io import (_prune_dump_to_seen, _retry, append_jsonl,  # noqa: E402,F401
                     done_video_ids, read_samples,
                     read_video_ids, resolve_frame_path, transcript_record,
                     write_run_config)
from evaluate.common.eval_timing import STAGES  # noqa: E402
from evaluate.omnistar.anticipation_oracle import (load_fire_schedule, load_gt_segments,  # noqa: E402
                                 next_event_caption)

# The eval jsonl and the SFT data label frames from 1; streaming_infer.py's demo
# path labels them from 0. Match the benchmark (and the LiveStar eval run).
streaming_infer.FRAME_LABEL_OFFSET = 1


def _retry_open(path):
    """Restores the retry-on-transient-OSError this file's frame loaders always
    had, now that both are backed by LiveStarBackend's tiling instead of a
    bare Image.open(...). Injected rather than hardcoded into backends/livestar.py
    because backends/ sits under inference/ and cannot import evaluate/eval_io.
    """
    return _retry(lambda: Image.open(path).convert("RGB"), what=f"read {path}")


def load_frames(image_paths, root_dir, input_size=448, max_num=1):
    """Load one CPU tensor per frame in stream order via ``LiveStarBackend``."""
    return LiveStarBackend(model=None, tokenizer=None, opener=_retry_open).load_frames_list(
        image_paths, root_dir, input_size=input_size, max_num=max_num)


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=os.path.join(REPO_ROOT, "inference"))
    p.add_argument("--eval-file", default=os.path.join(REPO_ROOT, "OmniStar-RNG", "RNG_task_eval.jsonl"))
    p.add_argument("--frames-root", default=os.path.join(REPO_ROOT, "OmniStar-RNG"))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--task-prompt-file", default=None,
        help="replace the streaming task instruction with this file's "
             "contents. The instruction is a module constant "
             "(streaming_infer.TASK_PROMPT), NOT the eval file's question -- "
             "this driver never reads that -- so --eval-file cannot change it "
             "and a variant study needs this flag. Set only for prompt "
             "experiments: it breaks comparability with every committed arm, "
             "which all share the shipping instruction. Recorded in "
             "run_config.json so a run says which prompt it ran.")
    p.add_argument("--video-ids", default=None,
                   help="file of video ids, one per line. The same subsets the base "
                        "harness uses (eval_result/inputs/subsets/*.txt), so a Pro reading "
                        "lands on the same videos as the LiveStar one it is read against.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--replay-fires", default=None,
                   help="online_eval_result.jsonl of a commit-only run: fire at "
                        "exactly its timestamps and nowhere else. The gate still "
                        "scores every frame (Peak-End keeps its frame scores) but "
                        "no longer decides. Requires --spec-decode off.")
    p.add_argument("--anticipate-next-gt", default=None,
                   help="optional next-event oracle ablation path (RNG_task_eval.txt)")
    p.add_argument("--stage-breakdown", action="store_true",
                   help="split each video by model STAGE -- vit / score / prefill / "
                        "decode / gen_tail -- using the same StageTimer the base "
                        "harness uses. Installed by WRAPPING the loaded model, so "
                        "the numerics are unchanged; the per-token sync it adds "
                        "means absolute seconds from a timed run must not be mixed "
                        "with those from an untimed one.")
    add_streaming_arguments(p, StreamingProfile.OMNISTAR)
    args = p.parse_args()
    if getattr(args, "task_prompt_file", None):
        with open(args.task_prompt_file, encoding="utf-8") as handle:
            text = handle.read()
        if not text.endswith("\n"):
            text += "\n"
        # Same mechanism evaluate/ already uses for FRAME_LABEL_OFFSET: the
        # instruction is one module constant read by _frame_question and
        # _derive_history, so rebinding it here reaches both without giving
        # StreamingSession a new parameter.
        streaming_infer.TASK_PROMPT = text
    apply_pro_preset(args)
    validate_config(args, parser=p)
    resolve_backend_args(p, args, stage1_base_driver=True)
    return args


def main():
    args = build_args()
    config = streaming_config_from_args(args)
    rise_trace = RiseTraceSink(config.dump_rise, failure_policy="raise")
    spec_oracle = SpecOracleSink(
        config.spec_oracle.path, failure_policy="raise",
        append_fn=append_jsonl,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "online_eval_result.jsonl")
    stats_path = os.path.join(args.out_dir, "session_stats.jsonl")

    mode = "LiveStarPro" if args.pro else "LiveStar (base)"
    gate = ("LiveStar mean gate alpha=%.3f" % args.alpha if args.gate_k == 0 else
            "revise k=%d alpha_k=%s theta=%.4f%s" % (
                args.gate_k,
                ("%.4g" % args.gate_alpha) if args.gate_alpha else "-",
                streaming_infer._resolve_theta(args),
                " no-eos" if args.gate_exclude_special else ""))
    print("== %s | %s | L_max=%s | retrieval=%s gap=%d kv=%s tshm=%s ==" %
          (mode, gate, "inf" if args.no_tshm else args.l_max,
           (not args.no_retrieval), args.recall_min_gap, args.kv, not args.no_tshm),
          flush=True)

    backend = make_backend(
        getattr(args, "backend", "livestar"), args.model_path, device="cuda",
        max_pixels=getattr(args, "max_pixels", DEFAULT_MAX_PIXELS),
        tokens_per_frame=getattr(args, "tokens_per_frame", None),
        opener=_retry_open,
    )
    model, tokenizer = backend.model, backend.tokenizer

    if args.stage_breakdown:
        # prefill absorbs a forced prefix and decode is the only stage prefix
        # reuse can delete, so this split is the one the reuse question needs.
        STAGES.install(model)

    gen_cfg = dict(temperature=0.0, max_new_tokens=args.max_new_tokens,
                   top_p=0.1, num_beams=1, repetition_penalty=1.05)

    replay_path = getattr(args, "replay_fires", None)
    gt_path = getattr(args, "anticipate_next_gt", None)
    replay = load_fire_schedule(replay_path) if replay_path else None
    gt_segments = load_gt_segments(gt_path) if gt_path else None
    if replay is not None or gt_segments is not None:
        print("== ablation: replay=%s anticipate-next-gt=%s ==" % (
            replay_path, gt_path), flush=True)

    samples = read_samples(args.eval_file, args.limit, read_video_ids(args.video_ids))
    seen = done_video_ids(out_path) if args.resume else set()
    if args.resume and config.dump_rise:
        _prune_dump_to_seen(config.dump_rise, seen)
    if args.resume and config.spec_oracle.path:
        _prune_dump_to_seen(config.spec_oracle.path, seen)

    # Written on the first video this run actually processes (see
    # write_run_config's docstring): under --resume that is not necessarily
    # sample 0, so this is gated on the loop rather than on vi == 0.
    wrote_run_config = False

    with torch.no_grad():
        for data in tqdm(samples, desc=mode):
            image_path = [resolve_frame_path(p, args.frames_root) for p in data["image"]]
            video_id = os.path.basename(os.path.dirname(image_path[0]))
            if video_id in seen:
                continue

            frames_px = backend.load_frames_list(
                image_path, args.frames_root, max_num=args.max_num)
            if not wrote_run_config:
                effective_l_max = (config.memory.l_max
                                   if config.memory.tshm_enabled else 10**9)
                write_run_config(
                    args.out_dir, backend,
                    extra={"l_max": effective_l_max,
                           "tshm": config.memory.tshm_enabled,
                           "retrieval": not getattr(args, "no_retrieval", False),
                           "kv": bool(getattr(args, "kv", False)),
                           "recall_min_gap": getattr(args, "recall_min_gap", None),
                           # Which instruction this run actually used. A prompt
                           # variant is invisible in every other artifact, so
                           # without this a reader cannot tell a variant arm
                           # from a shipping one.
                           "task_prompt": streaming_infer.TASK_PROMPT})
                wrote_run_config = True
            STAGES.reset()
            session_kwargs = dict(config=config, rise_trace=rise_trace, backend=backend)
            if config.spec_oracle.enabled:
                session_kwargs["spec_oracle"] = spec_oracle
            if replay is not None:
                if video_id not in replay:
                    raise SystemExit("no fire schedule for %s in %s"
                                     % (video_id, replay_path))
                schedule = replay[video_id]
                if schedule[-1] >= len(frames_px):
                    raise SystemExit("%s: schedule fires at t=%d but only %d frames"
                                     % (video_id, schedule[-1], len(frames_px)))
                session_kwargs["replay_fires"] = schedule
            if gt_segments is not None:
                if video_id not in gt_segments:
                    raise SystemExit("no GT segments for %s in %s"
                                     % (video_id, gt_path))
                segments = gt_segments[video_id]
                session_kwargs["anticipation"] = (
                    lambda t, _segments=segments: next_event_caption(_segments, t)
                )
            sess = StreamingSession(
                model, tokenizer, dict(gen_cfg), frames_px, args,
                **session_kwargs,
            )
            sess.video_id = video_id
            summary = sess.run(len(frames_px))

            record = transcript_record(video_id, sess.narration, sess.fires)
            anticipation_used = getattr(sess, "anticipation_used", [])
            if gt_segments is not None:
                # One entry per fire, aligned with `fires`; None past the last event.
                record["anticipation"] = list(anticipation_used)
            append_jsonl(out_path, record)
            summary["video_id"] = video_id
            summary["n_recall"] = sum(1 for r in sess.recall_used if r)
            if gt_segments is not None:
                summary["n_anticipation"] = sum(1 for a in anticipation_used if a)
            summary.update(STAGES.snapshot())
            append_jsonl(stats_path, summary)

    print("result saved to:", out_path)
    print("per-video session stats:", stats_path)


if __name__ == "__main__":
    main()
