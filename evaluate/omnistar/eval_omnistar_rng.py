"""Reproduce the LiveStar OmniStar-RNG numbers.

Same inference logic as `eval_benchmark.py`, but with the hardcoded paths turned
into flags, the missing `root_dir` argument of `load_images` supplied, and the
`decord` import made optional (the RNG protocol reads pre-extracted frames, not
videos).

    python -m evaluate.omnistar.eval_omnistar_rng --stage online
    python -m evaluate.omnistar.eval_omnistar_rng --stage offline
    python -m evaluate.omnistar.eval_omnistar_rng --stage ppl
"""

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from evaluate import REPO_ROOT as _REPO_PATH
REPO_ROOT = str(_REPO_PATH)
from backends import make_backend  # noqa: E402
from backends.livestar import LiveStarBackend  # noqa: E402
from gate_core import gate_and_locate  # noqa: E402
from streaming_config import add_backend_arguments, resolve_backend_args  # noqa: E402
from evaluate.common.eval_io import (_prune_dump_to_seen, _retry, append_jsonl,  # noqa: E402
                     done_video_ids, frame_to_timestamp, read_samples,
                     read_video_ids, resolve_frame_path, write_run_config)
from evaluate.common.eval_timing import (FrameTimer, LogitsProcessor, LogitsProcessorList,  # noqa: E402,F401
                         SpeedMeter, StageTimer, STAGES, _Phase, _TokenClock)


def _retry_open(path):
    """The retry wrapping load_images and online_inference_evaluate's
    backend.load_frames_concat both need. Injected into LiveStarBackend
    (backends/ sits under inference/ and cannot import evaluate/eval_io)
    so retry-on-transient-OSError survives both loaders' move onto the
    shared backend tiling code.
    """
    return _retry(lambda: Image.open(path).convert("RGB"), what=f"read {path}")


def load_images(image_paths, root_dir, input_size=448, max_num=6):
    """Load and tile frames using the shared ``LiveStarBackend`` preprocessing."""
    backend = LiveStarBackend(model=None, tokenizer=None, opener=_retry_open)
    return backend.load_frames_concat(
        image_paths, root_dir, input_size=input_size, max_num=max_num)


def _dump(args, video_id, t, t0, fired, kind, ppl, threshold, token_ids, nll, base_nll, j=None):
    """Append one scoring record to the rise dump. No-op unless --dump-rise is set.

    Floats are rounded to 5 decimals: three orders below the ~0.1 nats numerical
    noise the dump exists to measure, and it keeps the file around 100 MB rather
    than 400 MB for a 200-video run.
    """
    if not args.dump_rise:
        return
    append_jsonl(args.dump_rise, {
        "video_id": video_id, "t": int(t), "t0": int(t0), "fired": bool(fired),
        "kind": kind, "ppl": round(float(ppl), 5), "threshold": round(float(threshold), 5),
        "alpha": float(args.decode_factor),
        "token_ids": [int(x) for x in token_ids],
        "nll": [round(float(x), 5) for x in nll],
        "base_nll": [round(float(x), 5) for x in base_nll],
        "j": (None if j is None else int(j)),
    })


generation_config = dict(
    temperature=0.0,
    max_new_tokens=1024,
    top_p=0.1,
    num_beams=1,
    repetition_penalty=1.05,
)


def resolve_gate_threshold(parser, args):
    """Fold --gate-alpha into the knobs the run actually reads.

    alpha_k is the reported knob and theta the implementation one; they are the
    same number in different coordinates (theta = log alpha_k), so accepting
    both and silently preferring one would hide a contradiction rather than
    resolve it.
    """
    if args.gate_alpha is None:
        return
    if args.gate_theta is not None:
        raise SystemExit("pass --gate-alpha or --gate-theta, not both "
                         "(theta = log(alpha_k); giving both can only disagree)")
    if args.gate_alpha <= 0:
        raise SystemExit("--gate-alpha is a perplexity ratio and must be > 0")
    args.gate_theta = math.log(args.gate_alpha)
    # At k=0 the gate is LiveStar's own expression against --decode-factor and
    # never reads theta, so alpha_k has to land there too -- otherwise it would
    # be accepted and silently ignored, the worst of the three outcomes.
    if args.gate_k == 0:
        if args.decode_factor != parser.get_default("decode_factor") \
                and args.decode_factor != args.gate_alpha:
            raise SystemExit(
                "--gate-alpha %g and --decode-factor %g disagree, and at --gate-k 0 they are "
                "the same knob" % (args.gate_alpha, args.decode_factor))
        args.decode_factor = args.gate_alpha


_FRAME_MARKER_LINE = re.compile(r"^Frame-\d+: <image>$")


def normalize_birth_question(question, video_id):
    """Keep exactly one frame marker in the birth question.

    Exactly 1 of the 200 eval videos (id TE7Uqt72a90, index 4 in
    RNG_task_eval.jsonl) has conversations[0]["value"] ending with two frame
    markers ("Frame-1: <image>\\nFrame-2: <image>\\n") instead of one. Both
    backends' marker-substitution assumes one marker per frame actually
    supplied at that step (one frame, at i == 0's batch_frame == 1), and
    LiveStar's rfind-based substitution tolerates the mismatch silently and
    wrongly -- the first marker survives into the prompt as literal text
    rather than being replaced with image tokens -- while the Qwen adapter
    refuses it loudly. Neither is what should happen; drop any frame-marker
    line beyond the first instead. The dropped frame is not lost: the
    streaming loop presents it normally at its own step. Driver-level data
    normalisation, not a backend quirk -- applied identically regardless of
    --backend.

    This changes what the model sees on that one video, so a committed
    200-video aggregate that includes it needs re-running to match.
    """
    lines = question.split("\n")
    kept, dropped, seen_marker = [], [], False
    for line in lines:
        if _FRAME_MARKER_LINE.match(line):
            if seen_marker:
                dropped.append(line)
                continue
            seen_marker = True
        kept.append(line)
    if not dropped:
        return question
    print("[birth-question-normalize] %s: dropped trailing frame marker "
          "line(s) beyond the first: %s"
          % (video_id, ", ".join(dropped)), flush=True)
    return "\n".join(kept)


def online_inference_evaluate(backend, args):
    model, tokenizer = backend.model, backend.tokenizer
    word_start_ids = backend.word_start_ids
    special_ids = backend.special_ids
    theta = args.gate_theta if args.gate_theta is not None else math.log(args.decode_factor)

    out_path = os.path.join(args.out_dir, "online_eval_result.jsonl")
    seen = done_video_ids(out_path) if args.resume else set()
    if args.resume and args.dump_rise:
        _prune_dump_to_seen(args.dump_rise, seen)
    samples = read_samples(args.eval_file, args.limit, read_video_ids(args.video_ids))
    timer = FrameTimer(args.timing)
    speed = SpeedMeter(args.out_dir, args.timing)
    # Written on the first video this run actually processes, not the first
    # one enumerated: under --resume, sample 0 is typically already `seen`
    # and `continue`s before a frame is ever loaded, so gating on vi == 0
    # would skip the write on every resumed run -- exactly the runs that
    # produce the 200-video arms this file exists to distinguish on disk.
    wrote_run_config = False

    with torch.no_grad():
        for vi, data in enumerate(tqdm(samples, desc="online")):
            image_path = [resolve_frame_path(p, args.frames_root) for p in data["image"]]
            conversations = data["conversations"]
            video_id = os.path.basename(os.path.dirname(image_path[0]))
            if video_id in seen:
                continue

            _t_load = time.perf_counter()
            pixel_values, num_patches_list = backend.load_frames_concat(
                image_path, args.frames_root, max_num=1)
            pixel_values = pixel_values.to(torch.bfloat16).to(model.device)
            # LiveStar's pixel_values is tile-granular (1 row/frame, given the
            # driver's fixed max_num=1), so "row index == frame count" and the
            # slices below need no conversion -- pixel_rows_per_frame is 1.
            # Qwen3-VL's is patch-granular (grid_h*grid_w rows/frame); every
            # frame-count slice below is scaled by this so it still lands on
            # whole-frame boundaries.
            rows_per_frame = backend.pixel_rows_per_frame
            speed.start_video(time.perf_counter() - _t_load)
            if not wrote_run_config:
                write_run_config(args.out_dir, backend)
                wrote_run_config = True

            batch_frame = 1
            result = []
            output_last, chat_history, decode_threshold = None, None, None
            base_nll, base_ids, t0 = None, None, 0
            # KV for the GATE lineage only. Consecutive gate prompts share 71-75%
            # of their tokens (the system message, the instruction and every frame
            # marker up to the previous frame); they diverge where the new frame's
            # marker lands. chat() finds that split itself by matching
            # past_input_ids against the current input_ids, so all this has to do
            # is carry the previous gate's KV forward and not mix it with the gen
            # or self-check calls, whose prompts are a different shape.
            gate_kv, gate_ids = None, None
            # Per-frame visual features, encoded once on arrival at batch=1 and
            # fixed thereafter -- the same shape inference/streaming_infer.py
            # uses. Batch size 1 is not an accident: a frame embedding must not
            # depend on which other frames happen to be in the call, or it is not
            # cacheable and it leaks future frames into past ones.
            vis = None
            probe_this_video = args.noise_probe > 0 and vi < args.noise_probe

            for i in range(0, len(num_patches_list), batch_frame):
                video_frame = "".join([f"Frame-{i+j+1}: <image>\n" for j in range(batch_frame)])
                timer.start()
                speed.frame_start()
                vf = None
                if args.vit_cache:
                    # Row-sliced by rows_per_frame like every other pixel_values
                    # slice in this loop (see the comment above rows_per_frame's
                    # assignment): on livestar that is 1 row/frame so this was
                    # equivalent to [i:i+batch_frame] before, but on qwen3vl a
                    # frame is grid_h*grid_w rows and the unscaled slice would
                    # have handed extract_feature a fragment of one frame's
                    # patches instead of a whole frame.
                    new_vis = model.extract_feature(
                        pixel_values[i * rows_per_frame:(i + batch_frame) * rows_per_frame, ...])
                    vis = new_vis if vis is None else torch.cat([vis, new_vis], dim=0)
                    vf = vis[:i + batch_frame]
                # Initialised per frame rather than left to the branches: the
                # timing record reads all three, and on frame 0 (and on silent
                # frames) two of them are never assigned. Relying on `and`
                # short-circuiting to avoid a NameError is not a guarantee worth
                # depending on.
                fired = True          # frame 0 always decodes
                hit = None
                if i == 0:
                    question = normalize_birth_question(
                        conversations[0]["value"], video_id)
                    with timer.phase("gen"):
                     output_last, chat_history, _ = model.chat(
                        tokenizer, pixel_values[:(i + batch_frame) * rows_per_frame, ...], question, generation_config,
                        num_patches_list=num_patches_list[:i + batch_frame], history=None, return_history=True,
                        visual_features=vf,
                    )
                    output_perplexity, base_ids, base_nll, _ = model.chat(
                        tokenizer, pixel_values[:(i + batch_frame) * rows_per_frame, ...], video_frame, generation_config,
                        num_patches_list=num_patches_list[:i + batch_frame], history=chat_history,
                        return_history=False, check_answer=output_last, self_check=True,
                        return_token_nll=True, visual_features=vf,
                    )
                    decode_threshold = output_perplexity
                    t0 = i
                    _dump(args, video_id, i, t0, False, "birth", output_perplexity,
                          decode_threshold, base_ids, base_nll, base_nll)
                    result.append((frame_to_timestamp(i), output_last))
                else:
                    filtered_pixel_values = pixel_values[:(i + batch_frame) * rows_per_frame, ...]
                    filtered_num_patches_list = num_patches_list[:i + batch_frame]
                    question = video_frame
                    with timer.phase("gate"):
                     output_perplexity, cur_ids, cur_nll, kv_out = model.chat(
                        tokenizer, filtered_pixel_values, question, generation_config,
                        num_patches_list=filtered_num_patches_list, history=chat_history,
                        return_history=False, check_answer=output_last, return_token_nll=True,
                        use_kvcache=args.kv_cache, past_key_values=gate_kv,
                        past_input_ids=gate_ids, visual_features=vf,
                     )
                    if args.kv_cache and kv_out is not None:
                        gate_kv, gate_ids = kv_out
                    if args.gate_k == 0:
                        # Verbatim, not rewritten into log space: exp(x) > exp(y)*a and
                        # exp(x-y) > a can differ in the last bits, and the SVeD loop
                        # amplifies one flipped comparison into a different trajectory.
                        fired = output_perplexity > decode_threshold * args.decode_factor
                        hit = None
                    else:
                        if len(cur_nll) != len(base_nll):
                            raise RuntimeError(
                                "token identity broken at %s t=%d: %d vs %d tokens"
                                % (video_id, i, len(cur_nll), len(base_nll)))
                        rise = np.array(cur_nll) - np.array(base_nll)
                        mask = None
                        if args.gate_exclude_special:
                            # The scored span is the caption plus its terminating
                            # <|im_end|>. Hide the special tokens from the gate
                            # without removing them from cur_ids, so j still
                            # indexes the full caption.
                            mask = [t not in special_ids for t in cur_ids]
                        hit = gate_and_locate(rise, cur_ids, args.gate_k, theta,
                                              word_start_ids, treat_unknown_as_start=special_ids,
                                              score_mask=mask)
                        fired = hit is not None
                    _dump(args, video_id, i, t0, fired, "score", output_perplexity,
                          decode_threshold, cur_ids, cur_nll, base_nll,
                          j=(hit[1] if hit else None))
                    if probe_this_video:
                        p2, ids2, nll2, _ = model.chat(
                            tokenizer, filtered_pixel_values, question, generation_config,
                            num_patches_list=filtered_num_patches_list, history=chat_history,
                            return_history=False, check_answer=output_last, return_token_nll=True,
                        )
                        assert len(filtered_num_patches_list) == i + batch_frame, (
                            "score/probe share num_patches_list; self_check=True on either "
                            "call mutates it in place and would desync the probe pair"
                        )
                        _dump(args, video_id, i, t0, fired, "probe", p2,
                              decode_threshold, ids2, nll2, base_nll)
                    if fired:
                        with timer.phase("gen"):
                         output_last, chat_history, _ = model.chat(
                            tokenizer, filtered_pixel_values, question, generation_config,
                            num_patches_list=filtered_num_patches_list, history=chat_history,
                            return_history=True, visual_features=vf,
                         )
                        with timer.phase("selfcheck"):
                         decode_threshold, base_ids, base_nll, _ = model.chat(
                            tokenizer, filtered_pixel_values, question, generation_config,
                            num_patches_list=filtered_num_patches_list, history=chat_history,
                            return_history=False, check_answer=output_last, self_check=True,
                            return_token_nll=True, visual_features=vf,
                         )
                        t0 = i
                        _dump(args, video_id, i, t0, True, "birth", decode_threshold,
                              decode_threshold, base_ids, base_nll, base_nll)
                        result.append((frame_to_timestamp(i), output_last))
                    else:
                        chat_history[-1] = (chat_history[-1][0] + video_frame, chat_history[-1][1])
                speed.frame_stop()
                timer.stop()
                if timer.enabled:
                    timer.note(video_id=video_id, t=i, n_ctx=i + batch_frame,
                               fired=bool(fired), gate_k=int(args.gate_k),
                               # the caption in force after this frame. On a fired
                               # frame that is what was just decoded; on a silent
                               # frame it is the one still standing, and nothing
                               # was generated -- "gen_tokens" would read as a lie.
                               j=(hit[1] if (i and hit) else None),
                               caption_tokens=len(tokenizer(output_last).input_ids))

            timer.flush()
            append_jsonl(out_path, {"video_id": video_id,
                                    "n_frames": len(image_path),
                                    "result": result})
            speed.end_video(video_id, len(result))

    speed.write_summary(args.out_dir)
    print("result saved to:", out_path)


def offline_inference_evaluate(backend, args):
    model, tokenizer = backend.model, backend.tokenizer
    out_path = os.path.join(args.out_dir, "offline_eval_result.jsonl")
    seen = done_video_ids(out_path) if args.resume else set()
    samples = read_samples(args.eval_file, args.limit, read_video_ids(args.video_ids))
    timer = FrameTimer(args.timing)

    with torch.no_grad():
        for data in tqdm(samples, desc="offline"):
            image_path = [resolve_frame_path(p, args.frames_root) for p in data["image"]]
            conversations = data["conversations"]
            video_id = os.path.basename(os.path.dirname(image_path[0]))
            if video_id in seen:
                continue

            pixel_values, num_patches_list = backend.load_frames_concat(
                image_path, args.frames_root, max_num=1)
            pixel_values = pixel_values.to(torch.bfloat16).to(model.device)

            result = []
            chat_history = None
            count = 0
            for human, gpt in zip(conversations[::2], conversations[1::2]):
                question = human["value"]
                count += question.count("<image>")
                output_last, chat_history, _ = model.chat(
                    tokenizer, pixel_values[:count, ...], question, generation_config,
                    num_patches_list=num_patches_list[:count], history=chat_history, return_history=True,
                )
                result.append((gpt["value"], output_last))

            append_jsonl(out_path, {"video_id": video_id, "gt_result_pair": result})

    print("result saved to:", out_path)


def compute_ppl_and_acc(backend, args):
    model, tokenizer = backend.model, backend.tokenizer
    out_path = os.path.join(args.out_dir, "ppl_and_acc_result.txt")
    per_video_path = os.path.join(args.out_dir, "ppl_and_acc_per_video.jsonl")
    samples = read_samples(args.eval_file, args.limit, read_video_ids(args.video_ids))

    lm_ppl_list, lm_correctness_list = [], []
    with torch.no_grad():
        for data in tqdm(samples, desc="ppl/tokacc"):
            image_path = [resolve_frame_path(p, args.frames_root) for p in data["image"]]
            video_id = os.path.basename(os.path.dirname(image_path[0]))
            pixel_values, num_patches_list = backend.load_frames_concat(
                image_path, args.frames_root, max_num=1)
            pixel_values = pixel_values.to(torch.bfloat16).to(model.device)

            lm_ppl, lm_correctness = model.chat(
                tokenizer, pixel_values, "", generation_config,
                num_patches_list=num_patches_list, history=None, return_history=False,
                eval=True, conversations=data["conversations"],
            )
            lm_ppl_list.append(lm_ppl)
            lm_correctness_list.append(lm_correctness)
            append_jsonl(per_video_path, {"video_id": video_id,
                                          "ppl": float(lm_ppl),
                                          "tok_acc": float(lm_correctness)})

    lm_ppl = torch.stack(lm_ppl_list).mean() if lm_ppl_list else -1
    lm_correctness = torch.stack(lm_correctness_list).mean() if lm_correctness_list else -1
    print("lm_ppl", lm_ppl)
    print("lm_correctness", lm_correctness)
    with open(out_path, "a", encoding="utf-8") as fout:
        fout.write(f"{args.eval_file}\n")
        fout.write(f"lm_ppl: {lm_ppl}\n")
        fout.write(f"lm_correctness: {lm_correctness}\n")
    print("Saved to:", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=os.path.join(REPO_ROOT, "inference"))
    parser.add_argument("--eval-file", default=os.path.join(REPO_ROOT, "OmniStar-RNG", "RNG_task_eval.jsonl"))
    parser.add_argument("--frames-root", default=os.path.join(REPO_ROOT, "OmniStar-RNG"),
                        help="dir that contains video_frames/; the leading 'data/' of each image path is stripped")
    parser.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "eval_result"))
    parser.add_argument("--decode-factor", type=float, default=1.04, help="alpha in the SVeD gate")
    parser.add_argument("--stage", choices=["online", "offline", "ppl", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timing", default=None,
                        help="write one per-frame wall-clock record to this jsonl. Enabling it "
                             "inserts torch.cuda.synchronize() around each model call, which "
                             "serialises the stream -- so a timed run is not throughput-"
                             "comparable with an untimed one, and quality runs leave it off.")
    parser.add_argument("--video-ids", default=None,
                        help="file of video ids, one per line: run exactly these. Fixes the "
                             "subset across arms so a comparison stays paired. Errors if an "
                             "id is absent rather than silently running a smaller set.")
    parser.add_argument("--resume", action="store_true", help="skip video_ids already present in the output file")
    parser.add_argument("--dump-rise", default=None,
                        help="jsonl path; dump per-step (token_ids, nll, base_nll) for offline analysis")
    parser.add_argument("--noise-probe", type=int, default=0,
                        help="for the first N videos, score every step twice on identical input "
                             "and dump both, to measure the per-token NLL noise floor")
    parser.add_argument("--gate-k", type=int, default=0,
                        help="aggregation width of the gate: mean of the k largest per-token "
                             "rises. 0 (default) means the full caption, i.e. LiveStar's own "
                             "sentence-mean SVeD gate, which is taken verbatim.")
    parser.add_argument("--gate-theta", type=float, default=None,
                        help="gate threshold in nats. Default: log(--decode-factor). "
                             "Implementation-level knob; prefer --gate-alpha.")
    parser.add_argument("--gate-alpha", type=float, default=None,
                        help="gate threshold as a sub-perplexity ratio alpha_k: the factor by "
                             "which the perplexity of the k most-surprised tokens must rise. "
                             "Equivalent to --gate-theta log(alpha_k), and at --gate-k 0 it is "
                             "exactly LiveStar's alpha. This is the reported knob (spec 4.0): "
                             "nats do not transfer across models, a perplexity ratio at least "
                             "carries its own units.")
    parser.add_argument("--gate-exclude-special", action="store_true",
                        help="hide special tokens (in practice the caption's trailing "
                             "<|im_end|>) from the top-k gate's statistic and argmax. "
                             "k>0 only: at k=0 the gate reads the model's own perplexity "
                             "over the whole span and never sees a per-token vector.")
    parser.add_argument("--vit-cache", action="store_true",
                        help="encode each frame once on arrival at batch=1 and reuse the "
                             "features, instead of re-encoding frames 0..i on every chat() "
                             "call. Existing infrastructure -- chat() accepts "
                             "visual_features and inference/streaming_infer.py already "
                             "does this -- not a change to the method. Batch size 1 is "
                             "required, not a detail: a frame embedding that depends on "
                             "which other frames share its call is not cacheable.")
    parser.add_argument("--kv-cache", action="store_true",
                        help="carry the gate call's KV across frames. Consecutive gate "
                             "prompts share 71-75%% of their tokens, so the scoring "
                             "forward re-prefills almost all of it every frame. Existing "
                             "infrastructure -- chat() already accepts it and "
                             "inference/streaming_infer.py already passes it -- not a "
                             "change to the method. Attention over cached KV need not be "
                             "bit-identical to recomputing it, so this can move gate "
                             "decisions; see docs.")
    add_backend_arguments(parser)
    args = parser.parse_args()
    resolve_backend_args(parser, args, stage1_base_driver=True)
    resolve_gate_threshold(parser, args)
    if args.gate_exclude_special and args.gate_k == 0:
        # Silently doing nothing here would produce a run directory labelled
        # "special tokens excluded" that is byte-identical to one that did not.
        raise SystemExit("--gate-exclude-special has no effect at --gate-k 0: that gate "
                         "compares the model's own perplexity over the whole scored span "
                         "and never sees per-token NLL. Use k>0, or drop the flag.")

    os.makedirs(args.out_dir, exist_ok=True)

    backend = make_backend(args.backend, args.model_path, device="cuda",
                           max_pixels=args.max_pixels,
                           tokens_per_frame=args.tokens_per_frame,
                           opener=_retry_open)
    if args.timing:
        STAGES.install(backend.model)

    if args.stage in ("online", "all"):
        online_inference_evaluate(backend, args)
    if args.stage in ("offline", "all"):
        offline_inference_evaluate(backend, args)
    if args.stage in ("ppl", "all"):
        compute_ppl_and_acc(backend, args)


if __name__ == "__main__":
    main()
