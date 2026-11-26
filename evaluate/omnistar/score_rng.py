"""Score an online RNG prediction file against the OmniStar-RNG ground truth.

Runs the matcher in `eval_infer_result.py` (whose __main__ ships with placeholder
paths and a missing comma), and additionally recomputes TimDiff the other way,
because two incompatible definitions are in circulation:

  first_match  TimDiff_i = (first response in clip i).t - t_start,i
  cumulative   TimDiff_i = sum over ALL responses in clip i of (t_resp - t_start,i)

With ~2 responses per clip the cumulative value is roughly twice the first_match
one, so a TimDiff quoted without saying which is unreadable. Both are reported.
The JSON keys predate this naming: `TimDiff_released` is first_match and
`TimDiff_paper` is cumulative. They are not renamed because every arm already on
disk carries them.

TimRedun and TimCover are identical under both definitions.

    python -m evaluate.omnistar.score_rng --pred eval_result/<run>/online_eval_result.jsonl
"""

import argparse
import json
import os
import sys

from evaluate.common.eval_infer_result import (  # noqa: E402
    _load_ground_truth_segments,
    match_predictions_to_gt_with_metrics,
    merge_concatenated_gt_and_prediction_texts,
    parse_timestamp_to_seconds,
)

from evaluate import REPO_ROOT as _REPO_PATH
REPO_ROOT = str(_REPO_PATH)


def paper_metrics(pred_path, gt_path, timestamp="start"):
    """TimDiff / TimRedun / TimCover exactly as written in the papers.

    `timestamp` picks which end of a revised utterance is scored: "start" is
    when the line first appeared on screen, "final" is when its last rewrite
    landed. A row with no `utterances` key predates the revise mechanism and
    reads identically under both, so today's numbers do not move.
    """
    if timestamp not in ("start", "final"):
        raise ValueError("timestamp must be 'start' or 'final', got %r" % (timestamp,))
    segments_by_video = _load_ground_truth_segments(gt_path)
    per_video = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("legacy_matcher_compatible") is False:
                raise ValueError("source-seconds arrival records require a separately versioned scorer; legacy integer timestamps are incompatible")
            vid = rec.get("video_id")
            segs = segments_by_video.get(vid)
            if not segs:
                continue
            utterances = rec.get("utterances")
            if timestamp == "final" and utterances:
                preds = sorted(float(u["t_final"]) for u in utterances)
            else:
                preds = sorted(
                    parse_timestamp_to_seconds(t) for t, _ in rec.get("result", [])
                )
            diffs, redun, cover = [], [], []
            for start, end, _cap in segs:
                matched = [p for p in preds if start <= p <= end]
                if matched:
                    diffs.append(sum(p - start for p in matched))
                else:
                    diffs.append(end - start)
                redun.append(abs(len(matched) - 1))
                cover.append(1.0 if matched else 0.0)
            n = len(segs)
            per_video.append({
                "video_id": vid,
                "TimDiff_paper": sum(diffs) / n,
                "TimRedun": sum(redun) / n,
                "TimCover": sum(cover) / n,
                "n_responses": len(preds),
                "n_segments": n,
            })
    if not per_video:
        return {}, []
    k = len(per_video)
    return {
        "n_videos": k,
        "TimDiff_paper": sum(v["TimDiff_paper"] for v in per_video) / k,
        "TimRedun": sum(v["TimRedun"] for v in per_video) / k,
        "TimCover": sum(v["TimCover"] for v in per_video) / k,
        "avg_responses_per_video": sum(v["n_responses"] for v in per_video) / k,
    }, per_video


def released_metrics(matched_path):
    rows = [json.loads(l) for l in open(matched_path, encoding="utf-8") if l.strip()]
    if not rows:
        return {}
    n = len(rows)
    return {
        "TimDiff_released": sum(r["avg_timediff"] for r in rows) / n,
        "TimRedun": sum(r["avg_redundancy"] for r in rows) / n,
        "TimCover": sum(r["avg_coverage"] for r in rows) / n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="online_eval_result.jsonl")
    p.add_argument("--gt", default=os.path.join(REPO_ROOT, "OmniStar-RNG", "RNG_task_eval.txt"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--timestamp", choices=("start", "final"), default="start",
                   help="which end of a revised utterance to score. Default "
                        "start: the line appeared then and was rewritten in "
                        "place. Report both readings, not one.")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.pred))
    os.makedirs(out_dir, exist_ok=True)
    matched = os.path.join(out_dir, "matched_result.jsonl")
    merged = os.path.join(out_dir, "merged_result.jsonl")

    match_predictions_to_gt_with_metrics(args.pred, args.gt, matched)
    merge_concatenated_gt_and_prediction_texts(matched, merged)

    rel = released_metrics(matched)
    pap, per_video = paper_metrics(args.pred, args.gt, args.timestamp)

    summary = {"pred": os.path.abspath(args.pred), "timestamp": args.timestamp,
               **rel,
               "TimDiff_paper": pap.get("TimDiff_paper"),
               "n_videos": pap.get("n_videos"),
               "avg_responses_per_video": pap.get("avg_responses_per_video")}
    with open(os.path.join(out_dir, "timing_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_video": per_video}, f, indent=2)

    print(f"  TimDiff (first_match)                   : {rel.get('TimDiff_released'):.4f}")
    print(f"  TimDiff (cumulative)                    : {pap.get('TimDiff_paper'):.4f}")
    print(f"  TimRedun                                : {rel.get('TimRedun'):.4f}")
    print(f"  TimCover                                : {rel.get('TimCover'):.4f}")
    print(f"  responses / video                       : {pap.get('avg_responses_per_video'):.2f}")


if __name__ == "__main__":
    main()
