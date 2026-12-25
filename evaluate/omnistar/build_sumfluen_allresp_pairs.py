"""Build SumFluen pairs from every delivered response.

matched_result.jsonl keeps only the first prediction inside each ground-truth
segment. This writes the same file shape with one pair per video:

    [all GT captions in order, ALL delivered captions in time order]

so `score_semcor_sumfluen.py --only sumfluen` judges the full stream.

    python -m evaluate.omnistar.build_sumfluen_allresp_pairs --pred eval_result/<arm>/online_eval_result.jsonl
    -> eval_result/<arm>/sumfluen_allresp_pairs.jsonl
"""
import argparse
import json
import os
import sys

from evaluate import REPO_ROOT as _REPO_PATH
REPO = str(_REPO_PATH)
from evaluate.common.eval_infer_result import _load_ground_truth_segments, parse_timestamp_to_seconds  # noqa: E402

DEFAULT_GT = os.path.join(REPO, "OmniStar-RNG", "RNG_task_eval.txt")


def build(pred_path, gt_path, out_path):
    segs = _load_ground_truth_segments(gt_path)
    n = kept = 0
    with open(pred_path, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            vid = rec.get("video_id")
            sg = segs.get(vid)
            if not sg:
                continue
            gt = " ".join(c for _, _, c in sg if c)
            preds = sorted(
                ((parse_timestamp_to_seconds(t), c) for t, c in rec.get("result", [])),
                key=lambda x: x[0],
            )
            pred = " ".join(c for _, c in preds if c)
            dst.write(json.dumps({"video_id": vid, "gt_result_pair": [[gt, pred]]},
                                 ensure_ascii=False) + "\n")
            n += 1
            kept += len(preds)
    print("%s: %d videos, %d responses (%.2f per video) -> %s"
          % (os.path.basename(os.path.dirname(pred_path)), n, kept, kept / n if n else 0, out_path))
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="online_eval_result.jsonl")
    p.add_argument("--gt", default=DEFAULT_GT)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    out = args.out or os.path.join(os.path.dirname(args.pred), "sumfluen_allresp_pairs.jsonl")
    build(args.pred, args.gt, out)


if __name__ == "__main__":
    main()
