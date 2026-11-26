"""Source-time revision metrics, preserving fractional start/final timestamps."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate.common.eval_infer_result import _load_ground_truth_segments
from evaluate.vllm_eval.wm_sweep import _cursor_metrics


def score_records(records, segments, timestamp="start"):
    if timestamp not in ("start", "final"):
        raise ValueError("timestamp must be start or final")
    if not records or len({r["video_id"] for r in records}) != len(records):
        raise ValueError("records must have nonempty unique video IDs")
    per_video = []
    for record in records:
        vid = record["video_id"]
        if vid not in segments or not segments[vid]:
            raise ValueError("missing GT for " + vid)
        if record["schema"] == "livedraft_revise_v1":
            key = "t_start" if timestamp == "start" else "t_final"
            times = sorted(float(u[key]) for u in record["utterances"] if u["text"].strip())
        elif record["schema"] == "source_seconds_emissions_v1":
            times = sorted(float(f["source_seconds"]) for f in record["fires"] if f["caption"].strip())
        else:
            raise ValueError("unsupported source-time schema")
        per_video.append(dict(video_id=vid, **_cursor_metrics(segments[vid], times)))
    keys = ("TimDiff_released", "TimDiff_paper", "TimRedun", "TimCover", "n_responses")
    summary = {k: sum(r[k] for r in per_video) / len(per_video) for k in keys}
    summary["n_videos"] = len(per_video)
    return dict(schema="livedraft_source_tim_v1", timestamp=timestamp,
                matcher="ordered_segment_cursor", summary=summary, per_video=per_video)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=Path("OmniStar-RNG/RNG_task_eval.txt"))
    args = parser.parse_args()
    src = args.run / "online_eval_result.jsonl"
    records = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    segments = _load_ground_truth_segments(str(args.gt))
    for timestamp in ("start", "final"):
        out = score_records(records, segments, timestamp)
        out.update(gt=str(args.gt.resolve()), gt_sha256=hashlib.sha256(args.gt.read_bytes()).hexdigest(),
                   source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        path = args.run / ("tim_" + timestamp + ".json")
        with path.open("x") as stream:
            json.dump(out, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps(out["summary"]))


if __name__ == "__main__":
    main()
