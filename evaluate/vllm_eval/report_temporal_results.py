"""Audit and export a registered temporal revision campaign, without inference.

Registration JSON contains entries with model, series, parameter, run and
cost_run paths. Judge sessions are supplied explicitly. Curves show measured
points, not a fitted or selected frontier. Final availability is the main
timestamp reading; birth-of-line timestamps are a retrospective supplement.
The parent reading keeps the folded text but times every raw fire of the parent
run, revised lines included; it is labelled separately and never replaces final.
All three readings feed the exported JSON/CSV; B is the table baseline.
Render the saved points with evaluate.omnistar.plot_rng_results --only main
--data-dir <out-dir>. That renderer selects the parent reading and uses the raw
temporal run (T, r=0) as the folds' visual reference.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from evaluate.common.eval_infer_result import _load_ground_truth_segments
from evaluate.common.pareto_common import interp_at
from evaluate.common import plot_data
from evaluate.common.paths import resolve_recorded
from evaluate.omnistar.score_allresp_session import arm_identity
from evaluate.vllm_eval.derive_revise import derive_rows
from evaluate.vllm_eval.score_revise import score_records


DIMS = {
    "Semantic Accuracy": "content_dims",
    "Information Completeness": "content_dims",
    "Language Fluency": "form_dims",
    "Writing Conciseness": "form_dims",
    "Semantic Consistency": "form_dims",
}
METHODS = ("A", "B", "T", "R010", "R020", "R030")
FOLD_RATIOS = {"R010": .1, "R020": .2, "R030": .3}
READINGS = {
    "final": "final text availability",
    "start": "line birth (retrospective)",
    "parent": "fold text, parent every-fire timing",
}


def read(path):
    return json.loads(resolve_recorded(path).read_text())


def rows(path):
    return [json.loads(line) for line in resolve_recorded(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(resolve_recorded(path).read_bytes()).hexdigest()


def fold_matches(parent_rows, derivation, records):
    """Recompute the fold; compare as stored JSON (derived results hold tuples)."""
    derived = derive_rows(parent_rows, derivation["ratio"], derivation["timestamp"])
    return json.loads(json.dumps(derived)) == records


def load_point(entry, judges, ids, segments, timestamp):
    if entry["series"] not in METHODS:
        raise ValueError("unknown registered method")
    run, cost = resolve_recorded(entry["run"]), resolve_recorded(entry["cost_run"])
    source = run / "online_eval_result.jsonl"
    records = rows(source)
    if [r["video_id"] for r in records] != ids:
        raise ValueError("incomplete or reordered result: " + str(run))
    config = read(cost / "run_config.json")
    if config["selected_videos"] != ids:
        raise ValueError("cost scope differs: " + str(cost))
    expected_temporal = entry["series"] not in ("A", "B")
    if (config["args"]["backend"] != entry["model"]
            or (config["args"]["vllm_spec_decode"] == "temporal") != expected_temporal
            or config["streaming"]["gate"]["k"] != (0 if entry["series"] == "A" else 1)):
        raise ValueError("registered model/method differs from actual run")
    knob = "alpha" if entry["series"] == "A" else "theta"
    if entry["parameter"] != config["streaming"]["gate"][knob]:
        raise ValueError("registered threshold differs from actual run")
    if (run != cost) != (entry["series"] in FOLD_RATIOS):
        raise ValueError("fold curves require a derived view; A/B/T require original outputs")
    if run != cost:
        derivation = read(run / "derivation.json")
        if derivation["ratio"] != FOLD_RATIOS[entry["series"]]:
            raise ValueError("registered r differs from actual fold")
        parent = cost / "online_eval_result.jsonl"
        if derivation["source_sha256"] != sha(parent):
            raise ValueError("fold parent changed")
        if not fold_matches(rows(parent), derivation, records):
            raise ValueError("fold or target token evidence differs")
    judge, session = judges[arm_identity(run)]
    if session["source_sha256"][arm_identity(run)] != sha(source):
        raise ValueError("judged text changed: " + str(run))
    quality = {r["video_id"]: r for r in judge["per_video"]}
    costs = {r["video_id"]: r for r in rows(cost / "video_summary.jsonl")}
    if set(quality) != set(ids) or set(costs) != set(ids):
        raise ValueError("quality/cost video set differs")
    if timestamp == "parent":
        # Revised lines still count as fires: time the unfolded cost run, keep the folded text.
        timed = rows(cost / "online_eval_result.jsonl")
        if [r["video_id"] for r in timed] != ids:
            raise ValueError("incomplete or reordered parent: " + str(cost))
        temporal = score_records(timed, segments, "final")
    else:
        temporal = score_records(records, segments, timestamp)
    per_video = []
    for record, tim in zip(records, temporal["per_video"]):
        vid = record["video_id"]
        q, c = quality[vid], costs[vid]
        texts = [text for _, text in record.get("result", record["source_result"]) if text.strip()]
        values = {dim: float(q[kind][dim]) for dim, kind in DIMS.items()}
        values.update({k: tim[k] for k in ("TimDiff_released", "TimDiff_paper", "TimRedun", "TimCover")})
        values.update(deliveries=len(texts), words=sum(len(t.split()) for t in texts),
                      raw_fires=c["fires"], frames=c["frames"],
                      executor_seconds=c["executor_service_seconds"],
                      engine_seconds=sum(v["seconds"] for v in c["engine_calls_by_kind"].values()),
                      caption_seconds=c["engine_calls_by_kind"]["answer"]["seconds"],
                      prompt_tokens=c["prompt_tokens"], generated_tokens=c["generated_tokens"],
                      caption_cap_hits=c["caption_cap_hits"])
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError("nonfinite metric: " + vid)
        per_video.append(dict(video_id=vid, **values))
    means = {k: sum(r[k] for r in per_video) / len(ids) for k in per_video[0] if k != "video_id"}
    means["processing_fps"] = means["frames"] / means["executor_seconds"]
    return dict(entry, timestamp=timestamp, means=means, per_video=per_video,
                source_sha256=sha(source), cost_sha256=sha(cost / "video_summary.jsonl"),
                manifest_sha256=config["manifest_hash"], judge_tag=session["tag"])


def comparisons(points):
    """Candidate minus B at the candidate's measured TimCover; no extrapolation."""
    import numpy as np

    base = sorted((p for p in points if p["series"] == "B"), key=lambda p: p["means"]["TimCover"])
    xs = np.array([p["means"]["TimCover"] for p in base])
    if len(xs) < 2 or len(set(xs)) != len(xs):
        raise ValueError("ambiguous duplicate B coverage: explicit aggregation required")
    out = []
    for point in points:
        if point["series"] == "B":
            continue
        for metric, value in point["means"].items():
            ys = np.array([p["means"][metric] for p in base])
            reference = interp_at(xs, ys, point["means"]["TimCover"])
            out.append(dict(model=point["model"], series=point["series"],
                parameter=point["parameter"], run=point["run"], timestamp=point["timestamp"],
                TimCover=point["means"]["TimCover"], metric=metric, B=reference,
                candidate=value, delta_B=None if reference is None else value-reference,
                basis="same-TimCover linear interpolation",
                unavailable_reason="outside measured B domain" if reference is None else ""))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--judge", type=Path, action="append", required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--gt", type=Path, default=Path("OmniStar-RNG/RNG_task_eval.txt"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-cover", action="append", default=[], metavar="MODEL=TIMCOVER",
                        help="save the renderer's upper TimCover limit for MODEL; retain all data")
    args = parser.parse_args()
    max_cover = {k: float(v) for k, v in (item.split("=", 1) for item in args.max_cover)}
    entries, ids = read(args.registration), args.ids.read_text().split()
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("this report requires unique full200 IDs")
    judges = {}
    for root in args.judge:
        session = read(root / "judge_session.json")
        if (session["schema"] != "whole_video_allresp_content_form_v1" or session["model"] != "gpt-5.4-mini"
                or session["passes"] != 1 or session["gt_sha256"] != sha(args.gt)):
            raise ValueError("incompatible judge protocol")
        for arm in session["arms"]:
            if arm in judges:
                raise ValueError("ambiguous duplicate judged arm")
            judged = read(root / arm / ("content_form_" + session["tag"] + ".json"))
            if judged["summary"]["n_failed_calls"]:
                raise ValueError("failed judge calls")
            judges[arm] = judged, session
    segments = _load_ground_truth_segments(str(args.gt))
    all_points, deltas = [], []
    args.out_dir.mkdir(parents=True, exist_ok=False)
    for model in sorted({e["model"] for e in entries}):
        selected = [e for e in entries if e["model"] == model]
        for series in METHODS:
            parameters = [e["parameter"] for e in selected if e["series"] == series]
            if len(parameters) != 6 or len(set(parameters)) != 6:
                raise ValueError("each registered method needs six distinct thresholds")
        for timestamp in READINGS:
            points = [load_point(e, judges, ids, segments, timestamp) for e in selected]
            if len({p["manifest_sha256"] for p in points}) != 1:
                raise ValueError("manifest mismatch")
            all_points.extend(points)
            deltas.extend(comparisons(points))
    models = [m for m in ("qwen3vl", "internvl3", "livestar_vllm", "qwen35")
              if any(p["model"] == m for p in all_points)]
    analysis = args.out_dir / "analysis" / "_".join(plot_data.MODEL_STEMS.get(m, m) for m in models)
    analysis.mkdir(parents=True, exist_ok=True)
    with (analysis / "baseline_comparisons.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(deltas[0]))
        writer.writeheader()
        writer.writerows(deltas)
    plot_data.write_model_data(dict(
        points=all_points, registration_sha256=sha(args.registration), report_source_sha256=sha(__file__),
        max_plotted_cover=max_cover,
        judge_protocol="gpt-5.4-mini / Content-Form / one pass / exact prompt reuse",
        limitations=["No same-config inference rerun band measured for this campaign",
                     "Curves connect measured points, not proof of Pareto dominance",
                     "Fold cost is inherited from its complete raw temporal run",
                     "Start reading assigns final text to line birth; not final-text realtime availability",
                     "Parent reading credits revised lines' fire times although their text is not judged",
                     "A versus B changes both prompt and gate"]), args.out_dir, "main")


if __name__ == "__main__":
    main()
