#!/usr/bin/env python3
"""LiveSports-3K-CC report: A / B / fold r metrics and paired comparisons.

Reads a campaign directory written by run_cc_gpu (jobs.json, full1702/<arm>/,
judges/<session>/<arm>/) and writes model-named JSON/CSV results and comparison
tables under --out. Every number comes from the artifacts.

B comparison: the same model's B curve linearly interpolated at the candidate's
caption fires/event or words/event, only inside B's measured range (never
extrapolated), plus the paired same-endpoint difference. A fold view keeps every
fire of its parent T run, so its fires/event is T's (the CC counterpart of the
OmniStar parent every-fire reading); its words and win rate are the folded text's.
Intervals: 1000-resample bootstrap over source videos, sampling only; they do not
cover judge or inference reruns.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate.common import plot_data
from evaluate.common.paths import resolve_recorded

SUBSET = "full1702"
FOLD_RATIOS = {"R010": .1, "R020": .2, "R030": .3}
MODEL_NAMES = {"qwen3vl": "Qwen3-VL-8B-Instruct", "internvl3": "InternVL3-9B", "livestar": "LiveStar-8B",
               "qwen35": "Qwen3.5-9B"}


def interp_b(b_points, x):
    """B's y at words x by linear interpolation; None outside B's measured range."""
    (x0, y0), (x1, y1) = sorted(b_points)[0], sorted(b_points)[-1]
    if not x0 <= x <= x1:
        return None
    if x1 == x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def cluster_weights(clusters, n_boot=1000, seed=0):
    """(n_boot, n_events) multiplicities from resampling whole clusters (source videos)."""
    clusters = np.asarray(clusters)
    ids, inverse = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    counts = np.zeros((n_boot, len(ids)))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1)
    return counts[:, inverse]


def _jsonl(path):
    return [json.loads(line) for line in resolve_recorded(path).read_text().splitlines() if line.strip()]


def load_arm(campaign, session, name, keys):
    """Per-event arrays (aligned to ``keys``) for one arm or fold view."""
    campaign = resolve_recorded(campaign)
    run = campaign / SUBSET / name
    preds = {"%s_%s" % (r["video_id"], r["event_id"]): r["pred"] for r in _jsonl(run / "predictions.jsonl")}
    if (run / "fold_stats.jsonl").exists():
        stats = {r["event_key"]: r for r in _jsonl(run / "fold_stats.jsonl")}
        cost_run = resolve_recorded(json.loads((run / "derivation.json").read_text())["source_run"])
        lines = [stats[k]["n_delivered"] for k in keys]
        revised = [stats[k]["n_revisions"] for k in keys]
    else:
        stats = {k: json.loads((run / "events" / k / "stats.json").read_text()) for k in keys}
        cost_run = run
        lines = [stats[k]["n_delivered"] for k in keys]
        revised = [0] * len(keys)
    cost = {k: json.loads((cost_run / "events" / k / "stats.json").read_text()) for k in keys}
    judged = {r["video_event_id"]: r for r in _jsonl(campaign / "judges" / session / name / "judgements.jsonl")}
    if set(judged) != set(keys):
        raise SystemExit("%s judgements cover %d of %d events" % (name, len(set(judged) & set(keys)), len(keys)))
    return dict(
        wins=np.array([(judged[k]["ab_winner"] == name) + (judged[k]["ba_winner"] == name) for k in keys], float),
        ties=np.array([(judged[k]["ab_winner"] == "tie") + (judged[k]["ba_winner"] == "tie") for k in keys], float),
        consistent=np.array([judged[k]["ab_winner"] != "tie" and judged[k]["ab_winner"] == judged[k]["ba_winner"]
                             for k in keys], float),
        words=np.array([len(preds[k].split()) for k in keys], float),
        lines=np.array(lines, float),
        revised=np.array(revised, float),
        frames=np.array([cost[k]["frames"] for k in keys], float),
        seconds=np.array([cost[k]["executor_service_seconds"] for k in keys], float),
        cap_hits=np.array([cost[k].get("caption_cap_hits", 0) for k in keys], float),
        fires=np.array([cost[k].get("n_delivered", 0) for k in keys], float),
    )


def metrics(arm, w=None):
    """Point metrics; ``w`` is a bootstrap multiplicity vector (None = observed)."""
    w = np.ones_like(arm["wins"]) if w is None else w
    n = w.sum()
    return dict(
        win_rate=100.0 * (w @ arm["wins"]) / (2 * n),
        ties=w @ arm["ties"],
        swap_consistent=100.0 * (w @ arm["consistent"]) / n,
        words=(w @ arm["words"]) / n,
        lines=(w @ arm["lines"]) / n,
        single_line_share=100.0 * (w @ (arm["lines"] <= 1)) / n,
        revised_lines=(w @ arm["revised"]) / n,
        fires=(w @ arm["fires"]) / n,
        fps=(w @ arm["frames"]) / (w @ arm["seconds"]),
        cap_hit_rate=100.0 * (w @ arm["cap_hits"]) / max(w @ arm["fires"], 1e-9),
    )


COMPARED = ("win_rate", "words", "lines", "fps")
MATCHED = {"matched_fires": "fires", "matched_words": "words"}


def compare(points, arms, weights):
    """Rows of B | candidate | delta B, matched fires / words and same-endpoint, with CIs."""
    rows = []
    for model in sorted({p["model"] for p in points}):
        own = [p for p in points if p["model"] == model]
        bs = {p["target"]: p for p in own if p["series"] == "B"}
        if not bs:
            continue
        for p in own:
            if p["series"] in ("B",):
                continue
            for basis in ("matched_fires", "matched_words", "same_endpoint"):
                if basis != "same_endpoint" and len(bs) < 2:
                    continue
                if basis == "same_endpoint" and p["target"] not in bs:
                    continue
                obs, boots = _deltas(p, bs, arms, weights, basis)
                for metric in COMPARED:
                    if MATCHED.get(basis) == metric:
                        continue
                    b_val, delta = obs.get(metric, (None, None))
                    ci = None
                    if delta is not None:
                        vals = [d[metric] for d in boots if d.get(metric) is not None]
                        if len(vals) >= 0.9 * len(boots):
                            ci = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
                    rows.append(dict(model=model, arm=p["name"], series=p["series"], target=p["target"],
                                     basis=basis, metric=metric, B=b_val, candidate=p[metric],
                                     delta_B=delta, ci95=ci,
                                     note=None if delta is not None else
                                     "outside B measured %s range" % MATCHED[basis]))
    return rows


def compare_parent(points, arms, weights):
    """Fold view minus its own T run (same trajectory, same endpoint), paired by event."""
    rows = []
    parents = {(p["model"], p["target"]): p for p in points if p["series"] == "T"}
    for p in points:
        parent = parents.get((p["model"], p["target"])) if p["series"] in FOLD_RATIOS else None
        if parent is None:
            continue
        for metric in ("win_rate", "words", "lines"):
            boots = [metrics(arms[p["name"]], w)[metric] - metrics(arms[parent["name"]], w)[metric]
                     for w in weights]
            rows.append(dict(model=p["model"], arm=p["name"], parent=parent["name"], metric=metric,
                             T=parent[metric], candidate=p[metric], delta_T=p[metric] - parent[metric],
                             ci95=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))))
    return rows


def _deltas(p, bs, arms, weights, basis):
    def one(w):
        cand = metrics(arms[p["name"]], w)
        b_pts = {c: metrics(arms[b["name"]], w) for c, b in bs.items()}
        out = {}
        for metric in COMPARED:
            if basis == "same_endpoint":
                b_val = b_pts[p["target"]][metric]
            else:
                x = MATCHED[basis]
                b_val = interp_b([(m[x], m[metric]) for m in b_pts.values()], cand[x])
            out[metric] = (b_val, None if b_val is None else cand[metric] - b_val)
        return out
    obs = one(None)
    boots = [{k: v[1] for k, v in one(w).items()} for w in weights]
    return obs, boots


def _fmt(value, digits=2):
    return "–" if value is None else ("%.*f" % (digits, value))


TOP_ROWS = (("B", "B: top-1 gate"), ("A", "A: mean-ppl / original prompt"),
            ("AX", "A at the c0.90 B/T fire rate"), ("T", "T: B + temporal spec. (r=0)"),
            ("R010", "fold r=0.10"), ("R020", "fold r=0.20"), ("R030", "fold r=0.30"))


def top_endpoint_table(points, rows):
    """Win rate at the highest calibrated endpoint only: B, then each arm with its paired same-endpoint delta B."""
    top = max(p["target"] for p in points)
    models = [m for m in MODEL_NAMES if any(p["model"] == m for p in points)]
    at = {(p["model"], p["series"]): p for p in points if p["target"] == top}
    delta = {(r["model"], r["arm"]): r for r in rows
             if r["basis"] == "same_endpoint" and r["metric"] == "win_rate"}
    lines = ["**Win rate vs GPT-4o (%%) at c%.2f; candidate (Δ B [95%% CI], same endpoint, paired by event)**" % top,
             "", "| arm | " + " | ".join(MODEL_NAMES[m] for m in models) + " |", "|---|" + "---|" * len(models)]
    for series, label in TOP_ROWS:
        cells = []
        for m in models:
            p = at.get((m, series))
            r = p and delta.get((m, p["name"]))
            if p is None:
                cells.append("–")
            elif r is None:
                cells.append("%.2f" % p["win_rate"])
            else:
                cells.append("%.2f (%+.2f [%+.2f, %+.2f])" % (p["win_rate"], r["delta_B"], *r["ci95"]))
        lines.append("| %s | %s |" % (label, " | ".join(cells)))
    return lines + [""]


def tables(points, rows, anchor, buckets, parent_rows=()):
    lines = ["# LiveSports-3K-CC curves (generated; do not edit)", ""]
    if anchor:
        lines += ["LiveCC-7B-Instruct anchor (same session): win rate %.2f, %.1f words/event." % (
            anchor["win_rate"], anchor["words"]), ""]
    lines += top_endpoint_table(points, rows)
    head = "| arm | θ / α | win rate | ties | swap-consistent % | words/evt | lines/evt | single-line % | FPS | cap-hit % |"
    for model in sorted({p["model"] for p in points}):
        lines += ["## " + MODEL_NAMES[model], "", head, "|" + "---|" * 10]
        for p in sorted((p for p in points if p["model"] == model), key=lambda p: (p["series"], p["target"])):
            lines.append("| %s | %s | %.2f | %d | %.1f | %.1f | %.2f | %.1f | %.2f | %.1f |" % (
                p["name"], p["parameter"], p["win_rate"], p["ties"], p["swap_consistent"], p["words"],
                p["lines"], p["single_line_share"], p["fps"], p["cap_hit_rate"]))
        for basis, title in (("matched_fires", "B at the same caption fires/event (interpolated within B's "
                                               "range; fold views at their parent T's fires)"),
                             ("matched_words", "B at the same words/event (interpolated within B's range)"),
                             ("same_endpoint", "B at the same calibrated endpoint (paired by event)")):
            lines += ["", "**B | candidate | Δ B — %s**" % title, "",
                      "| arm | metric | B | candidate | Δ B [95% CI] |", "|---|---|---|---|---|"]
            for r in rows:
                if r["model"] != model or r["basis"] != basis:
                    continue
                ci = "" if not r["ci95"] else " [%+.2f, %+.2f]" % tuple(r["ci95"])
                delta = r["note"] if r["delta_B"] is None else "%+.2f%s" % (r["delta_B"], ci)
                lines.append("| %s | %s | %s | %s | %s |" % (
                    r["arm"], r["metric"], _fmt(r["B"]), _fmt(r["candidate"]), delta))
        own = [r for r in parent_rows if r["model"] == model]
        if own:
            lines += ["", "**Fold view vs its own T run (same endpoint, paired by event; FPS is T's by "
                      "construction)**", "", "| arm | metric | T | fold | Δ T [95% CI] |", "|---|---|---|---|---|"]
            for r in own:
                lines.append("| %s | %s | %s | %s | %+.2f [%+.2f, %+.2f] |" % (
                    r["arm"], r["metric"], _fmt(r["T"]), _fmt(r["candidate"]), r["delta_T"], *r["ci95"]))
        lines += ["", "**Lines / words per event by event length (frames)**", "",
                  "| arm | " + " | ".join(b["label"] for b in buckets[model]["edges"]) + " |",
                  "|---|" + "---|" * len(buckets[model]["edges"])]
        for name, cells in buckets[model]["rows"]:
            lines.append("| %s | %s |" % (name, " | ".join("%.2f / %.0f (n=%d)" % c for c in cells)))
        lines.append("")
    return "\n".join(lines) + "\n"


BUCKETS = ((0, 15, "≤15"), (16, 30, "16–30"), (31, 60, "31–60"), (61, 10 ** 9, ">60"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    campaign = resolve_recorded(args.campaign).resolve()
    events = _jsonl(campaign / "prepared" / "events.jsonl")
    keys = [line.strip() for line in (campaign / "prepared" / "subsets" / (SUBSET + ".txt")).read_text().splitlines()
            if line.strip()]
    video_of = {e["key"]: e["video_id"] for e in events}
    jobs = json.loads((campaign / "jobs.json").read_text())
    specs = []
    for job in jobs:
        if job["series"] in ("A", "AX", "B"):
            specs.append(dict(name=job["name"], model=job["model"], series=job["series"],
                              target=job["target"], parameter=job["parameter"]))
        elif job["series"] == "T":
            specs.append(dict(name=job["name"], model=job["model"], series="T", target=job["target"],
                              parameter=job["parameter"]))
            for series, ratio in FOLD_RATIOS.items():
                specs.append(dict(name=job["name"].replace("_T_", "_%s_" % series), model=job["model"],
                                  series=series, target=job["target"], parameter=job["parameter"], ratio=ratio))
    arms = {s["name"]: load_arm(campaign, args.session, s["name"], keys) for s in specs}
    points = [dict(s, **metrics(arms[s["name"]])) for s in specs]
    anchor = None
    anchor_dir = campaign / "judges" / args.session / "LiveCC-7B-Instruct"
    if (anchor_dir / "summary.json").exists():
        summary = json.loads((anchor_dir / "summary.json").read_text())
        prov = json.loads((anchor_dir / "provenance.json").read_text())
        anchor_words = np.mean([len(r["pred"].split()) for r in _jsonl(prov["prediction_path"])])
        anchor = dict(win_rate=summary["win_rate"], words=float(anchor_words))
    weights = cluster_weights([video_of[k] for k in keys], n_boot=args.n_boot)
    rows = compare(points, arms, weights)
    parent_rows = compare_parent(points, arms, weights)
    frames = arms[specs[0]["name"]]["frames"]
    buckets = {}
    for model in sorted({p["model"] for p in points}):
        rows_b = []
        for s in specs:
            if s["model"] != model or s["series"] not in ("A", "B"):
                continue
            arm = arms[s["name"]]
            cells = []
            for lo, hi, _ in BUCKETS:
                mask = (frames >= lo) & (frames <= hi)
                cells.append((arm["lines"][mask].mean(), arm["words"][mask].mean(), int(mask.sum())))
            rows_b.append((s["name"], cells))
        buckets[model] = dict(edges=[dict(label=b[2]) for b in BUCKETS], rows=rows_b)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_data.write_model_data(dict(
        session=args.session, campaign=str(campaign), anchor=anchor, n_boot=args.n_boot,
        points=points, limitations=[
            "No same-config inference rerun band measured",
            "Prompt is the system's own instruction + CC context, not the CC protocol prompt",
            "theta endpoints come from OmniStar calibration, blind to CC",
            "gpt-5.4-mini judge, one pass; not the paper's gpt-4o judge"]), args.out, "pareto")
    analysis = args.out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    with open(analysis / "baseline_comparisons.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["model"])
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r, ci95=None if r["ci95"] is None else "%.4f;%.4f" % tuple(r["ci95"])))
    with open(analysis / "temporal_comparisons.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(parent_rows[0]) if parent_rows else ["model"])
        writer.writeheader()
        for r in parent_rows:
            writer.writerow(dict(r, ci95="%.4f;%.4f" % tuple(r["ci95"])))
    (analysis / "metrics_and_comparisons.md").write_text(tables([p for p in points if p["series"] != "T"] +
                                               [p for p in points if p["series"] == "T"], rows, anchor, buckets,
                                               parent_rows))
    print(json.dumps(dict(points=len(points), comparisons=len(rows), out=str(args.out))))


if __name__ == "__main__":
    main()
