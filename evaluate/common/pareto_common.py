"""Shared, report-neutral mechanics for OmniStar Pareto reads.

This module owns only the pieces whose meaning is identical across reports:
run loading, judge-pass averaging, judging-session anchors, rate-sorted curves,
interpolation that refuses extrapolation, and the measured metric bands.  Arm
selection and experiment interpretation deliberately remain in each report.
"""

import json
import os

import numpy as np

from evaluate.common import analyze_pro_reuse as R


from evaluate import REPO_ROOT as _REPO_PATH
REPO = str(_REPO_PATH)

# Several filenames are averaged.  These defaults are the one-session,
# two-pass judging frame used by the original Pro Pareto report.
JUDGE = [
    name.strip()
    for name in (
        os.environ.get("JUDGE_FILE")
        or "semcor_sumfluen_v2.json,semcor_sumfluen_v2b.json"
    ).split(",")
    if name.strip()
]

RATE_BAND = 0.83

# metric -> (band kind, size).  These are measured rerun ranges, not standard
# errors.  Relative bands are converted to an absolute width at the reference
# value by band_for().
NOISE = {
    "TimDiff_released": ("abs", 0.116),
    "TimRedun": ("abs", 0.074),
    "TimCover": ("abs", 0.032),
    "SemCor": ("abs", 0.113),
    "SumFluen": ("abs", 0.36),
    "fps": ("rel", 0.108),
    "gen_per_resp": ("rel", 0.071),
}

# metric key -> (column header, better direction, format)
METRICS = [
    ("TimRedun", "TimRedun", -1, "%.3f"),
    ("TimCover", "TimCover", +1, "%.3f"),
    ("TimDiff_released", "TimDiff", -1, "%.3f"),
    ("SemCor", "SemCor", +1, "%.3f"),
    ("SumFluen", "SumFluen", +1, "%.3f"),
    ("gen_per_resp", "gen s/resp", -1, "%.3f"),
    ("fps", "FPS", +1, "%.3f"),
    ("cap_per_dec", "cap tok/resp", 0, "%.1f"),
]
METRIC_DIRECTION = {key: direction for key, _label, direction, _fmt in METRICS}


def band_for(key, ref):
    """Return one metric's rerun band as an absolute width at ``ref``."""
    kind, size = NOISE[key]
    return size if kind == "abs" else abs(ref) * size


def direction_for(key):
    """Return +1 for higher-better, -1 for lower-better, and 0 for neutral."""
    return METRIC_DIRECTION[key]


def _summary(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)["summary"]


def judge_mean(run_dir, filenames, keys=("SemCor", "SumFluen"), require_all=False):
    """Average the available judge summaries, or return ``None``.

    ``require_all=False`` preserves the legacy Pro loader: a run carrying only
    one requested pass is still loadable and records ``n_judge == 1``.  Reports
    that compare sessions use ``two_pass_judge()``, which requires both passes.
    """
    run_dir = os.fspath(run_dir)
    requested = [os.path.join(run_dir, name) for name in filenames]
    available = [path for path in requested if os.path.exists(path)]
    if require_all and len(available) != len(requested):
        return None
    if not available:
        return None
    summaries = [_summary(path) for path in available]
    out = {key: sum(row[key] for row in summaries) / len(summaries) for key in keys}
    out["n_judge"] = len(summaries)
    return out


def two_pass_judge(run_dir, tag, keys=("SemCor", "SumFluen")):
    """Read and average the A/B passes for one judging-session tag."""
    return judge_mean(
        run_dir,
        (
            "semcor_sumfluen_%s.json" % tag,
            "semcor_sumfluen_%sb.json" % tag,
        ),
        keys=keys,
        require_all=True,
    )


def load_timing_summary(run_dir):
    """Return ``timing_metrics.json``'s summary, or ``None`` if unfinished."""
    path = os.path.join(os.fspath(run_dir), "timing_metrics.json")
    return _summary(path) if os.path.exists(path) else None


def load(run_dir, judge_files=None):
    """Load one completed run into the flat record used by Pareto reports.

    Completion intentionally keeps the established report boundary: a timing
    summary is required, while judge and session-stat files are optional.
    """
    run_dir = os.fspath(run_dir)
    timing = load_timing_summary(run_dir)
    if timing is None:
        return None
    rec = {
        "dir": run_dir,
        "name": os.path.basename(os.path.normpath(run_dir)),
        "rate": timing["avg_responses_per_video"],
        "n_videos": timing["n_videos"],
        "TimRedun": timing["TimRedun"],
        "TimCover": timing["TimCover"],
        "TimDiff_released": timing["TimDiff_released"],
        "TimDiff_paper": timing["TimDiff_paper"],
    }

    judged = judge_mean(run_dir, JUDGE if judge_files is None else judge_files)
    if judged:
        rec.update(judged)

    per = R.read_stats(run_dir)
    if per:
        agg = R.agg(per)
        # Older no-reuse/reference arms did not record caption_tokens.  Count
        # all arms from their result text so both sides retain one definition.
        cap = R.caption_tokens_from_results(
            run_dir, os.path.join(REPO, "inference")
        )
        n_dec = sum(row.get("decode", 0) for row in per.values())
        agg["cap_per_dec"] = (
            sum(cap.values()) / n_dec if cap and n_dec else None
        )
        total_frames = sum(row.get("frames", 0) for row in per.values())
        total_seconds = sum(row.get("seconds", 0) for row in per.values())
        rec.update(
            {
                "fps": total_frames / total_seconds if total_seconds else None,
                "gen_per_resp": agg["gen_per_resp"],
                "wall_per_resp": agg["wall_per_resp"],
                "cap_per_dec": agg["cap_per_dec"],
                "applied": agg["applied_frac"],
                "spared": agg["spared"],
                "decode_share": agg["decode_share"],
            }
        )

    config = os.path.join(run_dir, "run_config.json")
    if os.path.exists(config):
        with open(config, encoding="utf-8") as handle:
            rec["cfg"] = json.load(handle)
    return rec


def anchor_offset(source_rows, target_rows, keys, name_key="name"):
    """Return the shift that maps ``source_rows`` onto ``target_rows``.

    The result is ``(mean_offsets, per_anchor_deltas, n)``.  Each delta is
    ``target - source`` and is therefore the quantity to add to a source-frame
    score.  Report code remains responsible for choosing anchors and describing
    their spread.
    """
    target_by_name = {row[name_key]: row for row in target_rows}
    deltas = {key: [] for key in keys}
    count = 0
    for source in source_rows:
        target = target_by_name.get(source[name_key])
        if target is None:
            continue
        if any(source.get(key) is None or target.get(key) is None for key in keys):
            continue
        count += 1
        for key in keys:
            deltas[key].append(target[key] - source[key])
    if not count:
        raise ValueError("no arm carries both judging frames")
    offsets = {key: sum(values) / len(values) for key, values in deltas.items()}
    return offsets, deltas, count


def judge_anchor_offset(
    run_root,
    anchors,
    source_tag,
    target_tag,
    keys=("SemCor", "SumFluen"),
):
    """Measure a judging-session offset on named run-directory anchors."""
    source_rows = []
    target_rows = []
    for name in anchors:
        run_dir = os.path.join(os.fspath(run_root), name)
        source = two_pass_judge(run_dir, source_tag, keys=keys)
        target = two_pass_judge(run_dir, target_tag, keys=keys)
        if source is not None:
            source_rows.append(dict(source, name=name))
        if target is not None:
            target_rows.append(dict(target, name=name))
    return anchor_offset(source_rows, target_rows, keys)


def sort_by_rate(rows):
    """Return a new list ordered by realised response rate."""
    return sorted(rows, key=lambda row: row["rate"])


def curve(rows, key):
    """Return a rate-sorted ``(x, y)`` curve with missing metric values dropped."""
    points = [(row["rate"], row[key]) for row in rows if row.get(key) is not None]
    points.sort()
    return np.array([point[0] for point in points]), np.array(
        [point[1] for point in points]
    )


def interp_at(xs, ys, x):
    """Linearly interpolate inside the measured rate range; never extrapolate."""
    if len(xs) < 2 or x < xs.min() or x > xs.max():
        return None
    return float(np.interp(x, xs, ys))


def interp_row(rows, x, key):
    """Convenience form of ``curve`` followed by non-extrapolating interpolation."""
    xs, ys = curve(rows, key)
    return interp_at(xs, ys, x)
