#!/usr/bin/env python3
"""Build results.json / CSV / Markdown from CC predictions, stats, and judgements."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
import sys

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import atomic_write_json
from evaluate.livesports_cc.judgeutil import aggregate_win_rate
from evaluate.livesports_cc.protocol import event_key, load_prepared_events


def _jsonl(path):
    rows = []
    if not Path(path).is_file():
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _service_per_frame(row):
    service = row.get("executor_service_seconds")
    if service is None:
        service = row.get("seconds")
    if service is None:
        return None
    frames = row.get("n_frames") or row.get("frames") or 1
    return float(service) / max(int(frames), 1)


def _arm_stats(run_dir):
    stats_rows = []
    events_root = Path(run_dir) / "events"
    if events_root.is_dir():
        for child in events_root.iterdir():
            path = child / "stats.json"
            if path.is_file():
                stats_rows.append(json.loads(path.read_text(encoding="utf-8")))
    preds = _jsonl(Path(run_dir) / "predictions.jsonl")
    empty = sum(1 for row in preds if row.get("pred") == "")
    words = [len((row.get("pred") or "").split()) for row in preds]
    return {
        "n_pred": len(preds),
        "empty_pred_rate": (empty / len(preds)) if preds else None,
        "words_per_event": _mean(words),
        "deliveries_per_event": _mean(row.get("n_delivered") for row in stats_rows),
        "caption_cap_hit_rate": _mean(
            row.get("caption_cap_hits") or row.get("answer_hit_cap") for row in stats_rows
        ),
        "gpu_service_per_video_sec": _mean(
            _service_per_frame(row) for row in stats_rows
        ),
        "wm_calls": sum(row.get("wm_calls") or 0 for row in stats_rows),
        "wm_seconds": sum(row.get("wm_seconds") or 0.0 for row in stats_rows),
        "drain_seconds": _mean(row.get("drain_seconds") for row in stats_rows),
        "n_stats": len(stats_rows),
    }


def _paired_bootstrap(rows_a, rows_b, model_a, model_b, video_of, n_boot=1000, seed=42):
    by_video = {}
    keys = set(rows_a) & set(rows_b)
    for key in keys:
        by_video.setdefault(video_of[key], []).append(key)
    videos = sorted(by_video)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sample = [videos[rng.randrange(len(videos))] for _ in videos]
        keys_s = [key for video in sample for key in by_video[video]]
        wa = aggregate_win_rate([rows_a[k] for k in keys_s], model_a)["win_rate"]
        wb = aggregate_win_rate([rows_b[k] for k in keys_s], model_b)["win_rate"]
        if wa is None or wb is None:
            continue
        deltas.append(wb - wa)
    if not deltas:
        return None
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    return {"mean": sum(deltas) / len(deltas), "lo": lo, "hi": hi, "n_boot": len(deltas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    args = parser.parse_args()
    campaign = json.loads(Path(args.campaign).read_text(encoding="utf-8"))
    prepared = load_prepared_events(Path(campaign["run_root"]) / "prepared" / "events.jsonl")
    video_of = {item.key: item.event.video_id for item in prepared}
    subset = campaign["subset"]
    reports_dir = Path(campaign["run_root"]) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    judge_rows = {}
    incomplete = []
    for arm_id, spec in campaign["arms"].items():
        run_dir = Path(campaign["run_root"]) / subset / arm_id
        judge_dir = Path(campaign["out_root"]) / arm_id
        summary_path = judge_dir / "summary.json"
        judgements_path = judge_dir / "judgements.jsonl"
        stats = _arm_stats(run_dir)
        if not summary_path.is_file():
            incomplete.append(arm_id)
            judge = {"win_rate": None, "incomplete": True}
        else:
            judge = json.loads(summary_path.read_text(encoding="utf-8"))
            loaded = {}
            for row in _jsonl(judgements_path):
                loaded[row["video_event_id"]] = row
            judge_rows[arm_id] = loaded
        cfg = {}
        cfg_path = run_dir / "run_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rows.append({
            "arm": arm_id,
            "backbone": cfg.get("backend") or spec.get("backend"),
            "input_prompt_eof": {
                "prompt_version": cfg.get("prompt_version"),
                "eof_policy": (cfg.get("clock_params") or {}).get("eof_policy"),
                "wm_mode": (cfg.get("wm_params") or {}).get("wm_mode"),
            },
            "N": stats["n_pred"] or spec.get("n"),
            "judge_session": campaign["session_id"],
            "judge_model": campaign["judge_model"],
            "win_rate": judge.get("win_rate"),
            "ties": judge.get("ties"),
            "swap_consistent": judge.get("swap_consistent"),
            "empty_pred_rate": stats["empty_pred_rate"],
            "words_per_event": stats["words_per_event"],
            "deliveries_per_event": stats["deliveries_per_event"],
            "caption_cap_hit_rate": stats["caption_cap_hit_rate"],
            "gpu_service_per_video_sec": stats["gpu_service_per_video_sec"],
            "wm_calls": stats["wm_calls"],
            "wm_seconds": stats["wm_seconds"],
            "drain_seconds": stats["drain_seconds"],
            "incomplete": arm_id in incomplete,
        })

    deltas = {}
    pairs = (
        ("livestar_base", "livestar_pro", "pro_minus_base"),
        ("qwen_off", "qwen_wm_probe", "qwen_wm_minus_off"),
        ("internvl3_off", "internvl3_wm_probe", "internvl3_wm_minus_off"),
    )
    for left, right, name in pairs:
        if left in judge_rows and right in judge_rows:
            deltas[name] = _paired_bootstrap(
                judge_rows[left], judge_rows[right], left, right, video_of
            )
            if judge_rows[left] and judge_rows[right]:
                wa = aggregate_win_rate(list(judge_rows[left].values()), left)["win_rate"]
                wb = aggregate_win_rate(list(judge_rows[right].values()), right)["win_rate"]
                deltas[name] = dict(deltas[name] or {}, point=wb - wa)

    payload = {
        "campaign": {
            "session_id": campaign["session_id"],
            "judge_model": campaign["judge_model"],
            "subset": subset,
            "cc_json_sha256": campaign["cc_json_sha256"],
            "baseline_sha256": campaign["baseline_sha256"],
        },
        "arms": rows,
        "deltas": deltas,
        "incomplete_arms": incomplete,
        "note": (
            "numbers are generated from artifacts. Incomplete judge sessions "
            "are marked and are not full scores. Intervals are paired video "
            "bootstrap, not judge-session or rerun stability."
        ),
    }
    if incomplete:
        payload["status"] = "incomplete"
    else:
        payload["status"] = "complete"

    atomic_write_json(reports_dir / "results.json", payload)
    with (reports_dir / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["arm"])
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat["input_prompt_eof"] = json.dumps(row["input_prompt_eof"], sort_keys=True)
            writer.writerow(flat)
    lines = [
        "# LiveSports-3K-CC results",
        "",
        "- session: `%s`" % campaign["session_id"],
        "- judge: `%s`" % campaign["judge_model"],
        "- subset: `%s`" % subset,
        "- status: **%s**" % payload["status"],
        "",
        "| arm | N | win_rate | ties | empty | words/evt | deliveries/evt |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        wr = "—" if row["win_rate"] is None else "%.2f" % row["win_rate"]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s |" % (
                row["arm"], row["N"], wr, row.get("ties"),
                row.get("empty_pred_rate"), row.get("words_per_event"),
                row.get("deliveries_per_event"),
            )
        )
    if incomplete:
        lines.extend(["", "Incomplete arms: %s. Not a full score." % ", ".join(incomplete)])
    (reports_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", reports_dir / "results.json")
    if incomplete:
        print("INCOMPLETE", incomplete)


if __name__ == "__main__":
    main()
