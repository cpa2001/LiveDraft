"""Read historical reports without executing campaign publishers or evaluators."""

import argparse
import json
import math
from pathlib import Path

from .recorded import recorded_path


def read_saved(path):
    path = recorded_path(path)
    if path.is_dir():
        path = path / "report.json"
    if path.suffix == ".txt":
        # The old latest_* pointers contain an absolute run directory.
        target = recorded_path(path.read_text().strip())
        if not target.is_absolute():
            target = path.parent / target
        path = target / "report.json" if target.is_dir() else target
    return path, json.loads(path.read_text())


def summarize_saved(path):
    path, report = read_saved(path)
    if not isinstance(report, dict):
        raise ValueError("expected a JSON object")
    result = dict(source=str(path), saved_summary={
        key: value for key, value in report.items()
        if not isinstance(value, (dict, list))})
    for key in ("task_macro", "tier_macro", "cost_totals", "tiers", "subcategories"):
        if key in report:
            result["saved_summary"][key] = report[key]
    rows = report.get("tasks")
    if isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows):
        ids = [r["task_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate task IDs in saved report")
        result["rows"] = len(rows)
        if all("score" in r and "error" in r for r in rows):
            result["score_sum"] = sum(r["score"] for r in rows)
            result["errors"] = sum(bool(r["error"]) for r in rows)
        for field in ("request_seconds", "episode_to_agent_end_seconds"):
            if all(field in r for r in rows):
                values = [float(r[field]) for r in rows]
                if not all(math.isfinite(v) and v >= 0 for v in values):
                    raise ValueError("invalid saved timing: " + field)
                result["mean_" + field] = sum(values) / len(values)
        result["timing_scope"] = "all saved task rows, including failures/errors; request time is client wall time"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--raw", action="store_true", help="Return the original JSON payload")
    parser.add_argument("--out", type=Path, help="Write a new file exclusively; default is stdout")
    args = parser.parse_args()
    result = read_saved(args.path)[1] if args.raw else summarize_saved(args.path)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
