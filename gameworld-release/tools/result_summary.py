"""Aggregate saved per-task records with explicit paired population checks."""

import math
from collections.abc import Iterable, Mapping
from typing import Any


def index_rows(rows: Iterable[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """Indexes completed outcomes; infrastructure errors remain excluded."""
    indexed = {}
    for row in rows:
        key = (row["game"], row["task"], row["seed"])
        if key in indexed:
            raise ValueError(f"Duplicate game/task/seed: {key}")
        indexed[key] = row
    return indexed


def aggregate(rows: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    """Counts failures and divides observed frames by total task time."""
    indexed = index_rows(rows)
    accepted = [
        row
        for row in indexed.values()
        if row["summary"].get("status", "completed") == "completed"
    ]
    if not accepted:
        raise ValueError("No completed tasks")
    elapsed = 0.0
    progress = 0.0
    frames = 0
    successes = 0
    for row in accepted:
        summary = row["summary"]
        seconds = float(summary["elapsed_seconds"])
        value = float(summary["progress"])
        count = row["processed_frames"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid duration")
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid progress")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Invalid frame count")
        elapsed += seconds
        progress += value
        frames += count
        successes += bool(summary["success"])
    if elapsed <= 0:
        raise ValueError("Total elapsed time must be positive")
    return {
        "n": len(accepted),
        "successes": successes,
        "pg": progress / len(accepted),
        "fps": frames / elapsed,
        "avg_time": elapsed / len(accepted),
    }


def paired_summary(
    methods: Mapping[str, list[dict[str, Any]]],
    *,
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Requires identical completed populations and reports common successes."""
    if expected is not None:
        if set(expected) != set(methods):
            raise ValueError("Expected identities must cover every method")
        for name, rows in methods.items():
            identity = expected[name]
            if not {"model_id", "theta"} <= set(identity):
                raise ValueError("Expected identity requires model_id and theta")
            for row in rows:
                if any(row.get(key) != value for key, value in identity.items()):
                    raise ValueError(f"Model/threshold identity differs: {name}")
    indexed = {name: index_rows(rows) for name, rows in methods.items()}
    if not indexed:
        raise ValueError("At least one method is required")
    populations = [set(rows) for rows in indexed.values()]
    if any(keys != populations[0] for keys in populations[1:]):
        raise ValueError("Method populations differ")
    for rows in indexed.values():
        if any(
            row["summary"].get("status", "completed") != "completed"
            for row in rows.values()
        ):
            raise ValueError(
                "Paired population contains unfinished/error tasks"
            )
    common = [
        key
        for key in populations[0]
        if all(rows[key]["summary"]["success"] for rows in indexed.values())
    ]
    result = {}
    for name, rows in indexed.items():
        result[name] = aggregate(rows.values())
        result[name]["common_success_n"] = len(common)
        if common:
            result[name]["common_success_avg_time"] = sum(
                rows[key]["summary"]["elapsed_seconds"] for key in common
            ) / len(common)
    return result
