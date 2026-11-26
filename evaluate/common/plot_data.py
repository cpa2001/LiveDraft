"""Export model-named benchmark JSON/CSV without plotting dependencies."""

from __future__ import annotations

import csv
import json
import pathlib
from typing import Any

MODEL_STEMS = {"livestar_vllm": "livestar"}


def write_model_data(
    report: dict[str, Any], output: pathlib.Path, figure_kind: str
) -> None:
    """Partition report points by model and preserve full metadata in JSON.

    CSV rows retain scalar point fields and flatten any means dictionary.
    Nested per-video evidence and provenance remain in the JSON export.

    Args:
        report: Report metadata and a points list with a model in every point.
        output: Directory for one JSON and one CSV per model.
        figure_kind: Filename suffix, such as main or the legacy CC pareto.

    """
    output = pathlib.Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for model in sorted({point["model"] for point in report["points"]}):
        points = [
            point for point in report["points"] if point["model"] == model
        ]
        payload = dict(report, points=points)
        stem = f"{MODEL_STEMS.get(model, model)}_{figure_kind}"
        (output / f"{stem}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        rows = []
        for point in points:
            row = {
                key: value
                for key, value in point.items()
                if not isinstance(value, (dict, list))
            }
            row.update(point.get("means", {}))
            rows.append(row)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / f"{stem}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
