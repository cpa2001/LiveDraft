"""Rebuild paper tables and optional OmniStar curves from shipped CSVs/JSONs.

This command reads only the lightweight summary files shipped in
``reproduction/data``. It does not load model weights, contact a judge API,
or require GPU hardware. The optional ``--plot`` SVG export uses matplotlib
and is kept separate so a CPU-only environment can verify all tables.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


DATA = Path(__file__).with_name("data")


def read_rows(name: str) -> list[dict[str, str]]:
    """Read a shipped CSV into dictionaries."""
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fmt(value: str, digits: int = 2) -> str:
    """Format a numeric CSV value for a compact Markdown report."""
    if not value:
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_mean_std(mean: str, std: str, digits: int = 2) -> str:
    """Format a metric value with optional standard deviation."""
    if not mean:
        return "—"
    base = f"{float(mean):.{digits}f}"
    if std:
        return f"{base} ± {float(std):.{digits}f}"
    return base


def table(headers: Iterable[str], rows: Iterable[Iterable[str]]) -> str:
    """Build a GitHub-flavored Markdown table."""
    labels = list(headers)
    body = [
        "| " + " | ".join(labels) + " |",
        "| " + " | ".join("---" for _ in labels) + " |",
    ]
    body.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(body)


def omnistar_report() -> str:
    """Render OmniStar-RNG main results, ablations, and rate-scaling tables."""
    main_rows = read_rows("omnistar_main_table.csv")
    main = table(
        [
            "Model", "System", "FPS", "Lag (s)", "Accuracy",
            "Completeness", "Fluency", "Conciseness", "Consistency",
            "TimRedun",
        ],
        (
            [
                row["model"],
                row["system"],
                fmt(row["fps"]),
                row["lag_seconds"],
                fmt(row["accuracy"]),
                fmt(row["completeness"]),
                fmt(row["fluency"]),
                fmt(row["conciseness"]),
                fmt(row["consistency"]),
                fmt(row["timredun"]),
            ]
            for row in main_rows
        ),
    )

    ablation_rows = read_rows("omnistar_ablation_table.csv")
    ablation = table(
        [
            "Variant", "Lines", "Accuracy", "Completeness",
            "Fluency", "Conciseness", "Consistency",
        ],
        (
            [
                row["variant"],
                fmt(row["lines"], 1),
                fmt(row["accuracy"]),
                fmt(row["completeness"]),
                fmt(row["fluency"]),
                fmt(row["conciseness"]),
                fmt(row["consistency"]),
            ]
            for row in ablation_rows
        ),
    )

    verif_rows = read_rows("omnistar_verification_ablation.csv")
    verif = table(
        ["Statistic", "Accuracy", "Conciseness", "TimRedun"],
        (
            [
                row["statistic"],
                fmt(row["accuracy"]),
                fmt(row["conciseness"]),
                fmt(row["timredun"]),
            ]
            for row in verif_rows
        ),
    )

    rates = read_rows("omnistar_sampling_rate.csv")
    scaling = table(
        [
            "System", "Input FPS", "Lambda", "TimCover", "TimRedun",
            "Processing FPS", "Lag (s)",
        ],
        (
            [
                row["system"],
                row["input_fps"],
                fmt(row["lambda_per_second"]),
                fmt(row["timcover"]),
                fmt(row["timredun"]),
                fmt(row["processing_fps"]),
                fmt(row["lag_seconds"]),
            ]
            for row in rates
        ),
    )
    return "\n\n".join(
        [
            "## OmniStar-RNG (Table 1)",
            main,
            "### LiveStar-8B Ablation (Table 2)",
            ablation,
            "### Sparse Verification Statistics (Table S2)",
            verif,
            "### Sampling-Rate Scaling (Table S3)",
            scaling,
        ]
    )


def livesports_report() -> str:
    """Render LiveSports-3K pairwise win rates, FPS, and word counts."""
    rows = read_rows("livesports_firematched.csv")
    return "## LiveSports-3K (Table 3 & Table S1)\n\n" + table(
        ["Model", "System", "Gamma", "FPS", "Words / event", "Win rate (%)"],
        (
            [
                row["model"],
                row["system"],
                row["gamma"] or "—",
                fmt(row["fps"]),
                fmt(row["words_per_event"], 1),
                fmt(row["win_rate_percent"]),
            ]
            for row in rows
        ),
    )


def applications_report() -> str:
    """Render LivingScreen (Table 4) and GameWorld (Table 5) summaries."""
    rows = read_rows("application_results.csv")
    return "## Interactive Streaming Agents (Tables 4 & 5)\n\n" + table(
        [
            "Benchmark", "Model", "System", "Success (%)", "Progress (%)",
            "FPS", "Inference / task (s)", "Time / task (s)",
        ],
        (
            [
                row["benchmark"],
                row["model"],
                row["system"],
                fmt_mean_std(row["success_percent"], row["success_std"]),
                fmt(row["progress_percent"]),
                fmt(row["fps"]),
                fmt_mean_std(
                    row["inference_per_task_seconds"],
                    row["inference_per_task_std"],
                ),
                fmt_mean_std(
                    row["task_seconds"],
                    row["task_std"],
                    digits=2 if row["task_std"] else 1,
                ),
            ]
            for row in rows
        ),
    )


def write_plot(output: Path) -> str:
    """Write an SVG of OmniStar-RNG speed and quality versus TimCover."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "plot skipped: install matplotlib to create the optional SVG"
    curves = json.loads(
        (DATA / "omnistar_speed_quality.json").read_text(encoding="utf-8")
    )
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.0), sharex="col")
    models = ("LiveStar-8B", "Qwen3-VL-8B", "InternVL3-9B")
    for column, model in enumerate(models):
        for row, metric in enumerate(("speed", "quality")):
            axis = axes[row][column]
            for system, points in curves[model][metric].items():
                values = list(zip(*points))
                axis.plot(values[0], values[1], marker="o", label=system)
            axis.set_title(model if row == 0 else "")
            axis.set_xlabel("TimCover")
            axis.grid(alpha=0.2)
    axes[0][0].set_ylabel("Processing FPS")
    axes[1][0].set_ylabel("Mean judged score")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, format="svg")
    plt.close(fig)
    return f"plot written: {output}"


def main() -> None:
    """Print or write the selected benchmark tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        choices=("omnistar", "livesports", "applications", "all"),
        default="all",
    )
    parser.add_argument("--output", type=Path, help="Markdown output path")
    parser.add_argument("--plot", type=Path, help="Optional OmniStar SVG path")
    args = parser.parse_args()
    reports = {
        "omnistar": omnistar_report,
        "livesports": livesports_report,
        "applications": applications_report,
    }
    selected = list(reports) if args.benchmark == "all" else [args.benchmark]
    text = "\n\n".join(reports[name]() for name in selected) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.plot:
        print(write_plot(args.plot))
    counts = (
        "omnistar_main_table.csv",
        "omnistar_ablation_table.csv",
        "omnistar_verification_ablation.csv",
        "omnistar_sampling_rate.csv",
        "livesports_firematched.csv",
        "application_results.csv",
    )
    print(
        json.dumps(
            {
                "benchmarks": selected,
                "rows": sum(len(read_rows(name)) for name in counts),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
