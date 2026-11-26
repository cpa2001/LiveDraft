"""Render saved OmniStar main, FPS and acceptance figures on CPU.

Run ``python -m evaluate.omnistar.plot_rng_results --data-dir <report-data>``
from the repository root. Report data is supplied by the caller and is not
bundled with the package. Inference, judging and source audits belong to the
report generators.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import matplotlib
from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
from matplotlib import font_manager
from matplotlib import lines

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # pylint: disable=wrong-import-position

_MODEL_TITLES = {
    "livestar": "LiveStar-8B",
    "qwen3vl": "Qwen3-VL-8B-Instruct",
    "internvl3": "InternVL3-9B",
    "qwen35": "Qwen3.5-9B",
}
_MAIN_METRICS = (
    "Semantic Accuracy",
    "Information Completeness",
    "Language Fluency",
    "Writing Conciseness",
    "Semantic Consistency",
    "TimDiff_released",
    "TimRedun",
)
_TARGETS = (0.60, 0.66, 0.72, 0.78, 0.84, 0.90)


@dataclasses.dataclass(frozen=True)
class _SeriesStyle:
    """A measured series and its consistent legend and line appearance."""

    key: str
    label: str
    color: str
    marker: str
    linestyle: str
    filled: bool = True


_MAIN_SERIES = (
    _SeriesStyle("A", "LiveStarPro (vLLM)", "#E69F00", "v", "-."),
    _SeriesStyle("T", "Ours (vLLM)", "#0072B2", "D", "-"),
    _SeriesStyle(
        "R010", "Ours (vLLM) + Revise r=0.10", "#009E73", "o", "--"
    ),
    _SeriesStyle(
        "R020", "Ours (vLLM) + Revise r=0.20", "#D55E00", "^", ":"
    ),
    _SeriesStyle(
        "R030", "Ours (vLLM) + Revise r=0.30", "#CC79A7", "s", "-."
    ),
)
_FPS_SERIES = (
    _SeriesStyle("hf_A", "LiveStarPro", "#4D4D4D", "s", "--", filled=False),
    _SeriesStyle("vllm_A", "LiveStarPro (vLLM)", "#E69F00", "v", "-."),
    _SeriesStyle("vllm_B_temporal", "Ours (vLLM)", "#0072B2", "D", "-"),
)
_ACCEPTANCE_SERIES = (_SeriesStyle("T", "Last Prefix", "#CC79A7", "D", "-"),)


def _configure_arial() -> None:
    """Require Arial and embed TrueType fonts in vector exports.

    Raises:
        RuntimeError: Arial is unavailable after refreshing the font cache.
    """
    font = font_manager.FontProperties(family="Arial")
    try:
        path = font_manager.findfont(font, fallback_to_default=False)
    except ValueError:
        for candidate in font_manager.findSystemFonts():
            if "arial" in pathlib.Path(candidate).stem.lower():
                font_manager.fontManager.addfont(candidate)
        try:
            path = font_manager.findfont(font, fallback_to_default=False)
        except ValueError as error:
            raise RuntimeError(
                "Arial is required for report figures. "
                "Install Arial TrueType fonts and rerun."
            ) from error
    if font_manager.get_font(path).family_name != "Arial":
        raise RuntimeError(f"Expected Arial, but Matplotlib resolved {path}")
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_report(path: pathlib.Path) -> dict[str, Any]:
    """Read a saved JSON report with its measurements and metadata intact."""
    return json.loads(path.read_text(encoding="utf-8"))


def _save_figure(
    figure: mpl_figure.Figure, path: pathlib.Path, *, compact: bool = False
) -> None:
    """Write PNG/PDF copies at path and release the figure, even on failure."""
    options = {"bbox_inches": "tight", "pad_inches": 0.04} if compact else {}
    try:
        for extension in ("png", "pdf"):
            figure.savefig(
                path.with_suffix(f".{extension}"),
                dpi=200 if compact else 180,
                **options,
            )
    finally:
        plt.close(figure)


def main_curve(
    points: list[dict[str, Any]],
    series: str,
    metric: str,
    max_cover: float | None = None,
) -> list[tuple[float, float]]:
    """Select a main-figure curve at its measured TimCover.

    Args:
        points: One model's report points, with series and means fields.
        series: Registered method to draw.
        metric: Metric within each point's means.
        max_cover: Inclusive upper coverage limit, or None for no upper limit.

    Returns:
        Sorted (TimCover, metric) pairs with coverage at least 0.6.
    """
    upper_cover = float("inf") if max_cover is None else max_cover
    return sorted(
        (point["means"]["TimCover"], point["means"][metric])
        for point in points
        if point["series"] == series
        and 0.6 <= point["means"]["TimCover"] <= upper_cover
    )


def _render_main_model(
    points: list[dict[str, Any]],
    output: pathlib.Path,
    model: str,
    max_cover: float | None,
) -> None:
    """Draw seven main metrics and a legend using parent every-fire timing."""
    stem = "livestar" if model == "livestar_vllm" else model
    styles = _MAIN_SERIES
    if any(point["series"] == "HF_A" for point in points):
        styles = (
            _SeriesStyle("HF_A", "LiveStarPro", "#4D4D4D", "s", "--"),
            *_MAIN_SERIES,
        )
    figure, axes = plt.subplots(2, 4, figsize=(17, 7.2), sharex=True)
    for metric, axis in zip(_MAIN_METRICS, axes.flat):
        for style in styles:
            curve = main_curve(points, style.key, metric, max_cover)
            axis.plot(
                [cover for cover, _ in curve],
                [value for _, value in curve],
                label=style.label,
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                linewidth=2,
                markersize=7,
            )
        axis.set_title("TimDiff" if metric == "TimDiff_released" else metric)
        axis.grid(alpha=0.25)
    # The legend replaces the lower-right panel; label the x axis above it.
    legend_axis = axes[1, 3]
    legend_axis.axis("off")
    axes[0, 3].tick_params(labelbottom=True)
    for axis in (*axes[1, :3], axes[0, 3]):
        axis.set_xlabel("TimCover")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle(_MODEL_TITLES.get(stem, model), fontsize=18)
    legend_axis.legend(
        handles, labels, loc="center", frameon=False, fontsize=12
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    _save_figure(figure, output / f"{stem}_main")


def render_main(
    source: pathlib.Path, output: pathlib.Path, *, models: list[str] | None = None
) -> None:
    """Render all *_main.json reports in source to output as PNG/PDF.

    Raises:
        FileNotFoundError: No model main-figure reports exist in source.
    """
    paths = sorted(source.glob("*_main.json"))
    if not paths:
        raise FileNotFoundError(f"No *_main.json plotting inputs in {source}")
    output.mkdir(parents=True, exist_ok=True)
    typography = {"font.size": 14, "axes.titlesize": 15, "legend.fontsize": 14}
    with plt.rc_context(typography):
        for path in paths:
            if models is not None and path.stem.removesuffix("_main") not in models:
                continue
            report = _read_report(path)
            points = [
                point
                for point in report["points"]
                if point["timestamp"] == "parent"
            ]
            for model in sorted({point["model"] for point in points}):
                selected = [p for p in points if p["model"] == model]
                max_cover = report.get("max_plotted_cover", {}).get(
                    model, 0.9 if model == "livestar_vllm" else None
                )
                _render_main_model(selected, output, model, max_cover)


def _draw_performance_curve(
    axis: mpl_axes.Axes,
    points: list[dict[str, Any]],
    style: _SeriesStyle,
    metric: str,
    scale: float,
) -> None:
    """Draw one measured FPS or acceptance series above the coverage cutoff."""
    selected = sorted(
        (point for point in points if point["TimCover"] >= 0.58),
        key=lambda point: point["TimCover"],
    )
    if selected:
        axis.plot(
            [point["TimCover"] for point in selected],
            [scale * point[metric] for point in selected],
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            markerfacecolor=style.color if style.filled else "white",
            linewidth=2.2,
            markersize=6.5,
            markeredgewidth=1.3,
        )


def _render_performance(
    report: dict[str, Any], output: pathlib.Path, *, acceptance: bool
) -> None:
    """Draw one panel per model with a shared vertical range for this metric."""
    metric = "draft_acceptance" if acceptance else report["metric"]
    styles = _ACCEPTANCE_SERIES if acceptance else _FPS_SERIES
    scale = 100.0 if acceptance else 1.0
    highest = max(
        scale * point[metric]
        for model in report["models"]
        for style in styles
        for point in report["curves"][model].get(style.key, [])
        if point["TimCover"] >= 0.58
    )
    suffix = "acceptance" if acceptance else "fps_pareto"
    handles = [
        lines.Line2D(
            [],
            [],
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            linewidth=2.2,
            markersize=6.5,
            markerfacecolor=style.color if style.filled else "white",
            label=style.label,
        )
        for style in styles
        if any(report["curves"][model].get(style.key) for model in report["models"])
    ]
    for model in report["models"]:
        figure, axis = plt.subplots(figsize=(4.8, 4.8))
        curves = report["curves"][model]
        for style in styles:
            _draw_performance_curve(
                axis, curves.get(style.key, []), style, metric, scale
            )
        axis.set(
            title=_MODEL_TITLES.get(model, model).replace(
                "-Instruct", "\nInstruct"
            ),
            xlabel="TimCover",
            xlim=report.get("plot_xlim", (0.58, 0.945)),
            ylim=(0, highest * 1.10),
            ylabel="Accepted / drafted\ntokens (%)" if acceptance else "FPS",
        )
        axis.set_xticks(_TARGETS)
        axis.tick_params(length=4, pad=5)
        axis.grid(alpha=0.22)
        if not acceptance and not curves["hf_A"]:
            axis.text(
                0.04,
                0.06,
                "LiveStarPro not implemented",
                transform=axis.transAxes,
                fontsize=13,
                color="#666666",
            )
        figure.legend(
            handles=handles,
            loc="lower center",
            ncol=1,
            frameon=False,
            bbox_to_anchor=(0.5, 0.015 if len(handles) > 2 else 0.08),
            borderpad=0,
        )
        extra_legend_row = 0.07 if len(handles) > 2 else 0
        figure.subplots_adjust(
            left=0.22, right=0.97,
            bottom=0.34 + extra_legend_row, top=0.82 + extra_legend_row,
        )
        _save_figure(figure, output / f"{model}_{suffix}", compact=True)


def render_fps(
    source: pathlib.Path, output: pathlib.Path, *, only_acceptance: bool = False,
    only_speed: bool = False, models: list[str] | None = None,
) -> None:
    """Render saved FPS and acceptance snapshots, or acceptance alone."""
    output.mkdir(parents=True, exist_ok=True)
    typography = {
        "font.size": 16,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 15,
    }
    with plt.rc_context(typography):
        def selected_report(filename: str) -> dict[str, Any]:
            report = _read_report(source / filename)
            if models is not None:
                report["models"] = [m for m in report["models"] if m in models]
            return report

        if not only_acceptance:
            _render_performance(
                selected_report("fps_pareto_four_models.json"),
                output,
                acceptance=False,
            )
        if not only_speed:
            _render_performance(
                selected_report("acceptance_four_models.json"),
                output,
                acceptance=True,
            )


def main() -> None:
    """Render the selected figure group from saved OmniStar measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-root", type=pathlib.Path, help="external report root containing plot_data and figures")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        help="JSON input directory",
    )
    parser.add_argument(
        "--figures-dir",
        type=pathlib.Path,
        help="render destination; defaults to ./figures",
    )
    parser.add_argument(
        "--only",
        choices=("main", "speed", "fps", "acceptance", "all"),
        default="all",
        help="speed renders FPS only; fps includes acceptance",
    )
    parser.add_argument("--models", nargs="+", choices=tuple(_MODEL_TITLES))
    args = parser.parse_args()
    if args.data_dir is None and args.docs_root is None:
        parser.error("--data-dir or --docs-root is required")
    source = args.data_dir or args.docs_root / "plot_data"
    output = args.figures_dir or (
        args.docs_root / "figures" if args.docs_root else pathlib.Path("figures")
    )
    with plt.rc_context():
        _configure_arial()
        if args.only in ("main", "all"):
            render_main(source, output / "main", models=args.models)
        if args.only in ("speed", "fps", "acceptance", "all"):
            render_fps(
                source,
                output / "fps",
                only_acceptance=args.only == "acceptance",
                only_speed=args.only == "speed",
                models=args.models,
            )


if __name__ == "__main__":
    main()
