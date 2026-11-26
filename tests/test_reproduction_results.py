"""CPU checks for paper-aligned benchmark summaries and cross-file consistency."""

from __future__ import annotations

import json

from reproduction import rebuild_results


def _interpolate_at(points: list[list[float]], target_x: float = 0.82) -> float:
    ordered = sorted(points, key=lambda pair: pair[0])
    for (x0, y0), (x1, y1) in zip(ordered, ordered[1:]):
        if x0 <= target_x <= x1:
            weight = (target_x - x0) / (x1 - x0)
            return y0 + weight * (y1 - y0)
    raise AssertionError(f"target_x={target_x} outside curve range")


def test_all_shipped_csvs_have_expected_rows_and_clean_columns() -> None:
    """Check shipped CSVs have expected row counts and well-aligned columns."""
    expected = {
        "omnistar_main_table.csv": 9,
        "omnistar_ablation_table.csv": 3,
        "omnistar_same_cover_082.csv": 18,
        "omnistar_verification_ablation.csv": 3,
        "omnistar_sampling_rate.csv": 6,
        "livesports_firematched.csv": 20,
        "application_results.csv": 8,
    }
    for name, count in expected.items():
        rows = rebuild_results.read_rows(name)
        assert len(rows) == count, f"{name}: expected {count}, got {len(rows)}"
        for row in rows:
            assert None not in row, f"{name}: extra trailing column in {row}"
            assert all(k is not None for k in row)


def test_omnistar_tables_and_curves_are_mutually_consistent() -> None:
    """Verify Table 1, same-cover breakdown, and Fig. 3 / Fig. S1 JSONs agree."""
    main_rows = {
        (r["model"], r["system"]): r
        for r in rebuild_results.read_rows("omnistar_main_table.csv")
    }
    same_cover = {
        (r["model"], r["system"]): r
        for r in rebuild_results.read_rows("omnistar_same_cover_082.csv")
    }
    speed_quality = json.loads(
        (rebuild_results.DATA / "omnistar_speed_quality.json").read_text(
            encoding="utf-8"
        )
    )
    dimensions = json.loads(
        (rebuild_results.DATA / "omnistar_quality_dimensions.json").read_text(
            encoding="utf-8"
        )
    )

    dim_to_col = {
        "Semantic Accuracy": "accuracy",
        "Information Completeness": "completeness",
        "Language Fluency": "fluency",
        "Writing Conciseness": "conciseness",
        "Semantic Consistency": "consistency",
        "TimRedun": "timredun",
    }

    for (model, system), row in main_rows.items():
        same_key = (
            model,
            "LiveDraft (gamma=0.1)" if system == "LiveDraft" else system,
        )
        peer = same_cover[same_key]
        for col in (
            "fps",
            "accuracy",
            "completeness",
            "fluency",
            "conciseness",
            "consistency",
            "timredun",
        ):
            assert float(row[col]) == float(peer[col]), (
                f"Mismatch on {model}/{system}/{col}: {row[col]} vs {peer[col]}"
            )

        curve_fps = _interpolate_at(speed_quality[model]["speed"][system], 0.82)
        assert f"{curve_fps:.2f}" == f"{float(row['fps']):.2f}", (
            f"Speed curve mismatch on {model}/{system}: {curve_fps:.4f} vs {row['fps']}"
        )

        dim_series = (
            "LiveDraft (gamma=0.1)" if system == "LiveDraft" else system
        )
        for dim_name, col in dim_to_col.items():
            curve_val = _interpolate_at(
                dimensions[model][dim_name][dim_series], 0.82
            )
            assert f"{curve_val:.2f}" == f"{float(row[col]):.2f}", (
                f"Dimension curve mismatch on {model}/{system}/{dim_name}: "
                f"{curve_val:.4f} vs {row[col]}"
            )


def test_livesports_and_application_tables_complete() -> None:
    """Verify LiveSports-3K and agent application tables contain valid numbers."""
    livesports = rebuild_results.read_rows("livesports_firematched.csv")
    qwen35_g01 = next(
        r
        for r in livesports
        if r["model"] == "Qwen3.5-9B"
        and r["system"] == "LiveDraft"
        and r["gamma"] == "0.1"
    )
    assert qwen35_g01["win_rate_percent"] == "43.98"
    assert qwen35_g01["fps"] == "5.33"
    assert qwen35_g01["words_per_event"] == "97.1"
    for row in livesports:
        assert float(row["fps"]) > 0
        assert float(row["words_per_event"]) > 0
        assert float(row["win_rate_percent"]) > 0

    apps = rebuild_results.read_rows("application_results.csv")
    for row in apps:
        assert row["system"] in {"Native", "LiveDraft"}
        assert float(row["success_percent"]) > 0
        assert float(row["task_seconds"]) > 0


def test_rebuild_results_renders_all_reports() -> None:
    """Verify report generators produce non-empty Markdown for all benchmarks."""
    for builder in (
        rebuild_results.omnistar_report,
        rebuild_results.livesports_report,
        rebuild_results.applications_report,
    ):
        rendered = builder()
        assert "| --- |" in rendered
        assert len(rendered.splitlines()) >= 6
