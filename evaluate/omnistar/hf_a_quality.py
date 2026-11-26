"""Prepare HF A judging inputs and combine them with frozen plotting data."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

from evaluate import REPO_ROOT
from evaluate.common.paths import evaluation_artifact_dir, resolve_recorded
from evaluate.common.eval_infer_result import _load_ground_truth_segments
from evaluate.common.plot_data import write_model_data
from evaluate.omnistar.score_content_form_session import KINDS, load_arm
from evaluate.vllm_eval.score_revise import score_records


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).absolute().relative_to(REPO_ROOT))


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def prepare(campaign, data_dir, gt):
    """Snapshot all published HF A FPS points without changing source results."""
    campaign, data_dir, gt = Path(campaign), Path(data_dir), Path(gt)
    campaign.mkdir(parents=True, exist_ok=False)
    frozen = campaign / "inputs" / "plot_data"
    frozen.mkdir(parents=True)
    # Preserve every existing plotting input, including its historical identity.
    for path in sorted(data_dir.glob("*")):
        if path.is_file() and path.suffix in (".json", ".csv"):
            shutil.copy2(path, frozen / path.name)
    gt_copy = campaign / "inputs" / "RNG_task_eval.txt"
    shutil.copy2(gt, gt_copy)
    fps = read(frozen / "fps_pareto_four_models.json")
    reference_ids, arms, prompts, names = None, [], set(), set()
    for model, curves in fps["curves"].items():
        for point in curves["hf_A"]:
            source = resolve_recorded(point["run"])
            original = source / "online_eval_result.jsonl"
            rows = records(original)
            ids = [row["video_id"] for row in rows]
            if len(ids) != 200 or len(set(ids)) != 200:
                raise ValueError("HF A input must contain 200 unique videos: " + str(source))
            if reference_ids is None:
                reference_ids = ids
            if ids != reference_ids:
                raise ValueError("HF A video order differs: " + str(source))
            if source.name in names:
                raise ValueError("Duplicate arm name: " + source.name)
            names.add(source.name)
            destination = campaign / "inputs" / "arms" / source.name
            destination.mkdir(parents=True)
            adapted = []
            for row in rows:
                if row.get("schema") != "source_seconds_emissions_v1":
                    raise ValueError("Unexpected HF A schema")
                fires = row["fires"]
                times = [float(fire["source_seconds"]) for fire in fires]
                if times != sorted(times):
                    raise ValueError("Unordered fires in " + row["video_id"])
                adapted.append(dict(
                    schema="hf_a_content_form_input_v1",
                    video_id=row["video_id"],
                    result=[[fire["source_seconds"], fire["caption"]] for fire in fires],
                ))
            pred = destination / "online_eval_result.jsonl"
            pred.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in adapted),
                encoding="utf-8",
            )
            loaded = load_arm(destination, str(gt_copy))
            for source_row, pair in zip(rows, loaded["pairs"]):
                truth, prediction = pair["gt_result_pair"][0]
                expected = " ".join(f["caption"] for f in source_row["fires"] if f["caption"])
                if prediction != expected or not truth.strip() or not prediction.strip():
                    raise ValueError("Narrative adaptation changed or emptied a video")
                for kind, template, _dims, _name in KINDS:
                    prompt = template.format(ground_truth=truth, model_response=prediction)
                    prompts.add(hashlib.sha256(json.dumps([kind, prompt]).encode()).hexdigest())
            arms.append(dict(
                arm=source.name, model=model, harness="hf", series="A",
                source_run=relative(source), source_sha256=digest(original),
                judge_input=relative(destination), judge_input_sha256=digest(pred),
                videos=len(rows), fires=sum(len(row["fires"]) for row in rows),
                fps_point=point,
            ))
    if not arms:
        raise ValueError("No HF A points selected")
    source_dir = campaign / "provenance" / "scripts"
    source_dir.mkdir(parents=True)
    for path in [
        Path(__file__),
        Path(__file__).with_name("score_content_form_session.py"),
        Path(__file__).with_name("score_allresp_session.py"),
        Path(__file__).with_name("score_semcor_sumfluen.py"),
    ]:
        shutil.copy2(path, source_dir / path.name)
    manifest = dict(
        schema="hf_a_quality_campaign_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        model="gpt-5.4-mini", workers=128, tag="hf_a_cf",
        scope="LiveStarPro baseline evaluation; vLLM judge results reused unchanged",
        ground_truth=relative(gt_copy), ground_truth_sha256=digest(gt_copy),
        frozen_plot_data=relative(frozen),
        input_hashes={p.name: digest(p) for p in sorted(frozen.iterdir())},
        arms=arms, video_order=reference_ids, unique_prompts=len(prompts),
        occurrences=len(arms) * len(reference_ids) * 2,
        judge_session_policy="Evaluate LiveStarPro baseline using the shared judge rubric",
    )
    write(campaign / "campaign.json", manifest)
    verification = evaluation_artifact_dir("verification", campaign.name, "input-validation")
    write(verification / "report.json", dict(
        passed=True, arms=len(arms), videos_per_arm=len(reference_ids),
        counts_by_model=dict(Counter(arm["model"] for arm in arms)),
        unique_prompts=len(prompts), occurrences=manifest["occurrences"],
        source_predictions_unchanged=True, all_caption_text_preserved=True,
    ))
    print(json.dumps(dict(
        campaign=str(campaign), arms=len(arms),
        models=dict(Counter(arm["model"] for arm in arms)),
        unique_prompts=len(prompts), occurrences=manifest["occurrences"],
    )), flush=True)


def write_csv(path, rows):
    """Flatten means while keeping detailed evidence in the JSON files."""
    flat = []
    for item in rows:
        row = {k: v for k, v in item.items() if not isinstance(v, (dict, list))}
        row.update(item.get("means", {}))
        flat.append(row)
    fields = list(dict.fromkeys(key for row in flat for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def hf_points(arm, judge_dir, manifest, frame_counts):
    """Join fresh quality with source-time metrics and frozen HF costs."""
    source = resolve_recorded(arm["source_run"]) / "online_eval_result.jsonl"
    if digest(source) != arm["source_sha256"]:
        raise ValueError("HF A source prediction changed")
    rows = records(source)
    gt = _load_ground_truth_segments(manifest["ground_truth"])
    timing = score_records(rows, gt, timestamp="final")
    score_path = judge_dir / arm["arm"] / ("content_form_" + manifest["tag"] + ".json")
    quality = read(score_path)
    if quality["summary"]["n_failed_calls"] or quality["summary"]["n_videos"] != 200:
        raise ValueError("Incomplete HF A quality: " + arm["arm"])
    qrows = {row["video_id"]: row for row in quality["per_video"]}
    trows = {row["video_id"]: row for row in timing["per_video"]}
    if set(qrows) != set(manifest["video_order"]) or len(quality["per_video"]) != 200:
        raise ValueError("HF A judge coverage mismatch")
    per_video = []
    for row in rows:
        vid = row["video_id"]
        scores = dict(qrows[vid]["content_dims"], **qrows[vid]["form_dims"])
        wanted = {dim for _, _, dims, _ in KINDS for dim in dims}
        if set(scores) != wanted or any(
            not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 10
            for v in scores.values()
        ):
            raise ValueError("Invalid five-dimensional score")
        metrics = {k: v for k, v in trows[vid].items() if k not in ("video_id", "n_responses")}
        per_video.append(dict(
            video_id=vid, **scores, **metrics,
            deliveries=trows[vid]["n_responses"],
            raw_fires=len(row["fires"]),
            words=sum(len(fire["caption"].split()) for fire in row["fires"]),
            frames=frame_counts[vid],
        ))
    means = {
        key: sum(row[key] for row in per_video) / len(per_video)
        for key in per_video[0] if key != "video_id"
    }
    if not math.isclose(means["TimCover"], arm["fps_point"]["TimCover"], abs_tol=1e-10):
        raise ValueError("HF A source timing differs from published FPS point")
    means["processing_fps"] = arm["fps_point"]["processing_fps"]
    common = dict(
        model="livestar_vllm" if arm["model"] == "livestar" else arm["model"],
        backbone=arm["model"], harness="hf", series="HF_A",
        parameter=arm["fps_point"]["parameter"],
        target_TimCover=arm["fps_point"].get("target_TimCover"),
        run=arm["source_run"], cost_run=arm["source_run"], arm=arm["arm"],
        means=means, per_video=per_video,
        source_sha256=arm["source_sha256"],
        judge_input_sha256=arm["judge_input_sha256"],
        judge_tag=manifest["tag"], judge_model=manifest["model"],
        judge_file=relative(score_path), judge_sha256=digest(score_path),
        quality_origin="new_hf_a_judging",
        fps_definition="total frames / sum(HF loop seconds + ViT seconds)",
    )
    # An unmodified emission has the same source time in all three readings.
    return [dict(common, timestamp=reading) for reading in ("parent", "final", "start")]


def export(campaign, output):
    """Export all plotting inputs together, reusing every old vLLM score."""
    campaign, output = Path(campaign), Path(output)
    manifest = read(campaign / "campaign.json")
    judge_dir = campaign / "judges" / manifest["tag"]
    judged = read(judge_dir / "summary.json")
    if judged["failed_unique"] or set(judged["arm_results"]) != {a["arm"] for a in manifest["arms"]}:
        raise ValueError("Judge session is incomplete")
    if judged["model"] != "gpt-5.4-mini" or judged["matched_videos"] != 200:
        raise ValueError("Unexpected judge identity or coverage")
    frozen = Path(manifest["frozen_plot_data"])
    for name, expected in manifest["input_hashes"].items():
        if digest(frozen / name) != expected:
            raise ValueError("Frozen plotting input changed: " + name)
    output.mkdir(parents=True, exist_ok=False)
    all_quality, new_quality, existing_count = [], [], 0
    for source in sorted(frozen.iterdir()):
        if not source.name.endswith(("_main.json", "_main.csv")):
            shutil.copy2(source, output / source.name)
    for source in sorted(frozen.glob("*_main.json")):
        report = read(source)
        source_digest = digest(source)
        original_points = report["points"]
        model = source.name.removesuffix("_main.json")
        frame_counts = {row["video_id"]: row["frames"] for row in original_points[0]["per_video"]}
        augmented = []
        for original in original_points:
            point = copy.deepcopy(original)
            point.update(
                backbone=model, harness="vllm", judge_model="gpt-5.4-mini",
                quality_origin="reused_historical_judging",
                source_plot_file=relative(source), source_plot_sha256=source_digest,
            )
            if any(point[key] != value for key, value in original.items()):
                raise ValueError("An existing quality record was changed")
            augmented.append(point)
        existing_count += len(augmented)
        for arm in manifest["arms"]:
            if arm["model"] == model:
                added = hf_points(arm, judge_dir, manifest, frame_counts)
                augmented.extend(added)
                new_quality.extend(added)
        report.update(
            points=augmented,
            assembly_campaign=relative(campaign),
            assembly_policy="HF A newly judged; historical vLLM scores reused without rejudging",
            judge_sessions=sorted({point["judge_tag"] for point in augmented}),
        )
        report["limitations"] = report.get("limitations", []) + [
            "HF A and vLLM scores retain their separate original judge sessions.",
            "HF and vLLM FPS use their recorded timing definitions and measurement sessions.",
        ]
        write_model_data(report, output, "main")
        all_quality.extend(augmented)
    write_csv(output / "quality_all_models.csv", all_quality)
    write(output / "hf_a_quality.json", dict(
        schema="hf_a_quality_v1", campaign=relative(campaign),
        judge_session=relative(judge_dir), points=new_quality,
    ))
    write_csv(output / "hf_a_quality.csv", new_quality)
    fps = read(frozen / "fps_pareto_four_models.json")
    vllm_fps = read(frozen / "vllm_fps_four_models.json")
    speeds = []
    for model, curves in fps["curves"].items():
        speeds.extend(dict(p, harness="hf", series="HF_A") for p in curves["hf_A"])
    for model, curves in vllm_fps["curves"].items():
        for series, points in curves.items():
            speeds.extend(dict(p, harness="vllm", series=series) for p in points)
    write_csv(output / "speed_all_models.csv", speeds)
    accepted = read(frozen / "acceptance_four_models.json")
    acceptance = []
    for model, curves in accepted["curves"].items():
        for series, points in curves.items():
            acceptance.extend(dict(p, model=model, harness="vllm", series=series) for p in points)
    write_csv(output / "acceptance_all_models.csv", acceptance)
    metadata = dict(
        schema="omnistar_unified_plot_data_v1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        campaign=relative(campaign),
        quality=dict(
            existing_records_reused=existing_count, new_hf_records=len(new_quality),
            unique_hf_arms=len(manifest["arms"]), videos_per_arm=200,
            timestamps=["parent", "final", "start"],
            new_judge=manifest["model"], new_session=relative(judge_dir),
            hf_counts_by_model=dict(Counter(a["model"] for a in manifest["arms"])),
            all_sessions=sorted({p["judge_tag"] for p in all_quality}),
        ),
        speed_points=len(speeds), acceptance_points=len(acceptance),
        missing=manifest["missing"],
        files={p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(output.iterdir())},
        frozen_inputs=manifest["input_hashes"],
    )
    write(output / "manifest.json", metadata)
    verification = evaluation_artifact_dir("verification", campaign.name, "export")
    write(verification / "report.json", dict(
        passed=True, old_quality_records_preserved=existing_count,
        new_hf_arms=len(manifest["arms"]), new_hf_video_scores=len(manifest["arms"]) * 200,
        all_five_dimensions_complete=True, failed_judge_calls=0,
        hf_TimCover_matches_frozen_measurements=True,
        source_prediction_hashes_unchanged=True,
        output=relative(output), manifest_sha256=digest(output / "manifest.json"),
    ))
    print(json.dumps(dict(
        output=str(output), hf_arms=len(manifest["arms"]),
        old_quality_records=existing_count, new_quality_records=len(new_quality),
        speed_points=len(speeds), acceptance_points=len(acceptance),
    )), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--campaign", type=Path, required=True)
    command.add_argument("--data-dir", type=Path, required=True)
    command.add_argument("--gt", type=Path, default=Path("OmniStar-RNG/RNG_task_eval.txt"))
    command = commands.add_parser("export")
    command.add_argument("--campaign", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.campaign, args.data_dir, args.gt)
    else:
        export(args.campaign, args.out)


if __name__ == "__main__":
    main()
