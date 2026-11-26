"""Recover OmniStar image PTS from source videos and verify JPEG identity.

Run with the livestar Python environment (OpenCV installed). This is a read-only
asset audit, NOT a resampler. A filename index alone is never accepted as a
timestamp: ffprobe locates its PTS and OpenCV must reproduce the JPEG bytes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone
from evaluate.common import paths


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit_video(sample, data_root):
    import cv2
    cv2.setNumThreads(1)
    root = Path(data_root)
    video_id = Path(sample["image"][0]).parent.name
    candidates = [root / directory / (video_id + ".mp4") for directory in ("videos", "videos_2")]
    video = next((p for p in candidates if p.exists()), None)
    if video is None:
        return {"video_id": video_id, "passed": False, "reason": "missing_source_video"}, []
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video)], text=True)
    pts = [float(f["best_effort_timestamp_time"]) for f in json.loads(output)["frames"]]
    if not pts or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("non-monotonic source PTS: " + video_id)
    paths = [root / p.removeprefix("data/") for p in sample["image"]]
    indices = [int(p.stem.rsplit("_", 1)[1]) for p in paths]
    if indices != sorted(set(indices)) or indices[-1] >= len(pts):
        raise ValueError("frame indices do not map to decoded source: " + video_id)
    desired = {index: (i, path) for i, (index, path) in enumerate(zip(indices, paths))}
    capture = cv2.VideoCapture(str(video))
    records = []
    try:
        for source_index in range(indices[-1] + 1):
            if not capture.grab():
                raise ValueError("source decode stopped early: " + video_id)
            if source_index not in desired:
                continue
            ordinal, path = desired[source_index]
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("source frame unavailable: " + video_id)
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("JPEG encode failed: " + video_id)
            actual_hash = digest(path)
            reproduced_hash = hashlib.sha256(encoded.tobytes()).hexdigest()
            source_time = pts[source_index]
            records.append({
                "video_id": video_id, "frame_id": ordinal, "path": str(path),
                "image_sha256": actual_hash, "source_frame_index": source_index,
                "evidence_source_time": source_time, "time_origin": "source_video_pts",
                "sample_time": float(ordinal), "scheduled_arrival_offset": float(ordinal),
                "nominal_input_fps": 1.0, "playback_rate": 1.0,
                "pts_minus_nominal_seconds": source_time - ordinal,
                "causal_at_nominal_time": source_time <= ordinal + 1e-6,
                "jpeg_identity_verified": actual_hash == reproduced_hash,
                "legacy_benchmark_second": ordinal + 1,
                "legacy_minus_source_seconds": ordinal + 1 - source_time})
    finally:
        capture.release()
    verified = all(r["jpeg_identity_verified"] for r in records)
    exact_grid = all(abs(r["pts_minus_nominal_seconds"]) <= 1e-6 for r in records)
    row = {"video_id": video_id, "passed": verified, "source_video": str(video),
           "source_sha256": digest(video), "source_frame_count": len(pts),
           "selected_frames": len(records), "jpeg_exact": sum(r["jpeg_identity_verified"] for r in records),
           "source_range": [pts[indices[0]], pts[indices[-1]]],
           "exact_zero_based_1fps": exact_grid,
           "future_at_nominal_time": sum(not r["causal_at_nominal_time"] for r in records),
           "max_abs_pts_error": max(abs(r["pts_minus_nominal_seconds"]) for r in records),
           "opencv": cv2.__version__,
           "legacy_one_based_time_equals_pts": all(abs(r["legacy_minus_source_seconds"]) <= 1e-6 for r in records)}
    return row, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(paths.OMNISTAR_ROOT))
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", help="Defaults to artifacts/evaluation/verification/omnistar_rng/<check-id>/")
    args = p.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        p.error("workers and limit must be positive")
    if args.out_dir is None:
        check = "source-pts-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.out_dir = str(paths.evaluation_artifact_dir("verification", "omnistar_rng", check))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    eval_file = Path(args.data_root) / "RNG_task_eval.jsonl"
    samples = [json.loads(line) for line in eval_file.read_text().splitlines()][:args.limit]
    config = {"schema": "omnistar_source_pts_audit_v1", "args": vars(args),
              "script_sha256": digest(__file__), "eval_sha256": digest(eval_file),
              "ffprobe": subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0],
              "jpeg_check": "OpenCV default JPEG encode of decoded source frame; exact SHA256",
              "warning": "audit rows need causal_at_nominal_time AND jpeg_identity_verified before use; legacy times differ"}
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows, manifest = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_video, s, args.data_root): s for s in samples}
        with (out / "video_audit.jsonl").open("w") as stream:
            for future in as_completed(futures):
                row, records = future.result()
                rows.append(row)
                manifest.extend(records)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print("%d/%d %s exact=%s/%s" % (len(rows), len(samples), row["video_id"],
                      row.get("jpeg_exact", 0), row.get("selected_frames", 0)), flush=True)
    manifest.sort(key=lambda r: (r["video_id"], r["frame_id"]))
    with (out / "audited_frame_manifest.jsonl").open("w") as stream:
        for record in manifest:
            stream.write(json.dumps(record) + "\n")
    summary = {"videos": len(rows), "images": len(manifest),
               "identity_verified_videos": sum(r["passed"] for r in rows),
               "identity_verified_images": sum(r["jpeg_identity_verified"] for r in manifest),
               "exact_zero_based_1fps_videos": sum(r.get("exact_zero_based_1fps", False) for r in rows),
               "future_images_at_nominal_time": sum(not r["causal_at_nominal_time"] for r in manifest),
               "legacy_one_based_time_equals_pts_videos": sum(r.get("legacy_one_based_time_equals_pts", False) for r in rows),
               "manifest_sha256": digest(out / "audited_frame_manifest.jsonl"),
               "failed": [r["video_id"] for r in rows if not r["passed"]]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
