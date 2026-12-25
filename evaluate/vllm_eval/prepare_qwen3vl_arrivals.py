"""Freeze causal 0.5/1/2 FPS evidence and arrival manifests from original videos.

Uses the OpenCV-enabled livestar environment. Source range is the intersection
of the released eval list's nominal duration and the source video duration;
every FPS uses that same range. Images are ordinary artifacts, never ViT output.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate import REPO_ROOT as ROOT
from streaming_arrival import FrameArrival, load_manifest, select_causal_frames
from evaluate.common.eval_io import read_samples, read_video_ids
from evaluate.common import paths


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def source_end_seconds(stream, info, pts, start):
    """End of the frozen source range. Prefer stream duration, then container."""
    if stream.get("duration") not in (None, "N/A", ""):
        return float(stream.get("start_time", start)) + float(stream["duration"])
    fmt = (info.get("format") or {}).get("duration")
    if fmt not in (None, "N/A", ""):
        return float(fmt)
    if pts:
        return float(pts[-1])
    raise ValueError("source lacks stream, format, and PTS duration")


def prepare_video(sample, data_root, out_root, rates, playback_rate):
    import cv2
    cv2.setNumThreads(1)
    root, out = Path(data_root), Path(out_root)
    vid = Path(sample["image"][0]).parent.name
    video = next((root / d / (vid + ".mp4") for d in ("videos", "videos_2")
                  if (root / d / (vid + ".mp4")).exists()), None)
    if video is None:
        raise ValueError("missing source video: " + vid)
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_frames", "-show_streams", "-show_entries",
        "frame=best_effort_timestamp_time:stream=start_time,duration:format=duration",
        "-show_format", "-of", "json", str(video)], text=True))
    pts = [float(f["best_effort_timestamp_time"]) for f in info["frames"]]
    stream = info["streams"][0]
    start = pts[0]
    try:
        stream_end = source_end_seconds(stream, info, pts, start)
    except ValueError as error:
        raise ValueError(str(error) + ": " + vid) from error
    end = min(start + len(sample["image"]), stream_end)
    selected = {fps: list(select_causal_frames(pts, fps, start, end)) for fps in rates}
    indices = set(index for selection in selected.values() for _, index in selection)
    images = out / "frames" / vid
    images.mkdir(parents=True)
    capture = cv2.VideoCapture(str(video))
    identities = {}
    try:
        for index in range(max(indices) + 1):
            if not capture.grab():
                raise ValueError("source decode ended before selected frame: " + vid)
            if index not in indices:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("selected frame unavailable: " + vid)
            path = images / ("f%08d.jpg" % index)
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("JPEG encode failed: " + vid)
            payload = encoded.tobytes()
            path.write_bytes(payload)
            identities[index] = (str(path), hashlib.sha256(payload).hexdigest())
    finally:
        capture.release()
    manifests = {}
    for fps, selection in selected.items():
        manifests[fps] = [asdict(FrameArrival(
            video_id=vid, frame_id="f%08d" % index, path=identities[index][0],
            image_sha256=identities[index][1], sample_time=target,
            evidence_source_time=pts[index], scheduled_arrival_offset=(target - start) / playback_rate,
            source_start=start, source_end=end, input_fps=fps, playback_rate=playback_rate,
            source_frame_index=index)) for target, index in selection]
    raw_duration = stream.get("duration")
    audit = {"video_id": vid, "source_video": str(video), "source_sha256": digest(video),
             "source_start": start, "source_end": end,
             "stream_duration": float(raw_duration) if raw_duration not in (None, "N/A", "") else stream_end,
             "duration_source": "stream" if raw_duration not in (None, "N/A", "") else "format_or_pts",
             "nominal_eval_seconds": len(sample["image"]), "opencv": cv2.__version__,
             "source_pts_sha256": hashlib.sha256(json.dumps(pts).encode()).hexdigest(),
             "source_frames": len(pts), "extracted_unique_frames": len(indices)}
    return audit, manifests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=str(paths.OMNISTAR_ROOT))
    p.add_argument("--video-ids", required=True)
    p.add_argument("--fps", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    p.add_argument("--playback-rate", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    if args.workers < 1 or args.playback_rate <= 0 or any(f <= 0 for f in args.fps):
        p.error("rates and worker count must be positive")
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    subset = read_video_ids(args.video_ids)
    eval_path = Path(args.data_root) / "RNG_task_eval.jsonl"
    samples = read_samples(str(eval_path), video_ids=subset)
    rates = sorted(set(args.fps))
    config = {"schema": "causal_pts_arrivals_v1", "args": vars(args),
              "source_range_policy": "[first PTS, min(first PTS + eval image count, stream end))",
              "sampler": "latest source PTS <= sample_time; no duplicate evidence",
              "script_sha256": digest(__file__), "arrival_source_sha256": digest(ROOT / "inference/streaming_arrival.py"),
              "eval_sha256": digest(eval_path), "subset_sha256": digest(args.video_ids)}
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "subset.txt").write_text("\n".join(subset) + "\n")
    collected = {f: [] for f in rates}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(prepare_video, s, args.data_root, str(out), rates, args.playback_rate) for s in samples]
        with (out / "source_audit.jsonl").open("w") as stream:
            for i, future in enumerate(as_completed(pending)):
                audit, manifests = future.result()
                stream.write(json.dumps(audit) + "\n")
                stream.flush()
                for rate, rows in manifests.items():
                    collected[rate].extend(rows)
                print("%d/%d %s %d frames" % (i + 1, len(samples), audit["video_id"],
                                             audit["extracted_unique_frames"]), flush=True)
    summary = {}
    for rate, rows in collected.items():
        directory = out / ("f%g_r%g" % (rate, args.playback_rate))
        directory.mkdir()
        path = directory / "frame_manifest.jsonl"
        rows.sort(key=lambda r: (r["video_id"], r["sample_time"]))
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        videos, manifest_hash = load_manifest(path)
        summary[rate] = {"videos": len(videos), "frames": len(rows), "manifest_hash": manifest_hash,
                         "max_pts_lag_seconds": max(r["sample_time"] - r["evidence_source_time"] for r in rows),
                         "future_frames": sum(r["evidence_source_time"] > r["sample_time"] for r in rows)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
