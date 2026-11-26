#!/usr/bin/env python3
"""Prepare LiveSports-3K-CC events, PTS-audited frames, and frozen subsets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import atomic_write_json, atomic_write_jsonl
from evaluate.livesports_cc.protocol import (
    BASELINE_SHA256,
    CC_JSON_SHA256,
    SAMPLE_RULE_VERSION,
    SCHEMA_VERSION,
    ProtocolError,
    align_events_and_baseline,
    collapse_duplicate_pts,
    event_manifest_row,
    load_baseline_rows,
    load_cc_records,
    load_events,
    prepared_from_event,
    select_event_samples,
    select_subset_keys,
    sha256_file,
    source_end_seconds,
    validate_input_hashes,
    verify_pts_annotation_mapping,
    video_covers_end,
)
from streaming_arrival import FrameArrival, load_manifest


def ffprobe_version() -> str:
    try:
        return subprocess.check_output(["ffprobe", "-version"], text=True).splitlines()[0]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProtocolError("ffprobe is not available: %s" % exc)


def tool_report() -> dict:
    report = {
        "ffprobe": None,
        "ffmpeg": None,
        "ffprobe_ok": False,
        "ffmpeg_ok": False,
    }
    for name in ("ffprobe", "ffmpeg"):
        path = shutil.which(name)
        report[name] = path
        report[name + "_ok"] = bool(path)
    try:
        report["ffprobe_version"] = ffprobe_version()
        report["ffprobe_ok"] = True
    except ProtocolError as exc:
        report["ffprobe_error"] = str(exc)
        report["ffprobe_ok"] = False
    return report


def probe_video(video_path: str) -> dict:
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_frames", "-show_streams", "-show_entries",
        "frame=best_effort_timestamp_time:stream=start_time,duration,avg_frame_rate"
        ":format=duration",
        "-show_format", "-of", "json", video_path,
    ], text=True))
    frames = info.get("frames") or []
    pts = []
    for frame in frames:
        value = frame.get("best_effort_timestamp_time")
        if value in (None, "N/A", ""):
            raise ProtocolError("frame without PTS in %s" % video_path)
        pts.append(float(value))
    if not pts:
        raise ProtocolError("no PTS frames in %s" % video_path)
    raw_pts = pts
    _kept, _idx, dropped = collapse_duplicate_pts(raw_pts)
    stream = (info.get("streams") or [{}])[0]
    start = raw_pts[0]
    stream_end = source_end_seconds(stream, info, raw_pts, start)
    return {
        "video_path": video_path,
        "pts": raw_pts,
        "stream": stream,
        "info": info,
        "start": start,
        "stream_end": stream_end,
        "source_sha256": sha256_file(video_path),
        "source_pts_sha256": hashlib.sha256(
            json.dumps(raw_pts, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "source_frames": len(raw_pts),
        "dropped_duplicate_pts": dropped,
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "decoder": ffprobe_version(),
    }


def _prepare_one_video(payload):
    video_path, event_rows, frames_root, fps, playback_rate = payload
    probe = probe_video(video_path)
    pts = probe["pts"]
    windows = [(row["begin"], row["end"]) for row in event_rows]
    mapping = verify_pts_annotation_mapping(pts, windows)
    needed = set()
    event_samples = {}
    max_start_shift = 0.0
    for row in event_rows:
        video_covers_end(pts, probe["stream_end"], row["end"], fps)
        t0, samples = select_event_samples(pts, row["begin"], row["end"], fps)
        start_shift = t0 - row["begin"]
        max_start_shift = max(max_start_shift, start_shift)
        event_samples[row["key"]] = {
            "t0": t0,
            "start_shift": start_shift,
            "samples": samples,
        }
        needed.update(index for _sample, index, _pts in samples)
    video_id = event_rows[0]["video_id"]
    images = Path(frames_root) / str(video_id)
    images.mkdir(parents=True, exist_ok=True)

    import cv2
    cv2.setNumThreads(1)
    identities = {}
    missing = []
    for index in sorted(needed):
        path = images / ("f%08d.jpg" % index)
        if path.is_file():
            payload_bytes = path.read_bytes()
            identities[index] = (str(path.resolve()), hashlib.sha256(payload_bytes).hexdigest())
        else:
            missing.append(index)
    if missing:
        capture = cv2.VideoCapture(video_path)
        try:
            last = max(needed)
            for index in range(last + 1):
                if not capture.grab():
                    raise ProtocolError(
                        "decode ended before selected frame %d of %s" % (index, video_path)
                    )
                if index not in needed or index in identities:
                    continue
                ok, frame = capture.retrieve()
                if not ok:
                    raise ProtocolError("selected frame %d unavailable: %s" % (index, video_path))
                path = images / ("f%08d.jpg" % index)
                ok, encoded = cv2.imencode(".jpg", frame)
                if not ok:
                    raise ProtocolError("JPEG encode failed: %s #%d" % (video_path, index))
                payload_bytes = encoded.tobytes()
                path.write_bytes(payload_bytes)
                identities[index] = (str(path.resolve()), hashlib.sha256(payload_bytes).hexdigest())
        finally:
            capture.release()

    arrivals = []
    for row in event_rows:
        packed = event_samples[row["key"]]
        t0 = packed["t0"]
        for event_i, (sample, source_index, evidence) in enumerate(packed["samples"]):
            path, digest = identities[source_index]
            arrivals.append(asdict(FrameArrival(
                video_id=row["key"],
                frame_id="f%08d" % event_i,
                path=path,
                image_sha256=digest,
                sample_time=sample,
                evidence_source_time=evidence,
                scheduled_arrival_offset=(sample - t0) / playback_rate,
                source_start=t0,
                source_end=row["end"],
                input_fps=fps,
                playback_rate=playback_rate,
                source_frame_index=source_index,
            )))
    import cv2 as _cv2
    audit = {
        "video_id": video_id,
        "source_video": video_path,
        "source_sha256": probe["source_sha256"],
        "source_pts_sha256": probe["source_pts_sha256"],
        "source_start": probe["start"],
        "stream_end": probe["stream_end"],
        "source_frames": probe["source_frames"],
        "dropped_duplicate_pts": probe.get("dropped_duplicate_pts") or [],
        "extracted_unique_frames": len(identities),
        "pts_annotation_mapping": mapping,
        "max_start_shift": max_start_shift,
        "avg_frame_rate": probe["avg_frame_rate"],
        "decoder": probe["decoder"],
        "opencv": _cv2.__version__,
        "events": [row["key"] for row in event_rows],
    }
    return audit, arrivals


def check_only(args) -> dict:
    tools = tool_report()
    hashes = validate_input_hashes(args.cc_json, args.baseline)
    events = load_events(args.cc_json, args.videos_root)
    baseline = load_baseline_rows(args.baseline)
    align_events_and_baseline(events, baseline, cc_hash=hashes["cc_json_sha256"])
    raw = load_cc_records(args.cc_json)
    classes = {("%s_%s" % (row["video_id"], row["event_id"])): row.get("class", "")
               for row in raw}
    ytb = [event for event in events if Path(event.video_path).name.startswith("ytb_")]
    empty = [event for event in events if not event.preasr_text]
    report = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "n_events": len(events),
        "n_videos": len({event.video_path for event in events}),
        "n_baseline": len(baseline),
        "empty_preasr": len(empty),
        "ytb_events": len(ytb),
        "ytb_files": len({Path(event.video_path).name for event in ytb}),
        "classes": len(set(classes.values())),
        "min_duration": min(event.end - event.begin for event in events),
        "max_duration": max(event.end - event.begin for event in events),
        "mean_duration": sum(event.end - event.begin for event in events) / len(events),
        "input_hashes": hashes,
        "tools": tools,
        "notes": (
            "check-only validated fields/keys/paths/input hashes/tools; "
            "no model, judge, or frame decode"
        ),
    }
    if not tools["ffprobe_ok"]:
        raise ProtocolError("ffprobe is required even for --check-only")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def prepare_full(args) -> dict:
    if args.fps <= 0 or args.playback_rate <= 0 or args.workers < 1:
        raise ProtocolError("fps, playback-rate and workers must be positive")
    tools = tool_report()
    if not tools["ffprobe_ok"]:
        raise ProtocolError("ffprobe is required")
    hashes = validate_input_hashes(args.cc_json, args.baseline)
    events = load_events(args.cc_json, args.videos_root)
    raw = load_cc_records(args.cc_json)
    baseline = load_baseline_rows(args.baseline)
    align_events_and_baseline(events, baseline, cc_hash=hashes["cc_json_sha256"])
    classes = {("%s_%s" % (row["video_id"], row["event_id"])): row.get("class", "")
               for row in raw}
    out = Path(args.out_dir).resolve()
    if out.exists() and not getattr(args, "resume", False):
        raise ProtocolError("%s exists; pass --resume or use a new out-dir" % out)
    out.mkdir(parents=True, exist_ok=True)
    frames_root = out / "frames"
    frames_root.mkdir(exist_ok=True)
    (out / "subsets").mkdir(exist_ok=True)

    prepared_rows = [event_manifest_row(prepared_from_event(event)) for event in events]
    atomic_write_jsonl(out / "events.jsonl", prepared_rows)

    grouped = {}
    for event, row in zip(events, prepared_rows):
        grouped.setdefault(event.video_path, []).append({
            "key": event.key,
            "video_id": event.video_id,
            "begin": event.begin,
            "end": event.end,
        })

    payloads = [
        (video_path, rows, str(frames_root), args.fps, args.playback_rate)
        for video_path, rows in grouped.items()
    ]
    audits = []
    arrivals = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_prepare_one_video, payload) for payload in payloads]
        for i, future in enumerate(as_completed(futures), start=1):
            audit, rows = future.result()
            audits.append(audit)
            arrivals.extend(rows)
            print("%d/%d %s %d frames" % (
                i, len(payloads), audit["video_id"], audit["extracted_unique_frames"]
            ), flush=True)
    audits.sort(key=lambda row: str(row["video_id"]))
    arrivals.sort(key=lambda row: (row["video_id"], row["sample_time"]))
    atomic_write_jsonl(out / "source_audit.jsonl", audits)
    atomic_write_jsonl(out / "frame_manifest.jsonl", arrivals)
    videos, manifest_hash = load_manifest(out / "frame_manifest.jsonl")
    if len(videos) != len(events):
        raise ProtocolError(
            "manifest videos %d != events %d" % (len(videos), len(events))
        )
    empty_events = [event.key for event in events if event.key not in videos]
    if empty_events:
        raise ProtocolError("events without frames: %s" % empty_events[:5])
    for event in events:
        frames = videos[event.key]
        if not frames:
            raise ProtocolError("event %s has no frames" % event.key)

    smoke = select_subset_keys(
        events, classes, name="smoke8", size=min(8, len(events)), seed=args.seed
    )
    dev = select_subset_keys(
        events, classes, name="dev100", size=min(100, len(events)), seed=args.seed
    )
    full = [event.key for event in events]
    for name, keys in (("smoke8", smoke), ("dev100", dev), ("full1702", full)):
        (out / "subsets" / ("%s.txt" % name)).write_text(
            "\n".join(keys) + "\n", encoding="utf-8"
        )

    start_shifts = [row["max_start_shift"] for row in audits]
    config = {
        "schema": SCHEMA_VERSION,
        "sample_rule_version": SAMPLE_RULE_VERSION,
        "cc_json": str(Path(args.cc_json).resolve()),
        "videos_root": str(Path(args.videos_root).resolve()),
        "baseline": str(Path(args.baseline).resolve()),
        "fps": args.fps,
        "playback_rate": args.playback_rate,
        "seed": args.seed,
        "workers": args.workers,
        "n_events": len(events),
        "n_videos": len(grouped),
        "n_frame_rows": len(arrivals),
        "n_unique_jpegs": sum(row["extracted_unique_frames"] for row in audits),
        "manifest_hash": manifest_hash,
        "events_sha256": sha256_file(out / "events.jsonl"),
        "max_start_shift": max(start_shifts) if start_shifts else 0.0,
        "input_hashes": hashes,
        "frozen_cc_json_sha256": CC_JSON_SHA256,
        "frozen_baseline_sha256": BASELINE_SHA256,
        "tools": tools,
        "script_sha256": sha256_file(__file__),
        "note": (
            "grid starts at t0=min(PTS>=begin); max_start_shift is reported and "
            "is usually sub-frame. Annotation seconds are PTS, not int(fps)."
        ),
    }
    atomic_write_json(out / "run_config.json", config)
    print(json.dumps({k: config[k] for k in (
        "n_events", "n_videos", "n_frame_rows", "n_unique_jpegs",
        "manifest_hash", "max_start_shift"
    )}, indent=2), flush=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc-json", required=True)
    parser.add_argument("--videos-root", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--playback-rate", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        check_only(args)
        return
    if not args.out_dir:
        parser.error("--out-dir is required unless --check-only")
    prepare_full(args)


if __name__ == "__main__":
    main()
