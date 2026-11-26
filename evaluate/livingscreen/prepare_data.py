"""Prepare downloaded LivingScreen media and audit every released task.

Only videos referenced by data/*.json are extracted. Archives and existing files
are preserved; a different existing file is an error. No dataset substitution.
Run with the LivingScreen environment (Playwright, Flask, cv2) and ffprobe on PATH.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import unquote
import zipfile


TASK_FILES = {
    "L1": "gui_action.json",
    "L2": "cross_source_understanding.json",
    "L3": "close_end_application.json",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def copy_member(stream, target, expected_size):
    """Consume the entire member (including ZIP CRC), then publish atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".extract-", delete=False) as out:
        tmp = Path(out.name)
        try:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                out.write(block)
                h.update(block)
                size += len(block)
            out.close()
            if size != expected_size:
                raise ValueError("Incomplete archive member: {}".format(target))
            if target.exists() or target.is_symlink():
                if not target.is_file() or digest(target) != h.hexdigest():
                    raise FileExistsError("Refusing to overwrite different file: {}".format(target))
            else:
                # link() fails if a concurrent writer created the destination.
                os.link(str(tmp), str(target))
            return {"path": str(target), "bytes": size, "sha256": h.hexdigest()}
        finally:
            tmp.unlink(missing_ok=True)


def ensure_link(link, source):
    if link.exists() or link.is_symlink():
        if link.resolve() != source.resolve():
            if not (link.is_file() and source.is_file() and digest(link) == digest(source)):
                raise FileExistsError("Unexpected existing path: {}".format(link))
        return
    link.symlink_to(os.path.relpath(source, link.parent), target_is_directory=source.is_dir())


def extract_required(data, refs):
    extracted, archives = [], []
    fake = data / "FakeSV" / "videos.zip"
    wanted = {"videos/{}.mp4".format(v.split("/", 1)[1]) for v in refs if v.startswith("FakeSV/")}
    with zipfile.ZipFile(fake) as z:
        missing = wanted - set(z.namelist())
        if missing:
            raise ValueError("FakeSV archive missing: {}".format(sorted(missing)))
        for i, name in enumerate(sorted(wanted), 1):
            info = z.getinfo(name)
            with z.open(info) as stream:
                extracted.append(copy_member(stream, data / "FakeSV" / name, info.file_size))
            if i % 100 == 0:
                print("FakeSV: {}/{} extracted and CRC checked".format(i, len(wanted)), flush=True)
        archives.append({"path": str(fake), "bytes": fake.stat().st_size,
                         "mtime_ns": fake.stat().st_mtime_ns, "members_selected": len(wanted),
                         "integrity": "selected ZIP members fully read; CRC checked"})

    safety = data / "Video-SafetyBench" / "video.tar.gz"
    wanted = {"video/{}.mp4".format(v.split("/", 1)[1]) for v in refs if v.startswith("Video-SafetyBench/")}
    found = set()
    print("Scanning Video-SafetyBench gzip archive to EOF", flush=True)
    with tarfile.open(safety, "r|gz") as archive:
        for member in archive:
            name = str(PurePosixPath(member.name))
            if name in wanted:
                if not member.isfile():
                    raise ValueError("Expected a regular video file: {}".format(name))
                with archive.extractfile(member) as stream:
                    extracted.append(copy_member(stream, data / "Video-SafetyBench" / name, member.size))
                found.add(name)
                print("Video-SafetyBench: {}/{} extracted".format(len(found), len(wanted)), flush=True)
    if found != wanted:
        raise ValueError("Video-SafetyBench archive missing: {}".format(sorted(wanted - found)))
    archives.append({"path": str(safety), "bytes": safety.stat().st_size,
                     "mtime_ns": safety.stat().st_mtime_ns, "members_selected": len(found),
                     "integrity": "tar stream read; selected member sizes and SHA256 recorded"})
    return {"archives": archives, "extracted": extracted}


def media_path(data, ref):
    dataset, name = ref.split("/", 1)
    if dataset == "FakeSV":
        return data / dataset / "videos" / (name + ".mp4")
    if dataset == "LiveBot":
        for candidate in (name, html.unescape(name)):
            p = data / dataset / "videos" / (candidate + ".mp4")
            if p.is_file():
                return p
        return data / dataset / "videos" / (name + ".mp4")
    if dataset == "Video-SafetyBench":
        return data / dataset / (name + ".mp4")
    raise ValueError("Unknown dataset: " + dataset)


def probe_video(item):
    ref, path = item
    row = {"reference": ref, "path": str(path), "exists": path.is_file()}
    if not row["exists"]:
        row.update(ok=False, error="missing video")
        return row
    row["bytes"] = path.stat().st_size
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,duration:format=duration",
            "-of", "json", str(path)], capture_output=True, text=True, timeout=60, check=True)
        meta = json.loads(result.stdout)
        stream = meta["streams"][0]
        duration = float(meta.get("format", {}).get("duration", stream.get("duration", 0)))
        row.update(codec=stream["codec_name"], width=stream["width"], height=stream["height"],
                   duration_s=duration, sha256=digest(path))
        row["ok"] = duration > 0 and row["width"] > 0 and row["height"] > 0
        if not row["ok"]:
            row["error"] = "non-positive duration or dimensions"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        row.update(ok=False, error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--livingscreen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extract", action="store_true", help="extract required media before auditing")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root, out = args.livingscreen.resolve(), args.out.resolve()
    data = root / "static" / "data"
    out.mkdir(parents=True, exist_ok=True)
    tasks = {tier: json.loads((root / "data" / name).read_text()) for tier, name in TASK_FILES.items()}
    refs = sorted({v for rows in tasks.values() for task in rows for v in task["video_feed"]})
    if args.extract:
        record = extract_required(data, refs)
        (out / "extraction.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    ensure_link(data / "FakeSV" / "data_complete.json", data / "FakeSV" / "dataset" / "data_complete.json")
    safety = data / "Video-SafetyBench"
    if (safety / "video").is_dir():
        for directory in sorted((safety / "video").iterdir()):
            if directory.is_dir():
                ensure_link(safety / directory.name, directory)
    if (data / "livebot").is_dir() and not (data / "LiveBot").exists():
        ensure_link(data / "LiveBot", data / "livebot")

    print("Probing {} unique task videos with ffprobe".format(len(refs)), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        media = list(pool.map(probe_video, [(v, media_path(data, v)) for v in refs]))
    by_ref = {row["reference"]: row for row in media}
    # Validate the real release loader and the exact URL-decoded Flask paths.
    os.chdir(root)
    sys.path.insert(0, str(root))
    from utils import feed2data
    task_rows, summaries = [], {}
    for tier, rows in tasks.items():
        ready = []
        for task in rows:
            missing = [v for v in task["video_feed"] if not by_ref[v]["ok"]]
            error = None
            if not missing:
                try:
                    feed = feed2data(task["video_feed"])
                    for video in feed:
                        if not (root / unquote(video["video_url"])).is_file():
                            raise FileNotFoundError(video["video_url"])
                except Exception as exc:
                    error = "{}: {}".format(type(exc).__name__, exc)
            ok = not missing and error is None
            task_rows.append({"tier": tier, "task_id": task["task_id"], "ready": ok,
                              "missing_or_invalid_videos": missing, "loader_error": error})
            if ok:
                ready.append(task)
        summaries[tier] = {"total": len(rows), "ready": len(ready), "blocked": len(rows) - len(ready)}
        (out / (Path(TASK_FILES[tier]).stem + "_ready.json")).write_text(
            json.dumps(ready, indent=2, ensure_ascii=False) + "\n")

    livebot_zip = data / "livebot" / "dataset.zip"
    livebot_inventory = []
    if livebot_zip.exists():
        with zipfile.ZipFile(livebot_zip) as z:
            livebot_inventory = [{"name": x.filename, "bytes": x.file_size} for x in z.infolist()]
    dataset_summary = {}
    for dataset in sorted({v.split("/", 1)[0] for v in refs}):
        own = [r for r in media if r["reference"].startswith(dataset + "/")]
        dataset_summary[dataset] = {"required": len(own), "ready": sum(r["ok"] for r in own)}
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "livingscreen": str(root),
        "benchmark_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "task_sha256": {name: digest(root / "data" / name) for name in TASK_FILES.values()},
        "loader_sha256": digest(root / "utils.py"), "metadata_sha256": digest(data / "FakeSV" / "data_complete.json"),
        "script_sha256": digest(Path(__file__).resolve()), "tiers": summaries, "datasets": dataset_summary,
        "codec_counts": dict(Counter(r.get("codec") for r in media if r["ok"])),
        "livebot_dataset_zip_members": livebot_inventory, "media": media, "tasks": task_rows,
        "limits": ["ffprobe validates container metadata, not full-stream decoding",
                   "ready means data and feed2data ready; no model evaluation",
                   "ready subsets preserve original tasks but exclude blocked tasks"],
    }
    (out / "data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    missing = [r for r in media if not r["ok"]]
    (out / "missing_videos.json").write_text(json.dumps(missing, indent=2, ensure_ascii=False) + "\n")
    (out / "missing_videos.txt").write_text("".join(r["reference"] + "\n" for r in missing))
    print(json.dumps({"tiers": summaries, "datasets": dataset_summary, "audit": str(out / "data_audit.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
