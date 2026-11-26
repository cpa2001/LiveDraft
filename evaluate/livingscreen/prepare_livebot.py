"""Extract required LiveBot videos from a split ZIP and remux to MP4 losslessly.

Requires existing unzip, bsdtar and ffmpeg executables. Raw archives are preserved.
Use a fresh --out directory; it retains original FLVs and extraction provenance.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import tempfile

from evaluate.livingscreen.prepare_data import TASK_FILES, digest, ensure_link


def zip_parts(archive):
    with archive.open("rb") as stream:
        stream.seek(max(0, archive.stat().st_size - 65557))
        tail = stream.read()
    offset = tail.rfind(b"PK\x05\x06")
    if offset < 0:
        raise ValueError("ZIP end-of-directory record is missing")
    end = struct.unpack_from("<4s4H2LH", tail, offset)
    if offset + 22 + end[-1] != len(tail):
        raise ValueError("Unexpected ZIP footer or incomplete download")
    parts = [archive.with_suffix(".z{:02d}".format(i + 1)) for i in range(end[1])] + [archive]
    for part in parts:
        if not part.is_file() or not part.stat().st_size:
            raise FileNotFoundError("Missing/empty ZIP volume: {}".format(part))
    return parts


def select_members(archive, refs):
    names = subprocess.check_output(["unzip", "-Z", "-1", str(archive)], text=True).splitlines()
    videos = {}
    for name in names:
        path = PurePosixPath(name)
        if path.suffix.lower() in {".flv", ".mp4"}:
            videos.setdefault(str(path.with_suffix("")), []).append(name)
    selected = []
    for ref in refs:
        stem = "videos/" + ref.split("/", 1)[1]
        matches = sorted({m for candidate in (stem, html.unescape(stem)) for m in videos.get(candidate, [])})
        if len(matches) != 1:
            raise ValueError("Expected exactly one original video for {}: {}".format(ref, matches))
        path = PurePosixPath(matches[0])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != "videos":
            raise ValueError("Unsafe archive path: {}".format(path))
        selected.append({"reference": ref, "archive_member": matches[0]})
    return selected, len(names)


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=index,codec_type,codec_name,width,height,duration:format=duration",
        "-of", "json", str(path)], text=True, timeout=60))


def stream_hashes(path):
    # -c copy hashes the demuxed compressed packets, without decoding/re-encoding.
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
        "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
        "-f", "streamhash", "-hash", "sha256", "-"], text=True, timeout=300).splitlines()


def remux(row, raw, dataset):
    source = raw / row["archive_member"]
    target = dataset / Path(row["archive_member"]).with_suffix(".mp4")
    before = probe(source)
    video = next(s for s in before["streams"] if s["codec_type"] == "video")
    if video["codec_name"] != "h264":
        raise ValueError("Browser codec needs separate handling: {} ({})".format(source, video["codec_name"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".remux-", suffix=".mp4")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source),
                   "-map", "0:v:0", "-map", "0:a?", "-c", "copy", "-movflags", "+faststart", str(tmp)]
        subprocess.run(command, check=True, capture_output=True, timeout=300)
        after = probe(tmp)
        raw_hashes, mp4_hashes = stream_hashes(source), stream_hashes(tmp)
        if not raw_hashes or raw_hashes != mp4_hashes:
            raise ValueError("Compressed video/audio changed during remux: {}".format(source))
        source_duration = float(before["format"]["duration"])
        output_duration = float(after["format"]["duration"])
        if source_duration <= 0 or output_duration <= 0 or abs(output_duration - source_duration) > 0.25:
            raise ValueError("Unexpected duration change: {} -> {} ({})".format(source_duration, output_duration, source))
        output_sha = digest(tmp)
        if target.exists() or target.is_symlink():
            if not target.is_file() or digest(target) != output_sha:
                raise FileExistsError("Refusing to replace different video: {}".format(target))
        else:
            os.link(str(tmp), str(target))
        return dict(row, source=str(source), target=str(target),
                    source_bytes=source.stat().st_size, source_sha256=digest(source),
                    target_bytes=target.stat().st_size, target_sha256=output_sha,
                    source_probe=before, target_probe=after,
                    compressed_stream_sha256=raw_hashes, compressed_streams_identical=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="final .zip volume beside .z01, .z02, ...")
    parser.add_argument("--livingscreen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bsdtar", default=shutil.which("bsdtar"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.bsdtar or args.workers < 1:
        parser.error("bsdtar must be available and --workers must be positive")
    archive, root, out = args.archive.resolve(), args.livingscreen.resolve(), args.out.resolve()
    parts = zip_parts(archive)
    tasks = [t for name in TASK_FILES.values() for t in json.loads((root / "data" / name).read_text())]
    refs = sorted({v for t in tasks for v in t["video_feed"] if v.startswith("LiveBot/")})
    selected, member_count = select_members(archive, refs)
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    raw.mkdir()
    stat_before = {str(p): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in parts}
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "parts": stat_before,
              "archive_members": member_count, "selected": selected, "script_sha256": digest(Path(__file__)),
              "tools": {tool: subprocess.check_output([tool, flag], text=True).splitlines()[0]
                        for tool, flag in [(args.bsdtar, "--version"), ("ffmpeg", "-version")]}}
    (out / "selection.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    # bsdtar -T uses glob patterns; escape metacharacters in original Chinese titles.
    patterns = out / "members.txt"
    patterns.write_text("".join("".join("\\" + c if c in "*?[]\\" else c
                                       for c in r["archive_member"]) + "\n" for r in selected))
    print("Extracting {} videos from {} ZIP volumes ({} archive entries)".format(
        len(selected), len(parts), member_count), flush=True)
    with (out / "extraction.log").open("w") as log:
        cat = subprocess.Popen(["cat", "--"] + [str(p) for p in parts], stdout=subprocess.PIPE, stderr=log)
        try:
            result = subprocess.run([args.bsdtar, "--no-same-owner", "-xvf", "-", "-C", str(raw), "-T", str(patterns)],
                                    stdin=cat.stdout, stdout=log, stderr=log)
        finally:
            cat.stdout.close()
            cat_status = cat.wait()
    if result.returncode or cat_status:
        raise RuntimeError("Split ZIP extraction failed; see {}".format(out / "extraction.log"))
    for path in parts:
        assert stat_before[str(path)] == {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    data = root / "static" / "data"
    ensure_link(data / "LiveBot", data / "livebot")
    dataset = data / "livebot"
    print("Remuxing FLV to MP4 and comparing every compressed video/audio stream", flush=True)
    completed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda item: remux(item, raw, dataset), selected):
            completed.append(row)
            (out / "remux.json").write_text(json.dumps(completed, indent=2, ensure_ascii=False) + "\n")
            print("Verified {}/{}: {}".format(len(completed), len(selected), row["reference"]), flush=True)
    print(json.dumps({"prepared": len(completed), "compressed_streams_identical": True,
                      "raw_bytes": sum(r["source_bytes"] for r in completed),
                      "mp4_bytes": sum(r["target_bytes"] for r in completed), "out": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
