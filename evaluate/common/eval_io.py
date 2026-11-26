"""Crash-safe JSONL, resume, sample, and frame helpers for OmniStar evaluation.

These functions preserve the network-filesystem retry and fsync semantics of the
original base harness.  In particular, any resumed per-frame trace keeps records
only for videos whose final online result was already committed.
"""

import json
import os
import time


def _retry(fn, tries=8, delay=5.0, what=""):
    """The project lives on a network FS that intermittently returns ENOSPC/EIO.
    Retry instead of losing a multi-hour run."""
    last = None
    for attempt in range(tries):
        try:
            return fn()
        except OSError as e:
            last = e
            print(f"[retry {attempt+1}/{tries}] {what}: {e}", flush=True)
            time.sleep(delay)
    raise last


def append_jsonl(path, obj):
    def _w():
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    _retry(_w, what=f"append {path}")


def write_run_config(out_dir, backend, extra=None):
    """Write ``run_config.json`` recording backend settings and resolved memory knobs.

    Called after the first video's frames are loaded so dynamic visual token
    counts (e.g., Qwen3-VL) are populated and failed startups leave no stale
    config file.
    """
    record = dict(backend.run_config())
    record.update(extra or {})
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as fout:
        json.dump(record, fout, indent=2, sort_keys=True)
        fout.write("\n")


def frame_to_timestamp(frame_idx):
    minutes, seconds = divmod(int(frame_idx), 60)
    return f"{minutes:02}:{seconds:02}"


def transcript_record(video_id, utterances, fires, timestamp="start"):
    """The per-video output row: a stable `result` plus the raw fire stream.

    `result` stays a list of [timestamp, caption] pairs because score_rng.py and
    eval_infer_result.py destructure 2-tuples; everything new lives beside it.
    `fires` is every delivered event (birth / commit / revise); `result` and
    `utterances` are the lines left after each revise replaced its line.
    """
    import online_transcript  # inference/ is on sys.path in the drivers

    return {
        "video_id": video_id,
        "result": [
            [frame_to_timestamp(t), text]
            for t, text in online_transcript.to_result(utterances, timestamp)
        ],
        "utterances": online_transcript.as_dicts(utterances),
        "fires": [
            {"t": f.t, "text": f.text, "kind": f.kind}
            for f in fires
        ],
    }


def resolve_frame_path(path, frames_root):
    """`data/video_frames/<vid>/<vid>_0000.jpg` -> <frames_root>/video_frames/..."""
    if path.startswith("data/"):
        path = path[len("data/"):]
    return path


def read_samples(eval_file, limit=None, video_ids=None):
    samples = []
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    if video_ids is not None:
        want = set(video_ids)
        samples = [s for s in samples
                   if os.path.basename(os.path.dirname(s["image"][0])) in want]
        missing = want - {os.path.basename(os.path.dirname(s["image"][0])) for s in samples}
        if missing:
            # A subset silently shrinking would make two arms run on different
            # videos while both still look like "the 40-video subset".
            raise SystemExit("--video-ids lists %d id(s) absent from %s: %s"
                             % (len(missing), eval_file, ", ".join(sorted(missing))))
    return samples[:limit] if limit else samples


def read_video_ids(path):
    if path is None:
        return None
    ids = [ln.strip() for ln in open(path, encoding="utf-8")]
    return [i for i in ids if i and not i.startswith("#")]


def done_video_ids(out_path):
    if not os.path.exists(out_path):
        return set()
    seen = set()
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                seen.add(json.loads(line)["video_id"])
            except Exception:
                continue
    return seen


def _prune_dump_to_seen(dump_path, seen):
    """Drop per-frame trace rows for videos not in `seen` under ``--resume``.

    online_eval_result.jsonl gets one line per video, written only once that
    video finishes; rise_dump.jsonl is appended per step throughout. A video
    interrupted mid-run is therefore absent from `seen` -- so it's about to be
    reprocessed from i=0 -- but may already have partial rise/oracle records in
    the dump from the crashed attempt. Those are garbage (and this
    benchmark isn't reproducible across processes, so a redo can't even be
    trusted to overwrite them with matching values): prune before the redo
    appends, or the dump ends up with two conflicting record sets for the same
    (video_id, t, kind). Rewrite is temp-file-then-rename, so a crash mid-prune
    leaves the original dump intact rather than half-written.
    """
    if not os.path.exists(dump_path):
        return
    kept, dropped, malformed = [], 0, 0
    with open(dump_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                video_id = json.loads(line)["video_id"]
            except Exception:
                # A truncated final line is the ordinary result of a crash
                # mid-write (append_jsonl's fsync only guarantees *previous*
                # lines survive, not the one in flight) -- exactly the state
                # this function exists to recover from. Skip it rather than
                # letting it kill the resumed run before the loop even starts.
                malformed += 1
                continue
            if video_id in seen:
                kept.append(line)
            else:
                dropped += 1
    if dropped or malformed:
        tmp_path = dump_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            for line in kept:
                f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, dump_path)
    print(f"[resume] trace prune: dropped {dropped} stale record(s) "
          f"belonging to videos not yet complete, skipped {malformed} "
          f"unparseable line(s)", flush=True)
