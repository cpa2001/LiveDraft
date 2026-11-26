"""LiveSports-3K-CC event, prompt, hash and prediction contracts.

Pure Python / standard library. No model, GPU, image decoder, or judge.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


SCHEMA_VERSION = "livesports_cc_v1"
PROMPT_VERSION = "upstream_livecc_instruct_v1"
INSTRUCTED_PROMPT_VERSION = "task_instruction_cc_context_v1"
SAMPLE_RULE_VERSION = "cc_pts_grid_v1"

OFFICIAL_CC_JSON_SHA256 = "7e8421bc8994cac20d230c41449b26fc81dd659ff7d9719f6d08b5d6f74916e0"
OFFICIAL_BASELINE_SHA256 = "d0060c8838a83778e7bf0ecf6ebc192c4481830901dd2c3243deccbdea66dac4"
CC_JSON_SHA256 = OFFICIAL_CC_JSON_SHA256
BASELINE_SHA256 = OFFICIAL_BASELINE_SHA256
OFFICIAL_N = 1702

REQUIRED_CC_FIELDS = (
    "video_id",
    "event_id",
    "video",
    "begin",
    "end",
    "event_title",
    "preasr_text",
)
FORBIDDEN_GENERATION_FIELDS = frozenset({
    "event_asr",
    "event_asr_text",
    "baseline",
    "baseline_pred",
    "gt",
    "gt_asr",
    "pred",
})
PREDICTION_FIELDS = ("video_id", "event_id", "begin", "end", "pred")
MANIFEST_EVENT_FIELDS = (
    "index",
    "key",
    "video_id",
    "event_id",
    "video_path",
    "begin",
    "end",
    "event_title",
    "preasr_text",
    "prompt",
    "prompt_sha256",
    "rendered_prompt",
    "rendered_prompt_sha256",
)


class ProtocolError(ValueError):
    """A CC protocol / coverage failure."""


@dataclass(frozen=True)
class CCEvent:
    index: int
    key: str
    video_id: Any
    event_id: Any
    video_path: str
    begin: float
    end: float
    event_title: Any
    preasr_text: Any


@dataclass(frozen=True)
class PreparedEvent:
    event: CCEvent
    prompt: str
    prompt_sha256: str
    rendered_prompt: str
    rendered_prompt_sha256: str

    @property
    def key(self) -> str:
        return self.event.key

    @property
    def index(self) -> int:
        return self.event.index


def event_key(video_id, event_id) -> str:
    return "%s_%s" % (video_id, event_id)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(canonical_json(obj))


def canonical_json(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


CC_PREAMBLE = (
    "You are an expert video commentator providing real-time, insightful, "
    "and engaging commentary on visual content.\n"
)


def build_cc_prompt(title, preasr, preamble=CC_PREAMBLE) -> str:
    text = preamble
    if title:
        text += 'This is a video titled "%s".\n' % title
    if preasr:
        text += "Here is previous commentary of the video:\n\n%s\n\n" % preasr
        text += "Please continue to comment the video."
    return text


def render_prompt(prompt: str) -> str:
    return prompt if prompt.endswith("\n") else prompt + "\n"


def build_instructed_cc_prompt(instruction, title, preasr) -> str:
    """A system's own task instruction in place of the commentator preamble.

    Title, preasr and the continue line are kept as in the CC prompt, so the
    information boundary is unchanged; only the instruction is the system's.
    """
    return build_cc_prompt(title, preasr, preamble=render_prompt(instruction))


def prompt_for_event(prepared: "PreparedEvent", instruction=None) -> Tuple[str, str]:
    """(prompt, rendered) for one event; None keeps the frozen CC protocol prompt."""
    if instruction is None:
        return prepared.prompt, prepared.rendered_prompt
    event = prepared.event
    prompt = build_instructed_cc_prompt(instruction, event.event_title, event.preasr_text)
    return prompt, render_prompt(prompt)


def join_captions(texts: Sequence[Any]) -> str:
    parts = []
    for text in texts:
        if text is None:
            continue
        piece = str(text).strip()
        if piece:
            parts.append(piece)
    return " ".join(parts)


def prediction_row(event: CCEvent, pred: str) -> Dict[str, Any]:
    return {
        "video_id": event.video_id,
        "event_id": event.event_id,
        "begin": event.begin,
        "end": event.end,
        "pred": pred if pred is not None else "",
    }


def pred_from_livestar_narration(narration) -> str:
    return join_captions([getattr(item, "text", item) for item in narration])


def pred_from_vllm_off(record: Mapping[str, Any]) -> str:
    fires = record.get("fires") or []
    texts = [row.get("caption") for row in fires]
    if not texts and record.get("source_result"):
        texts = [row[1] for row in record["source_result"]]
    return join_captions(texts)


def pred_from_vllm_wm(record: Mapping[str, Any]) -> str:
    leftover = record.get("leftover_b") or []
    if leftover:
        raise ProtocolError("WM leftover_b is not empty: %r" % (leftover,))
    utterances = record.get("utterances") or []
    return join_captions([row.get("text") for row in utterances])


def _require_fields(record: Mapping[str, Any], fields: Sequence[str], where: str) -> None:
    missing = [name for name in fields if name not in record]
    if missing:
        raise ProtocolError("%s missing fields: %s" % (where, ", ".join(missing)))


def resolve_video_path(videos_root: str, video_field: str) -> str:
    if not isinstance(video_field, str) or not video_field or video_field.endswith("/"):
        raise ProtocolError("invalid video field: %r" % (video_field,))
    root = Path(videos_root).resolve()
    candidate = Path(video_field)
    if candidate.is_absolute():
        path = candidate.resolve()
    else:
        path = (root / video_field).resolve()
    root_s = str(root)
    path_s = str(path)
    if path_s != root_s and not path_s.startswith(root_s + os.sep):
        raise ProtocolError("video path escapes videos root: %s" % path_s)
    if not path.is_file():
        raise ProtocolError("missing video file: %s" % path_s)
    return path_s


def load_cc_records(cc_json) -> List[dict]:
    with open(cc_json, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not data:
        raise ProtocolError("%s is not a nonempty event list" % cc_json)
    return data


def load_events(cc_json, videos_root) -> List[CCEvent]:
    records = load_cc_records(cc_json)
    events = []
    tuple_keys = set()
    string_keys = set()
    for index, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise ProtocolError("event %d is not an object" % index)
        _require_fields(raw, REQUIRED_CC_FIELDS, "event %d" % index)
        video_id = raw["video_id"]
        event_id = raw["event_id"]
        tkey = (video_id, event_id)
        skey = event_key(video_id, event_id)
        if tkey in tuple_keys:
            raise ProtocolError("duplicate (video_id, event_id): %r" % (tkey,))
        if skey in string_keys:
            raise ProtocolError("duplicate string key: %s" % skey)
        tuple_keys.add(tkey)
        string_keys.add(skey)
        begin = float(raw["begin"])
        end = float(raw["end"])
        if not math.isfinite(begin) or not math.isfinite(end) or end <= begin:
            raise ProtocolError("invalid [begin, end) on %s" % skey)
        events.append(
            CCEvent(
                index=index,
                key=skey,
                video_id=video_id,
                event_id=event_id,
                video_path=resolve_video_path(videos_root, raw["video"]),
                begin=begin,
                end=end,
                event_title=raw["event_title"],
                preasr_text=raw["preasr_text"],
            )
        )
    return events


def prepared_from_event(event: CCEvent) -> PreparedEvent:
    prompt = build_cc_prompt(event.event_title, event.preasr_text)
    rendered = render_prompt(prompt)
    return PreparedEvent(
        event=event,
        prompt=prompt,
        prompt_sha256=sha256_text(prompt),
        rendered_prompt=rendered,
        rendered_prompt_sha256=sha256_text(rendered),
    )


def event_manifest_row(prepared: PreparedEvent) -> Dict[str, Any]:
    event = prepared.event
    row = {
        "index": event.index,
        "key": event.key,
        "video_id": event.video_id,
        "event_id": event.event_id,
        "video_path": event.video_path,
        "begin": event.begin,
        "end": event.end,
        "event_title": event.event_title,
        "preasr_text": event.preasr_text,
        "prompt": prepared.prompt,
        "prompt_sha256": prepared.prompt_sha256,
        "rendered_prompt": prepared.rendered_prompt,
        "rendered_prompt_sha256": prepared.rendered_prompt_sha256,
    }
    leaked = FORBIDDEN_GENERATION_FIELDS.intersection(row)
    if leaked:
        raise ProtocolError("generation manifest leaked GT fields: %s" % sorted(leaked))
    return row


def load_prepared_events(path) -> List[PreparedEvent]:
    events = []
    seen_index = set()
    seen_keys = set()
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            leaked = FORBIDDEN_GENERATION_FIELDS.intersection(row)
            if leaked:
                raise ProtocolError(
                    "%s:%d leaked GT fields: %s" % (path, lineno, sorted(leaked))
                )
            _require_fields(row, MANIFEST_EVENT_FIELDS, "%s:%d" % (path, lineno))
            event = CCEvent(
                index=int(row["index"]),
                key=row["key"],
                video_id=row["video_id"],
                event_id=row["event_id"],
                video_path=row["video_path"],
                begin=float(row["begin"]),
                end=float(row["end"]),
                event_title=row["event_title"],
                preasr_text=row["preasr_text"],
            )
            expected = event_key(event.video_id, event.event_id)
            if event.key != expected:
                raise ProtocolError("%s:%d key mismatch %s vs %s" % (
                    path, lineno, event.key, expected))
            if event.index in seen_index:
                raise ProtocolError("duplicate prepared index %d" % event.index)
            if event.key in seen_keys:
                raise ProtocolError("duplicate prepared key %s" % event.key)
            seen_index.add(event.index)
            seen_keys.add(event.key)
            prompt = row["prompt"]
            rendered = row["rendered_prompt"]
            if sha256_text(prompt) != row["prompt_sha256"]:
                raise ProtocolError("%s:%d prompt hash mismatch" % (path, lineno))
            if sha256_text(rendered) != row["rendered_prompt_sha256"]:
                raise ProtocolError("%s:%d rendered prompt hash mismatch" % (path, lineno))
            if rendered != render_prompt(prompt):
                raise ProtocolError("%s:%d rendered_prompt is not the protocol render" % (
                    path, lineno))
            events.append(
                PreparedEvent(
                    event=event,
                    prompt=prompt,
                    prompt_sha256=row["prompt_sha256"],
                    rendered_prompt=rendered,
                    rendered_prompt_sha256=row["rendered_prompt_sha256"],
                )
            )
    events.sort(key=lambda item: item.index)
    return events


def load_baseline_rows(path) -> Dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            _require_fields(row, ("video_id", "event_id", "pred"), "%s:%d" % (path, lineno))
            key = event_key(row["video_id"], row["event_id"])
            if key in rows:
                raise ProtocolError("duplicate baseline key %s" % key)
            rows[key] = row
    return rows


def validate_input_hashes(cc_json, baseline, *, expected_cc=None,
                          expected_baseline=None) -> Dict[str, str]:
    if expected_cc is None:
        expected_cc = CC_JSON_SHA256
    if expected_baseline is None:
        expected_baseline = BASELINE_SHA256
    cc_hash = sha256_file(cc_json)
    base_hash = sha256_file(baseline)
    if cc_hash != expected_cc:
        raise ProtocolError(
            "LiveSports-3K-CC.json hash %s != frozen %s" % (cc_hash, expected_cc)
        )
    if base_hash != expected_baseline:
        raise ProtocolError(
            "GPT-4o.jsonl hash %s != frozen %s" % (base_hash, expected_baseline)
        )
    return {"cc_json_sha256": cc_hash, "baseline_sha256": base_hash}


def align_events_and_baseline(events: Sequence[CCEvent], baseline: Mapping[str, Any],
                              *, cc_hash: Optional[str] = None) -> None:
    event_keys = [event.key for event in events]
    if set(event_keys) != set(baseline):
        missing = sorted(set(baseline) - set(event_keys))
        extra = sorted(set(event_keys) - set(baseline))
        raise ProtocolError(
            "event/baseline key mismatch missing=%d extra=%d first_missing=%s first_extra=%s"
            % (len(missing), len(extra), missing[:3], extra[:3])
        )
    if cc_hash == OFFICIAL_CC_JSON_SHA256 and (
            len(event_keys) != OFFICIAL_N or len(baseline) != OFFICIAL_N):
        raise ProtocolError("expected %d official events, got %d" % (OFFICIAL_N, len(event_keys)))


def validate_prediction_row(row: Mapping[str, Any], event: Optional[CCEvent] = None) -> None:
    if set(row) != set(PREDICTION_FIELDS):
        raise ProtocolError(
            "prediction fields %s != %s" % (sorted(row), list(PREDICTION_FIELDS))
        )
    if not isinstance(row["pred"], str):
        raise ProtocolError("pred must be a string, got %s" % type(row["pred"]).__name__)
    if event is None:
        return
    if row["video_id"] != event.video_id or type(row["video_id"]) is not type(event.video_id):
        raise ProtocolError("video_id type/value mismatch on %s" % event.key)
    if row["event_id"] != event.event_id or type(row["event_id"]) is not type(event.event_id):
        raise ProtocolError("event_id type/value mismatch on %s" % event.key)
    if float(row["begin"]) != float(event.begin) or float(row["end"]) != float(event.end):
        raise ProtocolError("begin/end mismatch on %s" % event.key)


def read_event_ids(path) -> List[str]:
    keys = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            key = line.strip()
            if not key or key.startswith("#"):
                continue
            if key in seen:
                raise ProtocolError("duplicate event id %s in %s" % (key, path))
            seen.add(key)
            keys.append(key)
    return keys


def unknown_event_ids(keys: Sequence[str], events: Sequence[CCEvent]) -> List[str]:
    known = {event.key for event in events}
    return [key for key in keys if key not in known]


def collapse_duplicate_pts(pts: Sequence[float], source_indices: Optional[Sequence[int]] = None
                           ) -> Tuple[List[float], List[int], List[int]]:
    """Keep the first frame at each timestamp. Backward PTS still fails.

    Some source files repeat the final PTS once. That is duplicate evidence,
    not an annotation-offset guess. A backward jump remains fatal.
    """
    if not pts:
        raise ProtocolError("empty PTS list")
    if any(not math.isfinite(value) for value in pts):
        raise ProtocolError("non-finite PTS")
    if source_indices is None:
        source_indices = list(range(len(pts)))
    if len(source_indices) != len(pts):
        raise ProtocolError("PTS/source index length mismatch")
    kept_pts = []
    kept_idx = []
    dropped = []
    for index, value in zip(source_indices, pts):
        if kept_pts and value < kept_pts[-1]:
            raise ProtocolError(
                "backward PTS at source %s: %s < %s" % (index, value, kept_pts[-1])
            )
        if kept_pts and value == kept_pts[-1]:
            dropped.append(int(index))
            continue
        kept_pts.append(float(value))
        kept_idx.append(int(index))
    if not kept_pts:
        raise ProtocolError("no PTS remained after collapsing duplicates")
    return kept_pts, kept_idx, dropped


def select_event_samples(pts: Sequence[float], begin: float, end: float, fps: float,
                         source_indices: Optional[Sequence[int]] = None
                         ) -> Tuple[float, List[Tuple[float, int, float]]]:
    """Return (t0, [(sample_time, source_index, pts), ...]) for one event window."""
    if fps <= 0 or not math.isfinite(fps):
        raise ProtocolError("fps must be a positive finite number")
    pts, source_indices, _dropped = collapse_duplicate_pts(pts, source_indices)
    in_window = [value for value in pts if begin <= value < end]
    if not in_window:
        raise ProtocolError("no in-window PTS for [%s, %s)" % (begin, end))
    candidates = [value for value in pts if value >= begin]
    t0 = candidates[0]
    if t0 >= end:
        raise ProtocolError("t0=%s is not < end=%s" % (t0, end))
    selected = []
    previous = None
    index = 0
    while True:
        sample = t0 + index / fps
        if sample >= end:
            break
        source_index = bisect_right(pts, sample) - 1
        if source_index < 0:
            raise ProtocolError("no causal PTS at sample %s" % sample)
        evidence = pts[source_index]
        if evidence > sample:
            raise ProtocolError("future PTS %s at sample %s" % (evidence, sample))
        if not (begin <= evidence < end):
            raise ProtocolError(
                "evidence PTS %s outside [%s, %s)" % (evidence, begin, end)
            )
        if previous == source_index:
            raise ProtocolError("duplicate evidence at sample %s" % sample)
        selected.append((sample, source_indices[source_index], evidence))
        previous = source_index
        index += 1
    if not selected:
        raise ProtocolError("sampling produced no frames in [%s, %s)" % (begin, end))
    return t0, selected


def source_end_seconds(stream: Mapping[str, Any], info: Mapping[str, Any],
                       pts: Sequence[float], start: float) -> float:
    if stream.get("duration") not in (None, "N/A", ""):
        return float(stream.get("start_time", start)) + float(stream["duration"])
    fmt = (info.get("format") or {}).get("duration")
    if fmt not in (None, "N/A", ""):
        return float(fmt)
    if pts:
        return float(pts[-1])
    raise ProtocolError("source lacks stream, format, and PTS duration")


def video_covers_end(pts: Sequence[float], stream_end: float, end: float,
                     fps: float = 1.0) -> None:
    """Fail when the source is short by at least one sample period.

    A few milliseconds of annotation/container mismatch is not a missing tail
    and must not drop the event. A gap >= 1/fps would omit a scheduled sample.
    """
    if fps <= 0:
        raise ProtocolError("fps must be positive")
    slack = 1.0 / float(fps)
    last = float(pts[-1])
    if last + 1e-9 >= end:
        return
    if (end - last) < slack and (end - float(stream_end)) < slack:
        return
    if last + 1e-6 < end and float(stream_end) + 1e-6 < end:
        raise ProtocolError(
            "video does not cover annotated end: stream_end=%s last_pts=%s end=%s"
            % (stream_end, last, end)
        )


def verify_pts_annotation_mapping(pts: Sequence[float],
                                  windows: Sequence[Tuple[float, float]],
                                  *, origin_eps: float = 1e-3) -> str:
    """Treat annotation seconds as PTS. Refuse an unverified nonzero offset."""
    if not pts:
        raise ProtocolError("empty PTS list")
    origin = float(pts[0])
    if abs(origin) <= origin_eps:
        return "identity_zero_origin"
    for begin, end in windows:
        overlap = any(begin <= value < end for value in pts)
        if overlap:
            continue
        shifted_overlap = any((begin + origin) <= value < (end + origin) for value in pts)
        if shifted_overlap:
            raise ProtocolError(
                "nonzero PTS origin %s; annotation [%s, %s) only overlaps after "
                "an unverified +origin shift" % (origin, begin, end)
            )
        raise ProtocolError(
            "nonzero PTS origin %s; annotation [%s, %s) does not overlap PTS"
            % (origin, begin, end)
        )
    return "identity_nonzero_origin"


def pick_boundary_events(events: Sequence[CCEvent]) -> Dict[str, CCEvent]:
    shortest = min(events, key=lambda event: (event.end - event.begin, event.key))
    longest = max(events, key=lambda event: (event.end - event.begin, event.key))
    empty = [event for event in events if not event.preasr_text]
    ytb = [event for event in events if Path(event.video_path).name.startswith("ytb_")]
    non_int = [
        event for event in events
        if abs(event.begin - round(event.begin)) > 1e-9
    ]
    by_video: Dict[Any, List[CCEvent]] = {}
    for event in events:
        by_video.setdefault(event.video_id, []).append(event)
    multi = [group for group in by_video.values() if len(group) > 1]
    chosen = {
        "shortest": shortest,
        "longest": longest,
    }
    if empty:
        chosen["empty_preasr"] = sorted(empty, key=lambda event: event.key)[0]
    if ytb:
        chosen["ytb"] = sorted(ytb, key=lambda event: event.key)[0]
    if non_int:
        chosen["non_integer_begin"] = sorted(non_int, key=lambda event: event.key)[0]
    if multi:
        group = sorted(multi, key=lambda items: (items[0].video_id, items[0].key))[0]
        group = sorted(group, key=lambda event: event.key)
        chosen["multi_event_a"] = group[0]
        if len(group) > 1:
            chosen["multi_event_b"] = group[1]
    return chosen


def select_subset_keys(events: Sequence[CCEvent], raw_classes: Mapping[str, str],
                       *, name: str, size: int, seed: int = 42) -> List[str]:
    """Deterministic subset. ``raw_classes`` maps event key -> sport class."""
    if size < 1:
        raise ProtocolError("subset size must be positive")
    selected = []
    seen = set()

    def add(event: CCEvent) -> None:
        if event.key not in seen:
            seen.add(event.key)
            selected.append(event.key)

    for event in pick_boundary_events(events).values():
        add(event)
        if len(selected) >= size and name == "smoke8":
            break
    if name == "smoke8":
        for event in sorted(events, key=lambda item: item.key):
            if len(selected) >= size:
                break
            add(event)
        return selected[:size]
    classes: Dict[str, List[CCEvent]] = {}
    for event in events:
        classes.setdefault(raw_classes.get(event.key, ""), []).append(event)
    for sport in sorted(classes):
        members = sorted(classes[sport], key=lambda event: event.key)
        add(members[0])
    remaining = [event for event in events if event.key not in seen]
    remaining.sort(key=lambda event: (raw_classes.get(event.key, ""), event.key))
    # seed is part of the frozen algorithm; it only breaks residual ties.
    remaining.sort(key=lambda event: (raw_classes.get(event.key, ""), event.key))
    _ = seed
    for event in remaining:
        if len(selected) >= size:
            break
        add(event)
    if len(selected) < size:
        raise ProtocolError("could not fill subset %s to %d" % (name, size))
    return selected[:size]


def asdict_event(event: CCEvent) -> Dict[str, Any]:
    return asdict(event)
