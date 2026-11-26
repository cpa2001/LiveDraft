"""Atomic per-event products, DONE hashes, and resume compatibility."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence

from .protocol import (
    ProtocolError,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    validate_prediction_row,
)


DONE_NAME = "DONE.json"
PREDICTION_NAME = "prediction.json"
STATS_NAME = "stats.json"
TRACE_NAME = "trace.json"
FAILED_NAME = "FAILED.json"
ARTIFACT_FILES = (PREDICTION_NAME, STATS_NAME, TRACE_NAME)


def atomic_write_bytes(path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path, obj) -> None:
    payload = json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_bytes(path, payload.encode("utf-8"))


def atomic_write_jsonl(path, rows: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    atomic_write_bytes(path, payload.encode("utf-8"))


def compute_semantic_run_hash(fields: Mapping[str, Any]) -> str:
    return sha256_json(dict(fields))


def compatibility_error(existing: Mapping[str, Any], incoming: Mapping[str, Any],
                        keys: Sequence[str]) -> Optional[str]:
    mismatches = []
    for key in keys:
        if existing.get(key) != incoming.get(key):
            mismatches.append(key)
    if not mismatches:
        return None
    return "resume compatibility failed on: %s" % ", ".join(mismatches)


def _hash_file_if_exists(path: Path) -> str:
    return sha256_file(path)


def write_atomic_event(event_dir, files: Mapping[str, Any], done: Mapping[str, Any],
                       *, event=None) -> Dict[str, Any]:
    """Write prediction/stats/trace, verify, then atomically publish DONE last."""
    event_dir = Path(event_dir)
    parent = event_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=event_dir.name + ".", dir=str(parent)))
    try:
        hashes = {}
        for name, payload in files.items():
            target = staging / name
            if isinstance(payload, (bytes, bytearray)):
                atomic_write_bytes(target, bytes(payload))
            else:
                atomic_write_json(target, payload)
            hashes[name] = sha256_file(target)
        pred = files.get(PREDICTION_NAME)
        if pred is not None and not isinstance(pred, (bytes, bytearray)):
            validate_prediction_row(pred, event)
        done_row = dict(done)
        done_row["artifact_sha256"] = hashes
        if "event_key" not in done_row and event is not None:
            done_row["event_key"] = event.key
        atomic_write_json(staging / DONE_NAME, done_row)
        verify_event_dir(staging, expected_run_hash=done_row.get("run_hash"), event=event)
        if event_dir.exists():
            if load_valid_done(event_dir, expected_run_hash=done_row.get("run_hash"), event=event):
                raise ProtocolError("refusing to overwrite complete event dir %s" % event_dir)
            _rmtree(event_dir)
        os.replace(str(staging), str(event_dir))
        return done_row
    except Exception:
        _rmtree(staging)
        raise


def write_failed_event(event_dir, payload: Mapping[str, Any]) -> None:
    event_dir = Path(event_dir)
    event_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(event_dir / FAILED_NAME, dict(payload))


def _rmtree(path: Path) -> None:
    if not path.exists():
        return
    if path.is_file():
        path.unlink()
        return
    for child in path.iterdir():
        _rmtree(child)
    path.rmdir()


def verify_event_dir(event_dir, *, expected_run_hash=None, event=None) -> Dict[str, Any]:
    event_dir = Path(event_dir)
    done_path = event_dir / DONE_NAME
    if not done_path.is_file():
        raise ProtocolError("missing %s in %s" % (DONE_NAME, event_dir))
    done = json.loads(done_path.read_text(encoding="utf-8"))
    hashes = done.get("artifact_sha256") or {}
    if not hashes:
        raise ProtocolError("DONE without artifact hashes: %s" % event_dir)
    for name, expected in hashes.items():
        path = event_dir / name
        if not path.is_file():
            raise ProtocolError("DONE names missing artifact %s in %s" % (name, event_dir))
        actual = sha256_file(path)
        if actual != expected:
            raise ProtocolError(
                "artifact hash mismatch for %s in %s: %s != %s"
                % (name, event_dir, actual, expected)
            )
    extra = [
        child.name for child in event_dir.iterdir()
        if child.is_file() and child.name not in hashes and child.name != DONE_NAME
        and child.name != FAILED_NAME
    ]
    if PREDICTION_NAME not in hashes:
        raise ProtocolError("DONE omitted prediction.json in %s" % event_dir)
    pred = json.loads((event_dir / PREDICTION_NAME).read_text(encoding="utf-8"))
    validate_prediction_row(pred, event)
    if expected_run_hash is not None and done.get("run_hash") != expected_run_hash:
        raise ProtocolError(
            "DONE run_hash %s != expected %s in %s"
            % (done.get("run_hash"), expected_run_hash, event_dir)
        )
    if extra:
        # Extra files are allowed only if they are not claimed as the product set.
        pass
    return done


def load_valid_done(event_dir, *, expected_run_hash=None, event=None
                    ) -> Optional[Dict[str, Any]]:
    event_dir = Path(event_dir)
    if not event_dir.is_dir() or not (event_dir / DONE_NAME).is_file():
        return None
    try:
        return verify_event_dir(
            event_dir, expected_run_hash=expected_run_hash, event=event
        )
    except (ProtocolError, OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def is_complete_event(event_dir, *, expected_run_hash=None, event=None) -> bool:
    return load_valid_done(
        event_dir, expected_run_hash=expected_run_hash, event=event
    ) is not None


def list_complete_events(run_dir, *, expected_run_hash=None) -> Dict[str, Dict[str, Any]]:
    root = Path(run_dir) / "events"
    found = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        done = load_valid_done(child, expected_run_hash=expected_run_hash)
        if done is not None:
            found[child.name] = done
    return found


def collect_predictions(run_dir, events, event_ids, *, expected_run_hash=None):
    """Return prediction rows in original index order. Require exactly one product."""
    wanted = list(event_ids)
    by_key = {event.key: event for event in events}
    unknown = [key for key in wanted if key not in by_key]
    if unknown:
        raise ProtocolError("unknown event ids: %s" % unknown[:5])
    complete = list_complete_events(run_dir, expected_run_hash=expected_run_hash)
    missing = [key for key in wanted if key not in complete]
    extra = sorted(set(complete) - set(wanted))
    if missing:
        raise ProtocolError("incomplete events: %d (first %s)" % (len(missing), missing[:5]))
    if extra:
        raise ProtocolError("run dir has extra completed keys: %s" % extra[:5])
    rows = []
    for key in sorted(wanted, key=lambda item: by_key[item].index):
        pred = json.loads(
            (Path(run_dir) / "events" / key / PREDICTION_NAME).read_text(encoding="utf-8")
        )
        validate_prediction_row(pred, by_key[key])
        rows.append(pred)
    return rows


RESUME_SEMANTIC_KEYS = (
    "schema_version",
    "prompt_version",
    "sample_rule_version",
    "semantic_run_hash",
    "backend",
    "model_identity",
    "source_sha256",
    "events_sha256",
    "frame_manifest_sha256",
    "event_ids_sha256",
    "decode_params",
    "wm_params",
    "clock_params",
)


def require_resume_compatible(existing: Mapping[str, Any], incoming: Mapping[str, Any]) -> None:
    error = compatibility_error(existing, incoming, RESUME_SEMANTIC_KEYS)
    if error:
        raise ProtocolError(error + "; start a new out-dir")
    for key in ("shard_id", "num_shards"):
        if existing.get(key) != incoming.get(key):
            raise ProtocolError(
                "resume shard placement %s=%s != %s; start a new out-dir"
                % (key, existing.get(key), incoming.get(key))
            )
