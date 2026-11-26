"""Shared driver helpers. Standard library only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .artifacts import (
    FAILED_NAME,
    is_complete_event,
    require_resume_compatible,
)
from .protocol import (
    CCEvent,
    PreparedEvent,
    ProtocolError,
    load_prepared_events,
    read_event_ids,
    sha256_file,
    unknown_event_ids,
)


def _has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    return any(option in action.option_strings for action in parser._actions)


def add_common_generate_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    specs = (
        ("--events", {"required": True}),
        ("--frame-manifest", {"required": True}),
        ("--event-ids", {"required": True}),
        ("--out-dir", {"required": True}),
        ("--shard-id", {"type": int, "default": 0}),
        ("--num-shards", {"type": int, "default": 1}),
        ("--resume", {"action": "store_true"}),
        ("--dry-run", {"action": "store_true"}),
    )
    for option, kwargs in specs:
        if _has_option(parser, option):
            continue
        parser.add_argument(option, **kwargs)
    return parser


def load_assigned_events(events_path, event_ids_path, shard_id, num_shards
                         ) -> List[PreparedEvent]:
    if num_shards < 1 or shard_id < 0 or shard_id >= num_shards:
        raise ProtocolError("invalid shard_id/num_shards")
    prepared = load_prepared_events(events_path)
    keys = read_event_ids(event_ids_path)
    unknown = unknown_event_ids(keys, [item.event for item in prepared])
    if unknown:
        raise ProtocolError("event-ids not in events manifest: %s" % unknown[:5])
    by_key = {item.key: item for item in prepared}
    selected = [by_key[key] for key in keys]
    return [
        item for item in selected
        if item.index % num_shards == shard_id
    ]


def event_dir(out_dir, key: str) -> Path:
    return Path(out_dir) / "events" / key


def skip_complete(out_dir, item: PreparedEvent, run_hash: str) -> bool:
    return is_complete_event(event_dir(out_dir, item.key), expected_run_hash=run_hash,
                             event=item.event)


def git_identity(repo: Path) -> Dict[str, Any]:
    def _run(args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(repo)] + args, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = _run(["status", "--porcelain"])
    return {
        "head": _run(["rev-parse", "HEAD"]),
        "dirty": bool(status) if status is not None else None,
        "status_preview": (status.splitlines()[:20] if status else []),
    }


def file_sha256_map(root: Path, relpaths: Sequence[str]) -> Dict[str, str]:
    out = {}
    for rel in relpaths:
        path = root / rel
        out[rel] = sha256_file(path)
    return out


def gpu_identity() -> Dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        gpus = [line.strip() for line in text.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        gpus = []
    return {"cuda_visible_devices": visible, "nvidia_smi": gpus}


def env_versions(python_bin: Optional[str] = None) -> Dict[str, Any]:
    import sys
    import platform

    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "requested_bin": python_bin,
    }


def write_run_config_or_resume(out_dir, record: Dict[str, Any], *, resume: bool) -> Dict[str, Any]:
    out = Path(out_dir)
    path = out / "run_config.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if not resume:
            raise ProtocolError("%s already exists; pass --resume or use a new out-dir" % path)
        require_resume_compatible(existing, record)
        return existing
    if resume and not path.exists():
        # First shard/process may create it; allow write.
        pass
    out.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return record


def load_jsonl(path) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
