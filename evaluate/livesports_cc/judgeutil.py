"""Judge aggregation and campaign provenance. Standard library only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from .protocol import ProtocolError, sha256_file, sha256_json


def aggregate_win_rate(rows: Sequence[Mapping[str, Any]], model_id: str) -> Dict[str, Any]:
    n = len(rows)
    wins = sum(
        (row.get("ab_winner") == model_id) + (row.get("ba_winner") == model_id)
        for row in rows
    )
    ties = sum(
        (row.get("ab_winner") == "tie") + (row.get("ba_winner") == "tie")
        for row in rows
    )
    consistent = sum(
        1 for row in rows
        if row.get("ab_winner") != "tie" and row.get("ab_winner") == row.get("ba_winner")
    )
    return {
        "model_id": model_id,
        "events_scored": n,
        "judge_calls": 2 * n,
        "wins": wins,
        "ties": ties,
        "swap_consistent": consistent,
        "win_rate": (wins / (2 * n) * 100.0) if n else None,
        "swap_consistent_rate": (consistent / n * 100.0) if n else None,
    }


def interleave_tasks(event_keys: Sequence[str], arm_ids: Sequence[str],
                     done: Mapping[str, Iterable[str]]) -> List[Dict[str, str]]:
    done_sets = {arm: set(keys) for arm, keys in done.items()}
    tasks = []
    for key in event_keys:
        for arm in arm_ids:
            if key not in done_sets.get(arm, set()):
                tasks.append({"arm_id": arm, "event_key": key})
    return tasks


def provenance_payload(campaign: Mapping[str, Any], arm_id: str, pred_path: str,
                       judge_code_sha256: str) -> Dict[str, Any]:
    arm = campaign["arms"][arm_id]
    return {
        "schema": "livesports_cc_judge_provenance_v1",
        "session_id": campaign["session_id"],
        "judge_model": campaign["judge_model"],
        "reasoning_effort": campaign.get("reasoning_effort"),
        "endpoint": campaign.get("base_url"),
        "model_id": arm_id,
        "prediction_path": str(Path(pred_path).resolve()),
        "prediction_sha256": sha256_file(pred_path),
        "gt_sha256": campaign["cc_json_sha256"],
        "baseline_sha256": campaign["baseline_sha256"],
        "judge_code_sha256": judge_code_sha256,
        "campaign_sha256": campaign.get("campaign_sha256"),
    }


def require_provenance(path, expected: Mapping[str, Any]) -> None:
    path = Path(path)
    if not path.is_file():
        raise ProtocolError("missing judge provenance: %s" % path)
    actual = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "session_id", "judge_model", "reasoning_effort", "endpoint", "model_id",
        "prediction_sha256", "gt_sha256", "baseline_sha256", "judge_code_sha256",
    ):
        if actual.get(key) != expected.get(key):
            raise ProtocolError(
                "judge provenance mismatch on %s: %s %r != %r"
                % (path, key, actual.get(key), expected.get(key))
            )


def refuse_cache_without_provenance(judgements_path, provenance_path) -> None:
    if Path(judgements_path).is_file() and not Path(provenance_path).is_file():
        raise ProtocolError(
            "refusing judgements without provenance: %s" % judgements_path
        )
