#!/usr/bin/env python3
"""Strict LiveSports-3K-CC prediction validation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import atomic_write_json
from evaluate.common.paths import resolve_recorded, verification_output
from evaluate.livesports_cc.protocol import (
    PREDICTION_FIELDS,
    ProtocolError,
    event_key,
    load_baseline_rows,
    load_prepared_events,
    sha256_file,
    validate_prediction_row,
)


def load_pred_rows(path):
    rows = []
    seen = set()
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if set(row) != set(PREDICTION_FIELDS):
                raise ProtocolError("%s:%d fields %s" % (path, lineno, sorted(row)))
            key = event_key(row["video_id"], row["event_id"])
            if key in seen:
                raise ProtocolError("duplicate prediction key %s" % key)
            seen.add(key)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--out", type=Path, help="Check report; defaults to artifacts/evaluation/verification/")
    args = parser.parse_args()
    args.events = resolve_recorded(args.events)
    args.baseline = resolve_recorded(args.baseline)
    args.pred = resolve_recorded(args.pred)
    prepared = load_prepared_events(args.events)
    events = {item.key: item.event for item in prepared}
    baseline = load_baseline_rows(args.baseline)
    rows = load_pred_rows(args.pred)
    pred_keys = [event_key(row["video_id"], row["event_id"]) for row in rows]
    empty = 0
    for row in rows:
        key = event_key(row["video_id"], row["event_id"])
        if key not in events:
            raise ProtocolError("prediction for unknown key %s" % key)
        validate_prediction_row(row, events[key])
        if row["pred"] == "":
            empty += 1
    extra = sorted(set(pred_keys) - set(events))
    missing = sorted(set(events) - set(pred_keys))
    if extra:
        raise ProtocolError("extra prediction keys: %s" % extra[:5])
    report = {
        "pred": str(Path(args.pred).resolve()),
        "pred_sha256": sha256_file(args.pred),
        "n_pred": len(rows),
        "n_events": len(events),
        "n_baseline": len(baseline),
        "n_empty": empty,
        "empty_rate": empty / len(rows) if rows else None,
        "missing": missing[:20],
        "n_missing": len(missing),
        "ok": True,
        "require_full": bool(args.require_full),
        "full_coverage": not missing and len(rows) == len(baseline) == len(events),
    }
    if args.require_full:
        if missing or len(rows) != len(baseline) or set(pred_keys) != set(baseline):
            raise ProtocolError(
                "require-full failed: n=%d missing=%d baseline_mismatch=%s"
                % (len(rows), len(missing), set(pred_keys) != set(baseline))
            )
    check_id = "coverage-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = args.out or verification_output(args.pred, check_id)
    atomic_write_json(out, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print("validation report: %s" % out, file=sys.stderr)


if __name__ == "__main__":
    main()
