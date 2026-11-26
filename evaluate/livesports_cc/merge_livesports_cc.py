#!/usr/bin/env python3
"""Merge completed per-event products into predictions.jsonl by original index."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import atomic_write_jsonl, collect_predictions
from evaluate.livesports_cc.protocol import load_prepared_events, read_event_ids, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True)
    parser.add_argument("--event-ids", required=True)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    prepared = load_prepared_events(args.events)
    events = [item.event for item in prepared]
    keys = read_event_ids(args.event_ids)
    run_dir = Path(args.run_dir)
    run_hash = None
    cfg = run_dir / "run_config.json"
    if cfg.is_file():
        import json
        run_hash = json.loads(cfg.read_text(encoding="utf-8")).get("semantic_run_hash")
    rows = collect_predictions(run_dir, events, keys, expected_run_hash=run_hash)
    out = run_dir / "predictions.jsonl"
    atomic_write_jsonl(out, rows)
    print("wrote %s (%d rows, sha256=%s)" % (out, len(rows), sha256_file(out)))


if __name__ == "__main__":
    main()
