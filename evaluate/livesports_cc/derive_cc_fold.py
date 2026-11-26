#!/usr/bin/env python3
"""Revise fold views (R010/R020/R030) of a CC temporal run; no model, no judge.

Each event's raw fires and their temporal evidence come from the T run's trace.
The fold is the historical whole-caption criterion in revise; the
folded transcript joins the final text of each delivered line. Raw fires stay
in the parent run, and cost is inherited from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import (
    PREDICTION_NAME, STATS_NAME, TRACE_NAME, atomic_write_json, atomic_write_jsonl,
    is_complete_event)
from evaluate.livesports_cc.protocol import (
    ProtocolError, join_captions, prediction_row, sha256_file, sha256_json)
from evaluate.livesports_cc.runutil import event_dir, load_assigned_events
from evaluate.vllm_eval.derive_revise import derive_rows


FOLD_SOURCE = (
    "inference/revise.py",
    "evaluate/vllm_eval/derive_revise.py",
    "evaluate/livesports_cc/derive_cc_fold.py",
)


def fold_event_pred(record, ratio):
    """(folded transcript, derived record) for one event's temporal record."""
    derived = derive_rows([record], ratio, "final")[0]
    return join_captions([line["caption"] for line in derived["lines"]]), derived


def derive_run(run_dir, events, event_ids, ratio, out_dir):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if config["decode_params"].get("vllm_spec_decode") != "temporal":
        raise SystemExit("fold needs a temporal parent run: %s" % run_dir)
    run_hash = config["semantic_run_hash"]
    rows, stats = [], []
    for item in load_assigned_events(events, event_ids, 0, 1):
        dest = event_dir(run_dir, item.key)
        if not is_complete_event(dest, expected_run_hash=run_hash, event=item.event):
            raise SystemExit("parent event incomplete: %s" % item.key)
        record = json.loads((dest / TRACE_NAME).read_text(encoding="utf-8"))["record"]
        raw = json.loads((dest / PREDICTION_NAME).read_text(encoding="utf-8"))["pred"]
        if join_captions([fire["caption"] for fire in record["fires"]]) != raw:
            raise ProtocolError("trace fires do not reproduce the parent pred: %s" % item.key)
        text, derived = fold_event_pred(record, ratio)
        if item.event.preasr_text and item.event.preasr_text in text:
            raise ProtocolError("folded prediction leaked preasr on %s" % item.key)
        rows.append(prediction_row(item.event, text))
        parent = json.loads((dest / STATS_NAME).read_text(encoding="utf-8"))
        stats.append(dict(
            event_key=item.key, index=item.index,
            n_fires=len(record["fires"]), n_delivered=len(derived["lines"]),
            n_revisions=sum(line["n_revisions"] for line in derived["lines"]),
            n_words=len(text.split()), empty_pred=text == "",
            frames=parent.get("frames"),
            executor_service_seconds=parent.get("executor_service_seconds")))
    summary = dict(
        schema="livesports_cc_fold_v1", ratio=ratio, timestamp="final",
        source_run=str(run_dir.resolve()), source_semantic_run_hash=run_hash,
        derivation_source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in FOLD_SOURCE},
        n_events=len(rows),
        n_revised_events=sum(1 for row in stats if row["n_revisions"]),
        predictions_sha256=sha256_json(rows), cost="inherited_from_parent")
    done = out_dir / "derivation.json"
    if done.exists():
        if json.loads(done.read_text(encoding="utf-8")) != summary:
            raise SystemExit("refusing to overwrite a different fold view: %s" % out_dir)
        return summary
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(out_dir / "predictions.jsonl", rows)
    atomic_write_jsonl(out_dir / "fold_stats.jsonl", stats)
    atomic_write_json(done, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--event-ids", required=True)
    parser.add_argument("--ratio", type=float, required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    summary = derive_run(args.run_dir, args.events, args.event_ids, args.ratio, args.out_dir)
    print(json.dumps({k: summary[k] for k in ("ratio", "n_events", "n_revised_events")}))


if __name__ == "__main__":
    main()
