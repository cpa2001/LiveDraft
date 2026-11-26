"""Derive Revise views from evidenced temporal fires; no model or judge."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from evaluate import REPO_ROOT
from revise import FireEvent, as_dicts, fold, temporal_evidence, to_result


def events_of(row):
    if "fires" not in row:
        raise ValueError("source has no raw fires")
    events = []
    for fire in row["fires"]:
        data = fire.get("revise_evidence")
        if data is None:
            raise ValueError("fire has no Revise verification provenance")
        evidence = data.get("evidence")
        if data["reason"] == "scored":
            if not evidence:
                raise ValueError("scored fire has no temporal evidence")
            recomputed = temporal_evidence(evidence["source_candidate_token_ids"],
                dict(token_ids=evidence["target_token_ids"],
                     finish_reason=evidence["finish_reason"],
                     speculative_decoding=evidence["native_block_metrics"]),
                evidence["max_tokens"])
            if recomputed != evidence or data["ratio"] != recomputed["target_match_fraction"]:
                raise ValueError("temporal token evidence and ratio disagree")
        elif evidence is not None:
            raise ValueError("non-scored fire must not carry evidence")
        events.append(FireEvent(fire["source_seconds"], fire["caption"],
                                data["reason"], data["ratio"]))
    return events


def derive_rows(rows, ratio, timestamp="start"):
    derived = []
    for row in rows:
        utterances = fold(events_of(row), ratio)
        out = copy.deepcopy(row)
        out.update(schema="livedraft_revise_v1", utterances=as_dicts(utterances),
            lines=[dict(source_seconds=u.t_start, final_source_seconds=u.t_final,
                        caption=u.text, n_revisions=u.n_revisions) for u in utterances],
            result=to_result(utterances, timestamp),
            revise_config=dict(ratio=ratio, timestamp=timestamp,
                evidence="vllm_temporal_target_prefix_v1", raw_fires_preserved=True),
            legacy_matcher_compatible=False)
        # source_result still describes every actual emission; result is the
        # separately labelled revised view. Temporal scorers must choose one.
        derived.append(out)
    return derived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--timestamp", choices=("start", "final"), default="start")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    src = args.run / "online_eval_result.jsonl"
    rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
    if not rows or len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("source must have nonempty unique video records")
    derived = derive_rows(rows, args.ratio, args.timestamp)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "online_eval_result.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in derived))
    config = dict(source_run=str(args.run.resolve()),
        source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        derivation_source_sha256={name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
            for name in ("inference/revise.py",
                         "evaluate/vllm_eval/derive_revise.py")},
        ratio=args.ratio, timestamp=args.timestamp, videos=len(rows),
        inference_reused=True, raw_cost_at_source=True)
    (args.out_dir / "derivation.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(dict(videos=len(rows), delivered=sum(len(r["result"]) for r in derived))))


if __name__ == "__main__":
    main()
