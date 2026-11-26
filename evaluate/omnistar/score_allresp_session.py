"""Judge matched complete response streams together: mini, exactly one pass.

Uses the repository's SemCor and SumFluen prompts on one whole-video GT/pred
pair. Source-time emission files are adapted without dropping any response.

Default input protocol keeps the integer-timestamp emission checks. Pass
``--input-protocol append-only`` to score commit deltas / archived utterances.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading

from evaluate.common import paths
from evaluate.omnistar.build_sumfluen_allresp_pairs import build, DEFAULT_GT
from evaluate.common.eval_infer_result import _load_ground_truth_segments
from evaluate.omnistar.score_semcor_sumfluen import (Judge, load_env, SEMCOR_PROMPT, SUMFLUEN_PROMPT,
                                    SEMCOR_DIMS, SUMFLUEN_DIMS)


_SHARD_DIR = re.compile(r"^(?:a|s)\d+$")
DEFAULT_WORKERS = 32


def arm_identity(path):
    """Sweep shards live at <arm>/a0 or <arm>/sN/a0; a0 is not the arm name."""
    path = Path(path)
    while _SHARD_DIR.fullmatch(path.name):
        parent = path.parent
        if parent == path or not parent.name:
            break
        path = parent
    return path.name


def unique_arm_identities(paths):
    names = [arm_identity(path) for path in paths]
    if len(set(names)) != len(names):
        raise ValueError("unique arm names required")
    return names


def rows(path):
    return [json.loads(line) for line in paths.resolve_recorded(path).read_text().splitlines() if line.strip()]


def latest_cache(path):
    latest = {}
    for row in rows(path):
        latest[row["key"]] = row
    return latest


def identities_from_members(members):
    identities = {}
    for arm, entries in members.items():
        seen = []
        used = set()
        for entry in entries:
            vid = entry["video_id"]
            if vid not in used:
                used.add(vid)
                seen.append(vid)
        identities[arm] = {vid: None for vid in seen}
    return identities


def write_session_summaries(out, tag, session, members, identities, results):
    summaries = {}
    for arm, entries in members.items():
        per_video = {v: {} for v in identities[arm]}
        for entry in entries:
            score = results[entry["key"]]["scores"]
            per_video[entry["video_id"]][entry["kind"]] = (
                sum(score.values()) / len(score) if score else None)
            per_video[entry["video_id"]][entry["kind"] + "_dims"] = score
        summary = dict(
            judge_model="gpt-5.4-mini",
            n_videos=len(per_video),
            n_failed_calls=sum(results[e["key"]]["scores"] is None for e in entries),
        )
        for kind, name in (("semcor", "SemCor"), ("sumfluen", "SumFluen")):
            values = [v[kind] for v in per_video.values()]
            summary[name] = sum(values) / len(values) if all(v is not None for v in values) else None
        save(out / arm / ("semcor_sumfluen_" + tag + ".json"),
             dict(summary=summary, per_video=[dict(video_id=k, **v) for k, v in per_video.items()]))
        summaries[arm] = summary
    report = dict(
        session,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        failed_unique=sum(r["scores"] is None for r in results.values()),
        arm_results=summaries,
        served_models=dict(Counter((r.get("served_by") or {}).get("model", "unknown")
                                   for r in results.values())),
    )
    save(out / "summary.json", report)
    return report


def fill_failed_session(out, env, workers=DEFAULT_WORKERS, retries=5, judge_factory=None):
    """Retry unique prompts whose first-pass scores are missing. Same session."""
    out = Path(out)
    session = json.loads((out / "judge_session.json").read_text())
    members = json.loads((out / "members.json").read_text())
    prompts = json.loads((out / "prompts.json").read_text())
    tag = session["tag"]
    cache_file = out / ("allresp_judge_cache_" + tag + ".jsonl")
    results = latest_cache(cache_file)
    missing = [key for key, row in results.items() if row.get("scores") is None]
    if not missing:
        report = write_session_summaries(
            out, tag, session, members, identities_from_members(members), results)
        return report, missing
    if judge_factory is None:
        load_env(env)
        if not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("judge credential missing")
        judge_factory = lambda: Judge("gpt-5.4-mini", retries=retries)
    local = threading.local()

    def run(key):
        if not hasattr(local, "judge"):
            local.judge = judge_factory()
        local.judge.last_served = None
        prompt = prompts[key]
        scores, raw = local.judge(prompt["prompt"], prompt["dims"])
        if scores is not None and any(not 0 <= value <= 10 for value in scores.values()):
            scores = None
        return dict(key=key, kind=prompt["kind"], model="gpt-5.4-mini", pass_index=1,
                    scores=scores, raw=raw, served_by=local.judge.last_served)

    filled = []
    with ThreadPoolExecutor(max_workers=workers) as pool, cache_file.open("a") as stream:
        futures = {pool.submit(run, key): key for key in missing}
        for future in as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(key=key, model="gpt-5.4-mini", pass_index=1,
                              scores=None, raw=type(exc).__name__)
            results[key] = result
            filled.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print("filled", len(filled), "/", len(missing), flush=True)
    session = dict(session, fill_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   fill_unique=len(missing))
    save(out / "judge_session.json", session)
    report = write_session_summaries(
        out, tag, session, members, identities_from_members(members), results)
    return report, missing


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(paths.resolve_recorded(path).read_bytes()).hexdigest()


def _read_arm_bundle(arm_dir):
    arm_dir = paths.resolve_recorded(arm_dir)
    config = json.loads((arm_dir / "run_config.json").read_text())
    records = rows(arm_dir / "online_eval_result.jsonl")
    selected = config["selected_videos"]
    if [record["video_id"] for record in records] != selected or not records:
        raise ValueError("incomplete or reordered video set")
    return config, records


def _gt_text(gt_path, video_id, cache=None):
    store = cache if cache is not None else {}
    if gt_path not in store:
        store[gt_path] = _load_ground_truth_segments(gt_path)
    segments = store[gt_path].get(video_id)
    if not segments:
        raise ValueError("ground truth did not cover every video")
    return " ".join(caption for _start, _end, caption in segments if caption)


def _wait_block(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": values[0],
        "max": values[-1],
        "mean": sum(values) / len(values),
    }


def _wait_distribution(utterances):
    hidden_wall = []
    hidden_arrival = []
    speak = []
    for utterance in utterances:
        first = utterance.get("first_commit_wall")
        last = utterance.get("finalized_wall")
        born_wall = utterance.get("born_wall")
        born_arrival = utterance.get("born_scheduled_arrival")
        if first is not None and born_wall is not None:
            hidden_wall.append(first - born_wall)
        if first is not None and born_arrival is not None:
            hidden_arrival.append(first - born_arrival)
        if first is not None and last is not None:
            speak.append(last - first)
    return {
        "n": len(speak),
        "hidden_wait_wall": _wait_block(hidden_wall),
        "birth_arrival_to_first_public": _wait_block(hidden_arrival),
        "speak_duration": _wait_block(speak),
    }


def _arm_stats(records, utterances, appends, fires):
    n_videos = len(records)
    n_visible = sum(1 for items in utterances.values() for row in items if row.get("text"))
    n_appends = sum(len(items) for items in appends.values())
    token_counts = []
    for items in appends.values():
        for row in items:
            ids = row.get("delta_ids")
            if ids:
                token_counts.append(len(ids))
    all_utterances = [row for items in utterances.values() for row in items]
    return {
        "utterances_per_video": (n_visible / n_videos) if n_videos else 0.0,
        "append_count": n_appends,
        "visible_tokens": sum(token_counts) if token_counts else None,
        "fire_count": sum(len(items) for items in fires.values()),
        "wait_distribution": _wait_distribution(all_utterances),
        "empty_output_videos": [
            record["video_id"] for record in records
            if not any((utt.get("text") or "") for utt in utterances[record["video_id"]])
        ],
    }


def _fire_identity(fires):
    return [(fire["frame_id"], fire["source_seconds"]) for fire in fires]


def _utterances_from_emissions(record):
    """One utterance per line. A record with ``lines`` (--revise-min-frac runs)
    lists the text left after each revise replaced its line; ``fires`` then
    still holds every delivered event, which Tim* reads."""
    utterances, appends = [], []
    rows = record["lines"] if "lines" in record else (record.get("fires") or [])
    for index, fire in enumerate(rows):
        text = fire.get("caption") or fire.get("text") or ""
        uid = "e%d" % index
        utterances.append({
            "utterance_id": uid,
            "text": text,
            "first_commit_source": fire.get("source_seconds"),
            "first_commit_wall": fire.get("wall"),
            "finalized_wall": fire.get("wall"),
            "finalize_reason": "emission",
        })
        if text:
            ids = list(fire.get("token_ids") or fire.get("delta_ids") or [])
            appends.append({
                "utterance_id": uid,
                "candidate_version": fire.get("candidate_version"),
                "frame_id": fire.get("frame_id"),
                "source_seconds": fire.get("source_seconds"),
                "commit_wall": fire.get("wall"),
                "delta_text": text,
                "delta_ids": ids,
                "committed_token_count": fire.get("committed_token_count", len(ids)),
                "reason": "emission",
            })
    return utterances, appends


def _validate_delta_chain(utterances, appends, leftover_b=None):
    seen = set()
    grouped = defaultdict(list)
    for row in appends:
        if not row.get("delta_text"):
            raise ValueError("empty delta recorded")
        grouped[row["utterance_id"]].append(row)
    for utterance in utterances:
        uid = utterance["utterance_id"]
        if uid in seen:
            raise ValueError("utterance finalized more than once")
        seen.add(uid)
        parts = grouped.get(uid, [])
        concat = "".join(part["delta_text"] for part in parts)
        if concat != (utterance.get("text") or ""):
            raise ValueError("final text differs from concat(deltas)")
        prev = 0
        for part in parts:
            ids = list(part.get("delta_ids") or [])
            committed = part.get("committed_token_count")
            if committed is None:
                prev += len(ids)
                continue
            if committed < prev:
                raise ValueError("committed token boundary went backwards")
            if ids and committed != prev + len(ids):
                raise ValueError("delta ids do not match committed boundary")
            prev = committed
    extra = set(grouped) - seen
    if extra:
        raise ValueError("deltas for unknown utterance_id")
    if leftover_b:
        raise ValueError("EOF left uncommitted hidden tokens")


def _whole_video_pair(video_id, gt_text, pred_text):
    return {"video_id": video_id, "gt_result_pair": [[gt_text, pred_text]]}


def _narrative(utterances):
    return " ".join(row["text"] for row in utterances if row.get("text"))


def load_append_only_pairs(arm_dir, gt_path=DEFAULT_GT):
    """Load one arm into whole-video GT/pred pairs. No OpenAI. No integer builder."""
    arm_dir = paths.resolve_recorded(arm_dir)
    config, records = _read_arm_bundle(arm_dir)
    deliveries_path = arm_dir / "delivered_wall.jsonl"
    deliveries = rows(deliveries_path) if deliveries_path.exists() else []
    gt_cache = {}
    pairs = []
    identity = {}
    fire_frame_ids = {}
    fires_by_video = {}
    utterances = {}
    appends = {}
    for record in records:
        vid = record["video_id"]
        fires = list(record.get("fires") or [])
        fires_by_video[vid] = fires
        identity[vid] = _fire_identity(fires)
        fire_frame_ids[vid] = [fire["frame_id"] for fire in fires]
        schema = record.get("schema")
        if schema == "append_only_utterances_v1":
            video_deltas = [
                row for row in deliveries
                if row.get("video_id", vid) == vid and row.get("delta_text")
            ]
            utts = list(record.get("utterances") or [])
            if "leftover_b" in record:
                leftover = record.get("leftover_b")
            else:
                leftover = None
            _validate_delta_chain(utts, video_deltas, leftover)
            utterances[vid] = utts
            appends[vid] = video_deltas
        else:
            utts, video_deltas = _utterances_from_emissions(record)
            utterances[vid] = utts
            appends[vid] = video_deltas
        pred = _narrative(utterances[vid])
        gt_text = _gt_text(gt_path, vid, gt_cache)
        pairs.append(_whole_video_pair(vid, gt_text, pred))
    return {
        "name": arm_identity(arm_dir),
        "config": config,
        "records": records,
        "pairs": pairs,
        "identity": identity,
        "fire_frame_ids": fire_frame_ids,
        "fires": fires_by_video,
        "utterances": utterances,
        "appends": appends,
        "stats": _arm_stats(records, utterances, appends, fires_by_video),
        "manifest_hash": config["manifest_hash"],
    }


def _adapt_legacy_records(records):
    adapted, identity = [], {}
    for record in records:
        if record.get("schema") == "append_only_utterances_v1" or "source_result" not in record:
            raise ValueError("integer source-time adapter only; do not round fractional timestamps")
        fires = record["fires"]
        if record["source_result"] != [[fire["source_seconds"], fire["caption"]] for fire in fires]:
            raise ValueError("source result differs from actual emitted captions")
        if not fires or any(not fire["caption"].strip() for fire in fires):
            raise ValueError("empty fire stream/caption")
        identity[record["video_id"]] = _fire_identity(fires)
        if any(float(fire["source_seconds"]) != int(fire["source_seconds"]) for fire in fires):
            raise ValueError("integer source-time adapter only; do not round fractional timestamps")
        adapted.append(dict(video_id=record["video_id"],
            result=[[str(int(fire["source_seconds"])), fire["caption"]] for fire in fires]))
    return adapted, identity


def load_legacy_arm(arm_dir, gt_path=DEFAULT_GT, arm_out=None):
    arm_dir = paths.resolve_recorded(arm_dir)
    config, records = _read_arm_bundle(arm_dir)
    adapted, identity = _adapt_legacy_records(records)
    if arm_out is not None:
        arm_out = Path(arm_out)
        arm_out.mkdir()
        pred_path = arm_out / "allresp_input.jsonl"
        pair_path = arm_out / "sumfluen_allresp_pairs.jsonl"
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory()
        pred_path = Path(cleanup.name) / "allresp_input.jsonl"
        pair_path = Path(cleanup.name) / "pairs.jsonl"
    try:
        pred_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in adapted))
        if build(str(pred_path), gt_path, str(pair_path)) != len(records):
            raise ValueError("ground truth did not cover every video")
        pairs = rows(pair_path)
        for source, pair in zip(records, pairs):
            if pair["video_id"] != source["video_id"] or len(pair["gt_result_pair"]) != 1:
                raise ValueError("all-response pairing changed video identity")
            if pair["gt_result_pair"][0][1] != " ".join(fire["caption"] for fire in source["fires"]):
                raise ValueError("all-response pairing dropped or reordered a caption")
    finally:
        if cleanup is not None:
            cleanup.cleanup()
    fire_frame_ids = {
        vid: [frame_id for frame_id, _t in identity[vid]] for vid in identity
    }
    utterances, appends, fires = {}, {}, {}
    for record in records:
        vid = record["video_id"]
        utts, deltas = _utterances_from_emissions(record)
        utterances[vid] = utts
        appends[vid] = deltas
        fires[vid] = list(record.get("fires") or [])
    return {
        "name": arm_identity(arm_dir),
        "config": config,
        "records": records,
        "pairs": pairs,
        "identity": identity,
        "fire_frame_ids": fire_frame_ids,
        "fires": fires,
        "utterances": utterances,
        "appends": appends,
        "stats": _arm_stats(records, utterances, appends, fires),
        "manifest_hash": config["manifest_hash"],
    }


def validate_legacy_session(loads):
    first = loads[0]
    if any(item["identity"] != first["identity"] for item in loads):
        raise ValueError("judge arms differ in frame-ID fires or source response times")
    if len({item["config"]["manifest_hash"] for item in loads}) != 1:
        raise ValueError("judge arms use different input manifests")
    return {"protocol": "legacy", "fires_differ": False}


def validate_append_only_session(loads):
    first = loads[0]
    selected = first["config"]["selected_videos"]
    for item in loads:
        if item["config"]["selected_videos"] != selected:
            raise ValueError("incomplete or reordered video set")
        if item["config"]["manifest_hash"] != first["config"]["manifest_hash"]:
            raise ValueError("judge arms use different input manifests")
    fires_differ = any(item["fire_frame_ids"] != first["fire_frame_ids"] for item in loads)
    replayed = [
        bool((item["config"].get("args") or {}).get("replay_fires")) for item in loads
    ]
    if all(replayed) and fires_differ:
        raise ValueError("fixed-fire probes require identical replay frame ids")
    return {
        "protocol": "append-only",
        "fires_differ": fires_differ,
        "manifest_hash": first["config"]["manifest_hash"],
        "selected_videos": selected,
    }


def prepare_arms(arm_dirs, gt_path, input_protocol=None, out_dir=None):
    arm_dirs = [Path(path) for path in arm_dirs]
    if input_protocol == "append-only":
        loads = [load_append_only_pairs(path, gt_path) for path in arm_dirs]
        meta = validate_append_only_session(loads)
        if out_dir is not None:
            out = Path(out_dir)
            for item in loads:
                arm_out = out / item["name"]
                arm_out.mkdir(exist_ok=True)
                pair_path = arm_out / "sumfluen_allresp_pairs.jsonl"
                pair_path.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in item["pairs"])
                )
        return loads, meta
    loads = []
    for path in arm_dirs:
        arm_out = Path(out_dir) / path.name if out_dir is not None else None
        loads.append(load_legacy_arm(path, gt_path, arm_out=arm_out))
    meta = validate_legacy_session(loads)
    return loads, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", nargs="*", type=Path)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--tag")
    p.add_argument("--gt", default=DEFAULT_GT)
    p.add_argument("--env", default=str(paths.JUDGE_ENV))
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--input-protocol", choices=("append-only",), default=None)
    p.add_argument("--fill-failed", type=Path,
                   help="retry missing unique prompts in an existing session directory")
    args = p.parse_args()
    if args.workers < 1:
        p.error("positive workers required")
    if args.fill_failed is not None:
        if args.arms or args.out_dir or args.tag:
            p.error("--fill-failed is a session directory; omit arms, --out-dir, and --tag")
        report, missing = fill_failed_session(args.fill_failed, args.env, workers=args.workers)
        print(json.dumps({"fill_unique": len(missing), "failed_unique": report["failed_unique"],
                          "arm_results": report["arm_results"]}, indent=2), flush=True)
        if report["failed_unique"]:
            raise SystemExit("missing/ambiguous scores retained without another pass")
        return
    if args.out_dir is None or not args.tag or not args.arms:
        p.error("arms, --out-dir, and --tag are required unless --fill-failed is set")
    try:
        unique_arm_identities(args.arms)
    except ValueError as exc:
        p.error(str(exc))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    loads, meta = prepare_arms(args.arms, args.gt, args.input_protocol, out_dir=out)
    inputs = {item["name"]: item["pairs"] for item in loads}
    identities = {item["name"]: item["identity"] for item in loads}
    configs = {item["name"]: item["config"] for item in loads}
    first = arm_identity(args.arms[0])
    prompts, members = {}, defaultdict(list)
    for arm, pairs in inputs.items():
        for pair in pairs:
            gt, pred = pair["gt_result_pair"][0]
            for kind, template, dims in (("semcor", SEMCOR_PROMPT, SEMCOR_DIMS),
                                         ("sumfluen", SUMFLUEN_PROMPT, SUMFLUEN_DIMS)):
                text = template.format(ground_truth=gt, model_response=pred)
                key = hashlib.sha256(json.dumps([kind, text]).encode()).hexdigest()
                prompts.setdefault(key, dict(kind=kind, prompt=text, dims=dims))
                members[arm].append(dict(video_id=pair["video_id"], kind=kind, key=key))
    load_env(args.env)
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("judge credential missing")
    import openai  # noqa: F401 -- fail before submitting a session if unavailable
    session = dict(schema="whole_video_allresp_quality_v1", model="gpt-5.4-mini", passes=1,
        tag=args.tag, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        arms=[arm_identity(a) for a in args.arms], source_paths=[str(a.resolve()) for a in args.arms],
        source_sha256={arm_identity(a): sha(a / "online_eval_result.jsonl") for a in args.arms},
        gt_sha256=sha(args.gt), script_sha256=sha(__file__),
        builder_sha256=sha(Path(__file__).with_name("build_sumfluen_allresp_pairs.py")),
        judge_source_sha256=sha(Path(__file__).with_name("score_semcor_sumfluen.py")),
        metrics=["SemCor (all resp.)", "SumFluen (all resp.)"],
        unique_prompts=len(prompts), occurrences=sum(map(len, members.values())),
        matched_videos=len(identities[first]),
        protocol="one whole-video GT/pred narrative pair per metric, all responses retained",
        aggregation="equal-video mean of the 3 SemCor or 5 SumFluen dimensions, scale 0-10",
        limitations=["single pass, no judging or inference-rerun band", "matched fixed-fire development sample"])
    if args.input_protocol == "append-only":
        session["input_protocol"] = "append-only"
        session["fires_differ"] = meta.get("fires_differ")
        session["per_arm"] = {item["name"]: item["stats"] for item in loads}
        session["integer_timestamp_builder"] = False
        session["limitations"] = [
            "single pass, no judging or inference-rerun band",
            "append-only commits; fires are diagnostics; empty-output videos retained",
        ]
    else:
        session["responses_per_arm"] = sum(map(len, identities[first].values()))
    save(out / "judge_session.json", session)
    save(out / "members.json", members)
    save(out / "prompts.json", prompts)
    local = threading.local()
    def run(key):
        if not hasattr(local, "judge"):
            local.judge = Judge("gpt-5.4-mini", retries=1)
        local.judge.last_served = None
        prompt = prompts[key]
        scores, raw = local.judge(prompt["prompt"], prompt["dims"])
        if scores is not None and any(not 0 <= value <= 10 for value in scores.values()):
            scores = None
        return dict(key=key, kind=prompt["kind"], model="gpt-5.4-mini", pass_index=1,
                    scores=scores, raw=raw, served_by=local.judge.last_served)
    keys = sorted(prompts)
    random.Random(0).shuffle(keys)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (out / ("allresp_judge_cache_" + args.tag + ".jsonl")).open("x") as stream:
        futures = {pool.submit(run, key): key for key in keys}
        for future in as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(key=key, model="gpt-5.4-mini", pass_index=1,
                              scores=None, raw=type(exc).__name__)
            results[key] = result
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print("judged", len(results), "/", len(keys), flush=True)
    report = write_session_summaries(out, args.tag, session, members, identities, results)
    print(json.dumps(report["arm_results"], indent=2), flush=True)
    if report["failed_unique"]:
        raise SystemExit("missing/ambiguous scores retained without another pass")


if __name__ == "__main__":
    main()
