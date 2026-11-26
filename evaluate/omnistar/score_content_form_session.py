"""Whole-video all-resp Content / Form session. New metrics, not SemCor / SumFluen."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import threading

from evaluate.common import paths
from evaluate.omnistar.build_sumfluen_allresp_pairs import DEFAULT_GT
from evaluate.omnistar.score_allresp_session import (
    DEFAULT_WORKERS,
    _gt_text,
    _whole_video_pair,
    arm_identity,
    identities_from_members,
    load_append_only_pairs,
    rows,
    save,
    sha,
    unique_arm_identities,
)
from evaluate.omnistar.score_semcor_sumfluen import (
    CONTENT_DIMS,
    CONTENT_PROMPT,
    FORM_DIMS,
    FORM_PROMPT,
    Judge,
    load_env,
)

LIVE_GT = paths.OMNISTAR_ROOT / "RNG_task_eval.txt"
DEFAULT_MODEL = "gpt-5.4-mini"
KINDS = (
    ("content", CONTENT_PROMPT, CONTENT_DIMS, "Content"),
    ("form", FORM_PROMPT, FORM_DIMS, "Form"),
)


def session_model(session):
    return session.get("model") or DEFAULT_MODEL


def load_result_pairs(arm_dir, gt_path):
    arm_dir = paths.resolve_recorded(arm_dir)
    records = rows(arm_dir / "online_eval_result.jsonl")
    if not records:
        raise ValueError("empty online_eval_result.jsonl in %s" % arm_dir)
    gt_cache = {}
    pairs = []
    identity = {}
    for record in records:
        vid = record["video_id"]
        pred = " ".join(caption for _t, caption in (record.get("result") or []) if caption)
        pairs.append(_whole_video_pair(vid, _gt_text(gt_path, vid, gt_cache), pred))
        identity[vid] = None
    return {
        "name": arm_identity(arm_dir),
        "pairs": pairs,
        "identity": identity,
        "config": {},
    }


def load_arm(arm_dir, gt_path):
    arm_dir = paths.resolve_recorded(arm_dir)
    first = rows(arm_dir / "online_eval_result.jsonl")[0]
    schema = first.get("schema")
    if schema in ("append_only_utterances_v1", "source_seconds_emissions_v1"):
        return load_append_only_pairs(arm_dir, gt_path)
    return load_result_pairs(arm_dir, gt_path)


def write_summaries(out, tag, session, members, identities, results):
    summaries = {}
    for arm, entries in members.items():
        per_video = {vid: {} for vid in identities[arm]}
        for entry in entries:
            score = results[entry["key"]]["scores"]
            kind = entry["kind"]
            per_video[entry["video_id"]][kind] = (
                sum(score.values()) / len(score) if score else None)
            per_video[entry["video_id"]][kind + "_dims"] = score
        summary = dict(
            judge_model=session_model(session),
            n_videos=len(per_video),
            n_failed_calls=sum(results[entry["key"]]["scores"] is None for entry in entries),
        )
        for kind, _tmpl, _dims, name in KINDS:
            values = [row[kind] for row in per_video.values()]
            summary[name] = (
                sum(values) / len(values) if values and all(value is not None for value in values)
                else None)
        (out / arm).mkdir(parents=True, exist_ok=True)
        save(out / arm / ("content_form_" + tag + ".json"),
             dict(summary=summary,
                  per_video=[dict(video_id=vid, **row) for vid, row in per_video.items()]))
        summaries[arm] = summary
    report = dict(
        session,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        failed_unique=sum(row["scores"] is None for row in results.values()),
        arm_results=summaries,
        served_models=dict(Counter((row.get("served_by") or {}).get("model", "unknown")
                                   for row in results.values())),
    )
    save(out / "summary.json", report)
    return report


def load_cache(path):
    latest = {}
    if not Path(path).is_file():
        return latest
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        latest[row["key"]] = row
    return latest


def judge_keys(keys, prompts, workers, cache_file, results, seeded, model=DEFAULT_MODEL):
    local = threading.local()

    def run(key):
        prompt = prompts[key]
        if prompt.get("empty"):
            return seeded[key]
        if not hasattr(local, "judge"):
            local.judge = Judge(model, retries=4)
        local.judge.last_served = None
        scores, raw = local.judge(prompt["prompt"], prompt["dims"])
        if scores is not None and any(not 0 <= value <= 10 for value in scores.values()):
            scores = None
        return dict(key=key, kind=prompt["kind"], model=model, pass_index=1,
                    scores=scores, raw=raw, served_by=local.judge.last_served)

    done0 = len(results) - len(seeded)
    total = done0 + len(keys)
    with ThreadPoolExecutor(max_workers=workers) as pool, cache_file.open("a") as stream:
        futures = {pool.submit(run, key): key for key in keys}
        for future in as_completed(futures):
            key = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(key=key, model=model, pass_index=1,
                              scores=None, raw=type(exc).__name__)
            results[key] = result
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print("judged", sum(1 for row in results.values() if row.get("scores") is not None),
                  "/", len(prompts), flush=True)
    return results


def resume_session(out, tag, env, workers):
    out = Path(out)
    session = json.loads((out / "judge_session.json").read_text())
    if session.get("tag") != tag:
        raise SystemExit("session tag %s != %s" % (session.get("tag"), tag))
    model = session_model(session)
    members = json.loads((out / "members.json").read_text())
    prompts = json.loads((out / "prompts.json").read_text())
    cache_file = out / ("allresp_judge_cache_" + tag + ".jsonl")
    results = load_cache(cache_file)
    empty_zeros = {kind: {dim: 0.0 for dim in dims} for kind, _t, dims, _n in KINDS}
    seeded = {}
    for key, prompt in prompts.items():
        if prompt.get("empty"):
            seeded[key] = results.get(key) or dict(
                key=key, kind=prompt["kind"], model=model, pass_index=1,
                scores=empty_zeros[prompt["kind"]], raw="empty-pred", served_by=None)
            results[key] = seeded[key]
    pending = [key for key, prompt in prompts.items()
               if not prompt.get("empty") and results.get(key, {}).get("scores") is None]
    cached_ok = sum(1 for key, prompt in prompts.items()
                    if not prompt.get("empty") and results.get(key, {}).get("scores") is not None)
    print("resume cached", cached_ok, "pending", len(pending),
          "workers", workers, flush=True)
    load_env(env)
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("judge credential missing")
    import openai  # noqa: F401
    session = dict(session,
                   resume_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   resume_workers=workers,
                   resume_pending=len(pending))
    save(out / "judge_session.json", session)
    if pending:
        random.Random(0).shuffle(pending)
        judge_keys(pending, prompts, workers, cache_file, results, seeded, model=model)
    report = write_summaries(
        out, tag, session, members, identities_from_members(members), results)
    print(json.dumps(report["arm_results"], indent=2), flush=True)
    if report["failed_unique"]:
        raise SystemExit("failed unique prompts: %d" % report["failed_unique"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="*", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--gt", default=str(LIVE_GT if LIVE_GT.is_file() else DEFAULT_GT))
    parser.add_argument("--env", default=str(paths.JUDGE_ENV))
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        if args.out_dir is None or not args.tag:
            parser.error("--resume needs --out-dir and --tag")
        resume_session(args.out_dir, args.tag, args.env, args.workers)
        return
    if args.out_dir is None or not args.tag or not args.arms:
        parser.error("arms, --out-dir, and --tag are required unless --resume is set")
    unique_arm_identities(args.arms)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    loads = [load_arm(path, args.gt) for path in args.arms]
    video_sets = [tuple(pair["video_id"] for pair in item["pairs"]) for item in loads]
    if not video_sets[0]:
        raise SystemExit("arms contain no videos")
    if any(vids != video_sets[0] for vids in video_sets):
        raise SystemExit("arms do not share the same video order")
    n_videos = len(video_sets[0])
    prompts, members = {}, defaultdict(list)
    empty_zeros = {kind: {dim: 0.0 for dim in dims} for kind, _t, dims, _n in KINDS}
    seeded = {}
    for item in loads:
        for pair in item["pairs"]:
            gt, pred = pair["gt_result_pair"][0]
            for kind, template, dims, _name in KINDS:
                if not (pred or "").strip():
                    key = "empty-%s" % kind
                    prompts.setdefault(key, dict(kind=kind, prompt="", dims=dims, empty=True))
                    seeded[key] = dict(key=key, kind=kind, model=args.model, pass_index=1,
                                       scores=empty_zeros[kind], raw="empty-pred", served_by=None)
                else:
                    text = template.format(ground_truth=gt, model_response=pred)
                    key = hashlib.sha256(json.dumps([kind, text]).encode()).hexdigest()
                    prompts.setdefault(key, dict(kind=kind, prompt=text, dims=dims))
                members[item["name"]].append(dict(video_id=pair["video_id"], kind=kind, key=key))
    load_env(args.env)
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("judge credential missing")
    import openai  # noqa: F401
    session = dict(
        schema="whole_video_allresp_content_form_v1",
        model=args.model,
        passes=1,
        tag=args.tag,
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        arms=[item["name"] for item in loads],
        source_paths=[str(path.resolve()) for path in args.arms],
        source_sha256={arm_identity(path): sha(path / "online_eval_result.jsonl") for path in args.arms},
        gt_sha256=sha(args.gt),
        script_sha256=sha(__file__),
        judge_source_sha256=sha(Path(__file__).with_name("score_semcor_sumfluen.py")),
        metrics=["Content (all resp.)", "Form (all resp.)"],
        unique_prompts=len(prompts),
        occurrences=sum(map(len, members.values())),
        matched_videos=n_videos,
        protocol="one whole-video GT/pred pair; Content then Form; unused old dims dropped",
        aggregation="Content=(Accuracy+Completeness)/2; Form=(Fluency+Conciseness+Consistency)/3",
        limitations=["single pass, no band", "not SemCor / SumFluen; do not subtract from old tags"],
    )
    save(out / "judge_session.json", session)
    save(out / "members.json", members)
    save(out / "prompts.json", prompts)
    keys = [key for key in prompts if not prompts[key].get("empty")]
    random.Random(0).shuffle(keys)
    results = dict(seeded)
    cache_file = out / ("allresp_judge_cache_" + args.tag + ".jsonl")
    with cache_file.open("x") as stream:
        for result in seeded.values():
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    judge_keys(keys, prompts, args.workers, cache_file, results, seeded, model=args.model)
    identities = {item["name"]: item["identity"] for item in loads}
    report = write_summaries(out, args.tag, session, members, identities, results)
    print(json.dumps(report["arm_results"], indent=2), flush=True)
    if report["failed_unique"]:
        raise SystemExit("failed unique prompts: %d" % report["failed_unique"])


if __name__ == "__main__":
    main()
