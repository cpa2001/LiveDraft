"""Run a frozen temporal campaign job list against existing resident services.

One process per endpoint imports the evaluator once. Completed jobs are reused
only with matching arguments, source hashes and server fingerprint. Incomplete
jobs stop for audited remaining-video recovery, rather than rerunning successes.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from evaluate import REPO_ROOT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_jobs(jobs):
    names = [job["name"] for job in jobs]
    if not jobs or len(set(names)) != len(names):
        raise ValueError("jobs must have nonempty unique names")
    for job in jobs:
        if Path(job["name"]).name != job["name"] or job["name"] in (".", ".."):
            raise ValueError("job name must be a directory basename")
        args = job["args"]
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ValueError("job args must be a string list")
        if any(a.split("=")[0] in ("--out-dir", "--vllm-base-url") for a in args):
            raise ValueError("endpoint/output are runner-owned")
        if "--video-ids" not in args or "--frame-manifest" not in args:
            raise ValueError("freeze explicit IDs and frame manifest per job")


def complete_compatible(path, job, server):
    registration = json.loads((path.parent / (path.name + ".job.json")).read_text())
    if registration != job:
        raise ValueError("registered arguments changed for " + path.name)
    config = json.loads((path / "run_config.json").read_text())
    argv = job["args"]
    manifest = argv[argv.index("--frame-manifest") + 1]
    ids_path = argv[argv.index("--video-ids") + 1]
    expected_ids = Path(ids_path).read_text().split()
    if digest(manifest) != config["manifest_hash"] or set(expected_ids) != set(config["selected_videos"]):
        raise ValueError("frozen inputs changed: " + str(path))
    if "--task-prompt-file" in argv:
        prompt = Path(argv[argv.index("--task-prompt-file") + 1]).read_text().rstrip("\n") + "\n"
        if prompt != config["task_prompt"]:
            raise ValueError("task prompt changed: " + str(path))
    rows = [json.loads(s) for s in (path / "online_eval_result.jsonl").read_text().splitlines() if s.strip()]
    found = [r["video_id"] for r in rows]
    if found != config["selected_videos"]:
        raise ValueError("incomplete job needs remaining-video recovery: " + str(path))
    summary = json.loads((path / "summary.json").read_text())
    if summary["completed_videos"] != len(found) or summary["requested_videos"] != len(found):
        raise ValueError("incomplete summary: " + str(path))
    if config["server"]["engine_fingerprint"] != server["engine_fingerprint"]:
        raise ValueError("server fingerprint changed: " + str(path))
    if any(digest(REPO_ROOT / name) != sha for name, sha in config["source_sha256"].items()):
        raise ValueError("source provenance changed: " + str(path))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text())
    validate_jobs(jobs)
    if args.dry_run:
        print(json.dumps(dict(jobs=len(jobs), names=[j["name"] for j in jobs])))
        return
    from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
    args.out_root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.base_url.rstrip("/") + "/v1/livestar/info", timeout=10) as response:
        info = json.load(response)
    original_prompt = driver.TASK_PROMPT
    for job in jobs:
        path = args.out_root / job["name"]
        if path.exists():
            complete_compatible(path, job, info)
            print("reuse", job["name"], flush=True)
            continue
        registration = args.out_root / (job["name"] + ".job.json")
        if registration.exists() and json.loads(registration.read_text()) != job:
            raise ValueError("existing registration differs")
        registration.write_text(json.dumps(job, indent=2) + "\n")
        print("start", job["name"], flush=True)
        old_argv = sys.argv
        # TASK_PROMPT is process-global; reset it before each job so an explicit
        # syntax prompt cannot leak into a subsequent original-prompt A arm.
        driver.apply_task_prompt(original_prompt)
        sys.argv = [driver.__name__, *job["args"], "--out-dir", str(path),
                    "--vllm-base-url", args.base_url]
        try:
            with (args.out_root / (job["name"] + ".log")).open("a") as log, contextlib.redirect_stdout(log):
                driver.main()
        finally:
            sys.argv = old_argv
        complete_compatible(path, job, info)
        print("complete", job["name"], flush=True)


if __name__ == "__main__":
    main()
