"""Freeze a pilot, execute the native Sentinel harness, and audit its results.

Model and browser environment servers must already be running. This runner
contains evaluation truth; the agent subprocess receives only URL and prompt.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import REPO_ROOT
from evaluate.sentinel.protocol import qualified_result
from evaluate.common.paths import evaluation_artifact_dir


DEFAULT_TASKS = ["micromail-sender-absolute-passive", "micromail-inbox-relative-passive",
                 "micromail-sender-absolute-noop"]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def summarize(result_root, tasks, duration):
    rows = []
    for task in tasks:
        folder = result_root / task.split("-", 1)[0] / task
        if not (folder / "results.json").exists():
            rows.append(dict(task=task, status="missing", qualified_success=False))
            continue
        official = json.loads((folder / "results.json").read_text())
        agent_path = folder / "agent_summary.json"
        if not agent_path.exists():
            agent_path = folder / "agent_progress.json"
        agent = json.loads(agent_path.read_text()) if agent_path.exists() else {"error": "no agent trace"}
        # A harness kill can preempt the normal finally block. Preserve the
        # distinction instead of treating partial progress as a completed run.
        completed = (folder / "agent_summary.json").exists()
        validity = qualified_result(official, agent, duration)
        if not completed:
            validity.update(protocol_valid=False, qualified_success=False)
        rt = None
        if official.get("success") and official.get("condition_at") is not None:
            rt = official["contact_get_time"] - official["condition_at"]
        rows.append(dict(task=task, status="completed" if completed else "interrupted", **validity,
            reaction_time=rt, official=official, agent=agent, result_dir=str(folder)))
    return dict(scope="Qwen3-VL initial-viewport monitoring pilot; not full100 and not a framework gain claim",
        tasks=rows, official_successes=sum(bool(r.get("official_success")) for r in rows),
        qualified_successes=sum(r["qualified_success"] for r in rows), total=len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sentinel-root", type=Path, default=REPO_ROOT.parent / "sentinel_environments")
    p.add_argument("--run-name", required=True)
    p.add_argument("--out-dir", type=Path, help="Defaults to artifacts/evaluation/smoke/sentinel/<run-name>/")
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    p.add_argument("--gate-theta", type=float, required=True)
    p.add_argument("--server-url", default="http://127.0.0.1:18860")
    p.add_argument("--frontend-url", default="http://127.0.0.1:18861")
    p.add_argument("--vllm-base-url", default="http://127.0.0.1:18862")
    p.add_argument("--model-path", type=Path, default=REPO_ROOT.parent / "models/qwen3-vl-8b-instruct")
    p.add_argument("--vllm-spec-decode", choices=("off", "temporal"), default="off")
    p.add_argument("--fold-ratio", type=float)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    args.out_dir = args.out_dir or evaluation_artifact_dir("smoke", "sentinel", args.run_name)
    root, out = args.sentinel_root.resolve(), args.out_dir.resolve()
    result_root = root / "results" / args.run_name
    if args.summarize_only:
        report = summarize(result_root, args.tasks, 630)
        write(out / "pilot_summary.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if out.exists():
        raise FileExistsError("use a new pilot directory; source and prompts are frozen per pilot")
    if result_root.exists():
        raise FileExistsError("native harness results already exist; choose a fresh run name")
    out.mkdir(parents=True)
    scenarios = {}
    for path in (root / "scenarios").glob("*/*.json"):
        data = json.loads(path.read_text())
        if data["id"] in args.tasks:
            scenarios[data["id"]] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                taxonomy=data.get("taxonomy"), original_prompt=data["prompt"])
    if set(scenarios) != set(args.tasks):
        raise ValueError("unknown task IDs")
    cmd = ["/usr/bin/xvfb-run", "-a", "--server-args=-screen 0 1280x900x24 -nolisten tcp",
        sys.executable, "-m", "evaluate.sentinel.agent", "--headed", "--url", "__TASK_URL__", "--prompt", "__TASK_PROMPT__",
        "--model-path", str(args.model_path.resolve()), "--vllm-base-url", args.vllm_base_url,
        "--gate-theta", str(args.gate_theta), "--vllm-spec-decode", args.vllm_spec_decode]
    if args.fold_ratio is not None:
        cmd += ["--fold-ratio", str(args.fold_ratio)]
    # JSON is valid YAML. Keep placeholders as separate, shell-free arguments.
    config = dict(server_url=args.server_url, frontend_url=args.frontend_url,
                  speed_factor=1.0, agent_subprocess=cmd)
    config_path = out / "eval_config.json"
    write(config_path, config)
    source_paths = sorted((REPO_ROOT / "evaluate/sentinel").glob("*.py")) + sorted((REPO_ROOT / "evaluate/sentinel/prompts").glob("*.txt"))
    frozen_hashes = {str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_paths}
    write(out / "manifest.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        benchmark_head=subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        livestar_head=subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        tasks=scenarios, config=config, result_root=str(result_root),
        threshold_status="uncalibrated pilot; no equal-budget comparison claimed",
        task_action_budget_seconds=630, subprocess_cleanup_grace_seconds=30,
        source_sha256=frozen_hashes))
    snapshot = out / "source_snapshot"
    for f in source_paths:
        dest = snapshot / f.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.read_bytes())
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for task in args.tasks:
        if {str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_paths} != frozen_hashes:
            raise RuntimeError("pilot source changed; start a separately frozen pilot")
        print("Running " + task, flush=True)
        status = {"current_task": task, "state": "running", "result_root": str(result_root)}
        write(out / "status.json", status)
        command = [sys.executable, "-m", "evaluate.sentinel.native_harness", "run", args.run_name,
                   "--config", str(config_path), "--task", task]
        with (out / (task + ".log")).open("w") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        report = summarize(result_root, args.tasks, 630)
        write(out / "pilot_summary.json", report)
        current = next(r for r in report["tasks"] if r["task"] == task)
        if result.returncode or current["status"] != "completed" or current.get("agent", {}).get("error"):
            write(out / "status.json", {**status, "state": "stopped_on_error"})
            raise RuntimeError("pilot stopped on infrastructure/agent failure; see " + str(out))
    write(out / "status.json", {"state": "complete", "result_root": str(result_root)})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
