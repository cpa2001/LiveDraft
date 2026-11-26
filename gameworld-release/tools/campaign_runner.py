"""Run a fresh FIFO campaign against explicitly audited resident services."""

import argparse
import concurrent.futures
import contextlib
import dataclasses
import json
import pathlib
import os
import signal
import subprocess
import sys
import time
from typing import Any

from runtime import experiment_config
from tools import campaigns


def _write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    """Write a campaign record without depending on migration tooling."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_worker(
    command: list[str],
    output: pathlib.Path,
    progress_timeout: float,
) -> int:
    """Owns a worker process without owning or stopping its model service."""
    logs = output.parent / (output.name + ".worker.log")
    watched = [
        output / "action_gate_decisions.jsonl",
        output / "decisions.jsonl",
        output / "agent_0/interactions.jsonl",
    ]
    with logs.open("xb") as stream:
        with subprocess.Popen(
            command, stdout=stream, stderr=stream, start_new_session=True
        ) as process:
            last_change = time.monotonic()
            previous = None
            try:
                while process.poll() is None:
                    state = tuple(
                        (
                            (path.stat().st_size, path.stat().st_mtime_ns)
                            if path.exists()
                            else None
                        )
                        for path in watched
                    )
                    if state != previous:
                        previous = state
                        last_change = time.monotonic()
                    if time.monotonic() - last_change > progress_timeout:
                        raise TimeoutError("Worker made no trajectory progress")
                    time.sleep(1)
                return process.returncode
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()


def execute(plan_path: pathlib.Path) -> dict[str, Any]:
    """Creates a new campaign and rejects existing output directories."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    profile = experiment_config.read_config(pathlib.Path(plan["profile"]))
    registry = json.loads(
        pathlib.Path(plan["registry"]).read_text(encoding="utf-8")
    )
    campaigns.validate_registry(registry, profile)
    tasks = [campaigns.TaskKey(**item) for item in plan["tasks"]]
    pool = campaigns.TaskPool(tasks)
    resources = experiment_config.ResourcePaths(
        **{key: pathlib.Path(value) for key, value in plan["resources"].items()}
    )
    output = resources.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _write_json(
        output / "launch_claim.json",
        {
            "plan": str(plan_path.resolve()),
            "created": time.time(),
        },
    )
    _write_json(
        output / "configuration.json",
        {
            "profile": dataclasses.asdict(profile),
            "tasks": plan["tasks"],
            "engine_fingerprint": registry["engine_fingerprint"],
        },
    )

    def consume(service: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        try:
            while (task := pool.claim()) is not None:
                task_output = output / f"{task.game}_{task.task}_s{task.seed}"
                worker_paths = dataclasses.replace(
                    resources, output=task_output
                )
                endpoint = campaigns.WorkerEndpoint(
                    service["endpoint"],
                    service["served_model"],
                    service["browser_port"],
                )
                command = [sys.executable, "-m", "run_harness_rt"]
                command.extend(
                    campaigns.ours_arguments(
                        profile, task, worker_paths, endpoint
                    )
                )
                command.extend(
                    [
                        "--experiment-profile",
                        str(pathlib.Path(plan["profile"]).resolve()),
                        "--expected-engine-fingerprint",
                        registry["engine_fingerprint"],
                    ]
                )
                returncode = run_worker(
                    command, task_output, profile.progress_stall_seconds
                )
                row = {
                    **dataclasses.asdict(task),
                    "returncode": returncode,
                    "output": str(task_output),
                }
                rows.append(row)
                _write_json(
                    task_output.with_suffix(".status.json"), row
                )
                if returncode:
                    raise RuntimeError(f"Worker infrastructure error: {task}")
        except BaseException:
            pool.cancel_pending()
            raise
        return rows

    try:
        with contextlib.ExitStack() as leases:
            for service in registry["services"]:
                leases.enter_context(
                    campaigns.client_lease(
                        pathlib.Path(service["client_lease"]), str(output)
                    )
                )
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(registry["services"])
            ) as executor:
                groups = list(executor.map(consume, registry["services"]))
        rows = [row for group in groups for row in group]
        result = {
            "phase": "workers_completed",
            "runs": rows,
            "services_retained": True,
            "archive_enabled": False,
        }
    except BaseException:
        _write_json(
            output / "status.json",
            {
                "phase": "error",
                "services_retained": True,
                "archive_enabled": False,
            },
        )
        raise
    _write_json(output / "status.json", result)
    return result


def main() -> int:
    """Executes only with an explicit flag, never from a saved status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=pathlib.Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        profile = experiment_config.read_config(pathlib.Path(plan["profile"]))
        tasks = [campaigns.TaskKey(**item) for item in plan["tasks"]]
        campaigns.TaskPool(tasks)
        print(
            json.dumps(
                {
                    "profile": dataclasses.asdict(profile),
                    "tasks": len(tasks),
                    "execute": False,
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(execute(args.plan), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
