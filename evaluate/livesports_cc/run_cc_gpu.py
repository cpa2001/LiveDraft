#!/usr/bin/env python3
"""One GPU worker for a CC campaign: serve a (model, K) segment, drain its arms, switch.

The campaign directory holds ``services.json`` (per model: model path, official
serve arguments, extra env), ``jobs.json`` (name, model, k, driver args, fold
ratios) and ``prepared/``. For each ``model:K`` segment this worker starts one
official ``vllm serve`` through the isolated temporal launcher on its GPU,
claims arms of that type one at a time, runs the CC driver with ``--resume``,
merges, validates, derives fold views for temporal arms, and stops the service
before the next segment. Claims are exclusive files; a restarted worker resumes
its own unfinished claim, and a failed arm is never silently reclaimed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from evaluate import REPO_ROOT as ROOT

PY = sys.executable
SUBSET = "full1702"


def _claim_path(claims, name, kind):
    return Path(claims) / ("%s.%s.json" % (name, kind))


def mark(claims, name, kind, payload):
    path = _claim_path(claims, name, kind)
    path.write_text(json.dumps(dict(payload, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                               indent=2) + "\n")


def claim_next(jobs, model, k, claims, worker):
    """Own unfinished claim first; else the first unclaimed arm of this type."""
    Path(claims).mkdir(parents=True, exist_ok=True)
    typed = [job for job in jobs if job["model"] == model and int(job["k"]) == int(k)]
    open_jobs = [job for job in typed
                 if not _claim_path(claims, job["name"], "complete").exists()
                 and not _claim_path(claims, job["name"], "failed").exists()]
    for job in open_jobs:
        path = _claim_path(claims, job["name"], "claim")
        if path.exists() and json.loads(path.read_text())["worker"] == worker:
            return job
    for job in open_jobs:
        # Publish a complete claim atomically: link() fails if it already exists,
        # so a reader never sees a created-but-unwritten claim.
        tmp = Path(claims) / (".%s.%s.%d.tmp" % (job["name"], worker, os.getpid()))
        tmp.write_text(json.dumps(dict(worker=worker, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))))
        try:
            os.link(tmp, _claim_path(claims, job["name"], "claim"))
        except FileExistsError:
            continue
        finally:
            tmp.unlink()
        return job
    return None


def _run(cmd, log, env):
    with open(log, "a") as handle:
        handle.write("$ %s\n" % " ".join(cmd))
        handle.flush()
        return subprocess.call(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)


def driver_args(job, campaign, base_url):
    prepared = campaign / "prepared"
    return [*job["args"], "--events", str(prepared / "events.jsonl"),
            "--frame-manifest", str(prepared / "frame_manifest.jsonl"),
            "--event-ids", str(prepared / "subsets" / (SUBSET + ".txt")),
            "--out-dir", str(campaign / SUBSET / job["name"]), "--vllm-base-url", base_url, "--resume"]


def finalize_steps(job, campaign):
    """CPU-only: merge, validate, then derive and validate each fold view."""
    prepared = campaign / "prepared"
    out = campaign / SUBSET / job["name"]
    events = str(prepared / "events.jsonl")
    ids = str(prepared / "subsets" / (SUBSET + ".txt"))
    baseline = json.loads((prepared / "run_config.json").read_text())["baseline"]
    steps = [[PY, "-m", "evaluate.livesports_cc.merge_livesports_cc",
              "--events", events, "--event-ids", ids, "--run-dir", str(out)],
             [PY, "-m", "evaluate.livesports_cc.validate_livesports_cc", "--events", events,
              "--baseline", baseline, "--pred", str(out / "predictions.jsonl"), "--require-full"]]
    for ratio in job.get("fold", []):
        view = campaign / SUBSET / job["name"].replace("_T_", "_R%03d_" % round(ratio * 100))
        steps += [[PY, "-m", "evaluate.livesports_cc.derive_cc_fold", "--run-dir", str(out),
                   "--events", events, "--event-ids", ids, "--ratio", str(ratio), "--out-dir", str(view)],
                  [PY, "-m", "evaluate.livesports_cc.validate_livesports_cc", "--events", events,
                   "--baseline", baseline, "--pred", str(view / "predictions.jsonl"), "--require-full"]]
    return steps


def run_job(job, campaign, base_url, env, log):
    driver = [PY, "-m", "evaluate.livesports_cc.eval_livesports_cc_vllm", *driver_args(job, campaign, base_url)]
    for cmd in [driver] + finalize_steps(job, campaign):
        code = _run(cmd, log, env)
        if code:
            return code, cmd
    return 0, None


def _get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def start_service(spec, k, gpu, port, campaign, worker):
    env = os.environ.copy()
    env.update(spec.get("env", {}), CUDA_VISIBLE_DEVICES=str(gpu), TEMPORAL_K=str(k),
               PYTHONPATH=str(ROOT))
    logs = campaign / "services"
    logs.mkdir(exist_ok=True)
    holder = subprocess.Popen([PY, "-u", str(campaign / "gpu_hold.py")], env=env, cwd=str(ROOT),
                              stdout=open(logs / ("holder_%s.log" % worker), "a"),
                              stderr=subprocess.STDOUT, start_new_session=True)
    cmd = ["bash", "shell/scripts/qwen3vl_temporal_service.sh", "serve", spec["model"], *spec["args"],
           "--port", str(port)]
    log = logs / ("%s_%s_k%s_%d.log" % (worker, spec["name"], k, port))
    proc = subprocess.Popen(cmd, env=env, cwd=str(ROOT), stdout=open(log, "a"),
                            stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.monotonic() + 2400
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("service exited (%s); see %s" % (proc.returncode, log))
            try:
                info = _get("http://127.0.0.1:%d/v1/livestar/info" % port)
                break
            except OSError:
                time.sleep(10)
        else:
            raise RuntimeError("service not serving after 40 min: %s" % log)
        if bool(info["capabilities"].get("temporal_spec_v1")) != (int(k) > 0):
            raise RuntimeError("service temporal capability does not match K=%s" % k)
    except BaseException:
        stop_service(proc)  # never leave a half-started service holding the GPU
        raise
    finally:
        holder.terminate()
    record = dict(worker=worker, gpu=gpu, port=port, k=k, model=spec["model"], pid=proc.pid,
                  cmd=cmd, host=os.uname().nodename, info=info)
    with open(logs / "services.jsonl", "a") as handle:
        handle.write(json.dumps(record) + "\n")
    return proc


def stop_service(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--segments", required=True, help="comma list of model:K, e.g. qwen3vl:0,internvl3:8")
    parser.add_argument("--worker", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    jobs = json.loads((campaign / "jobs.json").read_text())
    services = json.loads((campaign / "services.json").read_text())
    claims = campaign / "claims"
    segments = [(seg.split(":")[0], int(seg.split(":")[1])) for seg in args.segments.split(",")]
    if args.dry_run:
        print(json.dumps(dict(worker=args.worker, segments=segments, jobs=len(jobs))))
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = "%s:%s" % (ROOT, ROOT / "inference")
    base_url = "http://127.0.0.1:%d" % args.port
    for model, k in segments:
        job = claim_next(jobs, model, k, claims, args.worker)
        if job is None:
            print(args.worker, "nothing left for", model, k, flush=True)
            continue
        proc = start_service(dict(services[model], name=model), k, args.gpu, args.port, campaign, args.worker)
        try:
            while job is not None:
                print(args.worker, "start", job["name"], flush=True)
                log = campaign / SUBSET / (job["name"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                code, cmd = run_job(job, campaign, base_url, env, log)
                if code:
                    mark(claims, job["name"], "failed", dict(worker=args.worker, returncode=code, cmd=cmd))
                    raise SystemExit("%s failed; see %s" % (job["name"], log))
                mark(claims, job["name"], "complete", dict(worker=args.worker))
                print(args.worker, "complete", job["name"], flush=True)
                job = claim_next(jobs, model, k, claims, args.worker)
        finally:
            stop_service(proc)
    print(args.worker, "all segments done", flush=True)


if __name__ == "__main__":
    main()
