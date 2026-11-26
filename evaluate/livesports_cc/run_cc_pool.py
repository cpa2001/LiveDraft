#!/usr/bin/env python3
"""Event-level GPU pool for a CC campaign: no GPU idles while any arm still has unrun events.

``--adopt`` claims every not-yet-started arm for worker ``pool``; per-arm workers of
``run_cc_gpu`` then find nothing after their current arm and exit. A pool worker per GPU
runs the unchanged CC driver through ``cc_pool_driver``, which claims events one at a
time, so any number of GPUs can share one arm without running an event twice. A worker
keeps its loaded service while that (model, K) has unclaimed events; otherwise it loads
the type with the most unclaimed events per pool GPU already serving it. Finalisation
(merge, validate, fold views) runs in a detached process once an arm's last event is
done, so the GPU does not wait on it. Each GPU still serves one request stream, so
per-event service time stays comparable with the per-arm workers.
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

from evaluate import REPO_ROOT as ROOT
from evaluate.livesports_cc.artifacts import DONE_NAME, FAILED_NAME
from evaluate.livesports_cc.protocol import read_event_ids
from evaluate.livesports_cc.run_cc_gpu import (
    PY, SUBSET, _claim_path, _run, driver_args, finalize_steps, mark, start_service, stop_service,
)

POOL = "pool"
STOP = "pool.stop"
MIN_SWITCH_EVENTS = 30
POLL_SECONDS = 30


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def type_of(job):
    return (job["model"], int(job["k"]))


def _publish(path, payload):
    """Create ``path`` with ``payload`` atomically; False if it already exists."""
    tmp = path.parent / (".%s.%d.tmp" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(payload))
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def adopt(jobs, claims):
    """Claim every arm nobody has claimed, completed or failed for the pool."""
    Path(claims).mkdir(parents=True, exist_ok=True)
    return [job["name"] for job in jobs
            if not any(_claim_path(claims, job["name"], kind).exists() for kind in ("complete", "failed"))
            and _publish(_claim_path(claims, job["name"], "claim"), dict(worker=POOL, utc=utc()))]


def pool_jobs(jobs, claims):
    """Open pool arms in jobs.json order."""
    out = []
    for job in jobs:
        claim = _claim_path(claims, job["name"], "claim")
        if (not claim.exists() or json.loads(claim.read_text())["worker"] != POOL
                or _claim_path(claims, job["name"], "complete").exists()
                or _claim_path(claims, job["name"], "failed").exists()):
            continue
        out.append(job)
    return out


def event_claims(campaign, name):
    return Path(campaign) / "claims" / "events" / name


def arm_state(campaign, name, ids):
    """done keys, pending {key: claim} (claimed, not done) and unclaimed keys in id order."""
    events = Path(campaign) / SUBSET / name / "events"
    done = {key for key in ids if (events / key / DONE_NAME).exists()}
    claim_dir = event_claims(campaign, name)
    pending = {}
    for path in (claim_dir.glob("*.json") if claim_dir.is_dir() else []):
        key = path.name[:-len(".json")]
        if key not in done:
            pending[key] = json.loads(path.read_text())
    unclaimed = [key for key in ids if key not in done and key not in pending]
    return dict(done=done, pending=pending, unclaimed=unclaimed)


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def live_workers(campaign):
    out = {}
    for path in (Path(campaign) / "pool" / "workers").glob("*.json"):
        status = json.loads(path.read_text())
        if pid_alive(status.get("pid")):
            out[status["worker"]] = status
    return out


def take_over_orphans(campaign, name, state, worker, live):
    """Re-own claims whose driver and pool worker are both gone (once per event)."""
    taken = []
    claim_dir = event_claims(campaign, name)
    for key, claim in sorted(state["pending"].items()):
        if claim["worker"] == worker or claim["worker"] in live or pid_alive(claim.get("pid")):
            continue
        if not _publish(claim_dir / (key + ".json.orphan"), dict(claim, taken_by=worker, utc=utc())):
            continue
        tmp = claim_dir / (".%s.takeover.%d.tmp" % (key, os.getpid()))
        tmp.write_text(json.dumps(dict(worker=worker, pid=os.getpid(), utc=utc(), took_over=claim)))
        os.replace(tmp, claim_dir / (key + ".json"))
        taken.append(key)
    return taken


def work_for(state, worker):
    return state["unclaimed"] + [key for key, claim in state["pending"].items() if claim["worker"] == worker]


def choose(arms, work, loaded, others_on):
    """Same type as the loaded service first; else the type with most work per GPU on it.

    A type other pool GPUs already serve is skipped when this GPU's share would be under
    MIN_SWITCH_EVENTS (they drain it); a type nobody serves is always taken.
    """
    open_arms = [job for job in arms if work[job["name"]]]
    same = [job for job in open_arms if type_of(job) == loaded]
    if same:
        return same[0]
    best, best_score = None, None
    for kind in dict.fromkeys(type_of(job) for job in open_arms):
        remaining = sum(len(work[job["name"]]) for job in open_arms if type_of(job) == kind)
        score = remaining / (1.0 + others_on.get(kind, 0))
        if others_on.get(kind, 0) and score < MIN_SWITCH_EVENTS:
            continue
        if best_score is None or score > best_score:
            best, best_score = kind, score
    return None if best is None else next(job for job in open_arms if type_of(job) == best)


def maybe_finalize(campaign, job, state, ids, env):
    if len(state["done"]) < len(ids):
        return False
    claims = Path(campaign) / "claims"
    if any(_claim_path(claims, job["name"], kind).exists() for kind in ("complete", "failed")):
        return False
    if not _publish(_claim_path(claims, job["name"], "finalize"), dict(worker=POOL, utc=utc())):
        return False
    log = Path(campaign) / SUBSET / (job["name"] + ".finalize.log")
    subprocess.Popen([PY, "-u", "-m", "evaluate.livesports_cc.run_cc_pool", "--campaign", str(campaign),
                      "--finalize", job["name"]], cwd=str(ROOT), env=env, stdout=open(log, "a"),
                     stderr=subprocess.STDOUT, start_new_session=True)
    return True


def finalize(campaign, name, env):
    job = next(job for job in json.loads((campaign / "jobs.json").read_text()) if job["name"] == name)
    log = campaign / SUBSET / (name + ".finalize.log")
    try:
        for cmd in finalize_steps(job, campaign):
            code = _run(cmd, log, env)
            if code:
                mark(campaign / "claims", name, "failed", dict(worker=POOL, returncode=code, cmd=cmd))
                return code
    except Exception as exc:
        mark(campaign / "claims", name, "failed", dict(worker=POOL, error=repr(exc)))
        raise
    mark(campaign / "claims", name, "complete", dict(worker=POOL))
    return 0


def run_driver(cmd, log, env, service, stall_seconds):
    """Run one driver pass; kill it if the service dies or its log stops growing."""
    with open(log, "a") as handle:
        handle.write("$ %s\n" % " ".join(cmd))
        handle.flush()
        child = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    size, changed = -1, time.monotonic()
    while True:
        try:
            return child.wait(timeout=POLL_SECONDS), None
        except subprocess.TimeoutExpired:
            pass
        reason = None
        if service.poll() is not None:
            reason = "service exited"
        elif log.stat().st_size != size:
            size, changed = log.stat().st_size, time.monotonic()
        elif time.monotonic() - changed > stall_seconds:
            reason = "no driver output for %ds" % stall_seconds
        if reason:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            return -9, reason


def own_failed_event(campaign, name, worker):
    events = Path(campaign) / SUBSET / name / "events"
    for path in event_claims(campaign, name).glob("*.json"):
        key = path.name[:-len(".json")]
        if (events / key / FAILED_NAME).exists() and json.loads(path.read_text())["worker"] == worker:
            return key
    return None


def gpu_memory_used(gpu):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                   "-i", str(gpu)], text=True)
    return int(out.strip())


def wait_handoff(after_pid, gpu, say):
    while after_pid and pid_alive(after_pid):
        time.sleep(30)
    deadline = time.monotonic() + 900
    while gpu_memory_used(gpu) > 10000 and time.monotonic() < deadline:
        time.sleep(15)
    say("handoff: gpu%d memory %d MiB" % (gpu, gpu_memory_used(gpu)))


def work(args, campaign):
    jobs = json.loads((campaign / "jobs.json").read_text())
    services = json.loads((campaign / "services.json").read_text())
    claims = campaign / "claims"
    ids = read_event_ids(campaign / "prepared" / "subsets" / (SUBSET + ".txt"))
    env = os.environ.copy()
    env["PYTHONPATH"] = "%s:%s" % (ROOT, ROOT / "inference")
    base_url = "http://127.0.0.1:%d" % args.port
    status_path = campaign / "pool" / "workers" / (args.worker + ".json")
    status_path.parent.mkdir(parents=True, exist_ok=True)

    def say(*words):
        print(utc(), args.worker, *words, flush=True)

    def status(**fields):
        payload = dict(worker=args.worker, pid=os.getpid(), gpu=args.gpu, port=args.port, utc=utc(), **fields)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, status_path)

    status(loaded=None, arm=None, state="waiting")
    wait_handoff(args.after_pid, args.gpu, say)
    proc, loaded, retries, failures = None, None, {}, 0
    try:
        while not (campaign / STOP).exists():
            arms = pool_jobs(jobs, claims)
            live = live_workers(campaign)
            states = {}
            for job in arms:
                states[job["name"]] = state = arm_state(campaign, job["name"], ids)
                if maybe_finalize(campaign, job, state, ids, env):
                    say("finalize", job["name"])
                taken = take_over_orphans(campaign, job["name"], state, args.worker, live)
                if taken:
                    say("took over", job["name"], taken)
                    states[job["name"]] = arm_state(campaign, job["name"], ids)
            others_on = {}
            for name, other in live.items():
                if name != args.worker and other.get("loaded"):
                    kind = tuple(other["loaded"])
                    others_on[kind] = others_on.get(kind, 0) + 1
            job = choose(arms, {name: work_for(state, args.worker) for name, state in states.items()},
                         loaded, others_on)
            if job is None:
                say("no work left")
                break
            if type_of(job) != loaded or proc is None or proc.poll() is not None:
                if proc is not None:
                    stop_service(proc)
                    proc, loaded = None, None
                model, k = type_of(job)
                status(loaded=[model, k], arm=job["name"], state="starting")  # others count this GPU
                wait_handoff(None, args.gpu, say)
                for attempt in range(3):
                    say("start service", model, k)
                    try:
                        proc = start_service(dict(services[model], name=model), k, args.gpu, args.port,
                                             campaign, args.worker)
                        break
                    except RuntimeError as exc:
                        say("service start failed:", exc)
                        if attempt == 2:
                            raise
                        time.sleep(60)
                        wait_handoff(None, args.gpu, say)
                loaded = (model, k)
            status(loaded=list(loaded), arm=job["name"], state="running")
            say("run", job["name"], "work", len(work_for(states[job["name"]], args.worker)))
            log = campaign / SUBSET / ("%s.%s.log" % (job["name"], args.worker))
            cmd = [PY, "-m", "evaluate.livesports_cc.cc_pool_driver", "--pool-claims",
                   str(event_claims(campaign, job["name"])), "--pool-worker", args.worker,
                   *driver_args(job, campaign, base_url)]
            code, reason = run_driver(cmd, log, env, proc, args.stall_seconds)
            if code == 0:
                continue
            failed_key = own_failed_event(campaign, job["name"], args.worker)
            retries[job["name"]] = retries.get(job["name"], 0) + 1
            say("driver exit", code, reason or "", "failed event %s" % failed_key if failed_key else "")
            if failed_key or retries[job["name"]] > 2:
                mark(claims, job["name"], "failed", dict(worker=args.worker, returncode=code,
                                                         reason=reason, failed_event=failed_key))
                failures += 1
                if failures >= 2:
                    say("two arms failed on this worker; stopping")
                    break
            stop_service(proc)  # a fresh service for the retry or the next arm
            proc, loaded = None, None
    finally:
        if proc is not None:
            stop_service(proc)
        status(loaded=None, arm=None, state="exited")
        for job in pool_jobs(jobs, claims):
            if maybe_finalize(campaign, job, arm_state(campaign, job["name"], ids), ids, env):
                say("finalize", job["name"])
    say("exit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--adopt", action="store_true", help="claim all unstarted arms for the pool and exit")
    parser.add_argument("--finalize", help="(internal) merge/validate/fold one arm and mark it")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--port", type=int)
    parser.add_argument("--worker")
    parser.add_argument("--after-pid", type=int, help="start once this (per-arm worker) pid has exited")
    parser.add_argument("--stall-seconds", type=int, default=1200)
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.adopt:
        jobs = json.loads((campaign / "jobs.json").read_text())
        print(json.dumps(dict(adopted=adopt(jobs, campaign / "claims"))))
        return
    if args.finalize:
        env = os.environ.copy()
        env["PYTHONPATH"] = "%s:%s" % (ROOT, ROOT / "inference")
        raise SystemExit(finalize(campaign, args.finalize, env))
    if args.gpu is None or args.port is None or not args.worker:
        parser.error("--gpu, --port and --worker are required for a pool worker")
    work(args, campaign)


if __name__ == "__main__":
    main()
