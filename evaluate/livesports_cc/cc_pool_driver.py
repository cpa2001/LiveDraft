#!/usr/bin/env python3
"""Run the unchanged CC driver with exclusive per-event claims, so several GPUs can share one arm.

Each event is claimed (atomic ``os.link``) just before the driver would run it; an event
claimed by another worker is skipped like a complete one. A restarted worker re-runs its
own unfinished claims. ``run_config.json`` creation and engine pinning are serialised by a
file lock because they read-modify-write one file. Nothing here enters the run's semantic
hash: predictions, prompts and the engine pin are those of the driver itself.

Usage: python -m evaluate.livesports_cc.cc_pool_driver --pool-claims DIR --pool-worker NAME <driver args>
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
import time

from evaluate.livesports_cc import eval_livesports_cc_vllm as D


def claim_event(claims_dir, key, worker):
    """True when ``worker`` owns ``key``: a fresh claim, or its own earlier one."""
    path = Path(claims_dir) / (key + ".json")
    if path.exists():
        return json.loads(path.read_text())["worker"] == worker
    tmp = Path(claims_dir) / (".%s.%s.%d.tmp" % (key, worker, os.getpid()))
    tmp.write_text(json.dumps(dict(worker=worker, pid=os.getpid(), host=socket.gethostname(),
                                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))))
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return json.loads(path.read_text())["worker"] == worker
    finally:
        tmp.unlink()


@contextmanager
def locked(path, timeout=600.0):
    # Poll a non-blocking lock: on the campaign filesystem a contended blocking
    # flock raised EAGAIN instead of waiting (2026-10-11, two drivers at once).
    with open(path, "a") as handle:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def install(claims_dir, worker, module=D):
    """Patch the driver's module globals; its main() looks them up at call time."""
    Path(claims_dir).mkdir(parents=True, exist_ok=True)
    lock = Path(claims_dir) / ".run_config.lock"
    skip, write_config, pin = module.skip_complete, module.write_run_config_or_resume, module.pin_engine

    def claiming_skip(out_dir, item, run_hash):
        return skip(out_dir, item, run_hash) or not claim_event(claims_dir, item.key, worker)

    def write_config_locked(*args, **kwargs):
        with locked(lock):
            return write_config(*args, **kwargs)

    def pin_locked(*args, **kwargs):
        with locked(lock):
            return pin(*args, **kwargs)

    module.skip_complete = claiming_skip
    module.write_run_config_or_resume = write_config_locked
    module.pin_engine = pin_locked


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pool-claims", required=True)
    parser.add_argument("--pool-worker", required=True)
    pool, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if "--resume" not in rest:
        raise SystemExit("pool driver requires --resume (workers share one out-dir)")
    install(pool.pool_claims, pool.pool_worker)
    sys.argv = [D.__file__] + rest
    D.main()


if __name__ == "__main__":
    main()
