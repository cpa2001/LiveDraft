"""Locate and verify saved evaluation artifacts without models or judge calls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path

from evaluate.common import paths


def registry():
    return json.loads((paths.RESULTS_ROOT / "index.json").read_text(encoding="utf-8"))


def verify_campaign(campaign_id):
    campaign = next(item for item in registry()["campaigns"] if item["id"] == campaign_id)
    manifest = json.loads(paths.resolve_recorded(campaign["manifest"]).read_text())
    inventory = paths.resolve_recorded(manifest["inventory"])
    if hashlib.sha256(inventory.read_bytes()).hexdigest() != manifest["inventory_sha256"]:
        raise ValueError("artifact inventory checksum mismatch")
    with gzip.open(inventory, "rt", encoding="utf-8") as stream:
        entries = [json.loads(line) for line in stream]

    def check(entry):
        target = paths.resolve_recorded(entry["destination"])
        if entry["type"] == "directory":
            return None
        if entry["type"] == "symlink":
            ok = target.is_symlink() and os.readlink(target) == entry["link_target"]
        else:
            ok = target.is_file() and not target.is_symlink() and target.stat().st_size == entry["size"]
            if ok:
                digest = hashlib.sha256()
                with target.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                ok = digest.hexdigest() == entry["sha256"]
        return None if ok else entry["destination"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        failures = [failure for failure in pool.map(check, entries) if failure]
    return dict(campaign=campaign_id, passed=not failures,
                files=sum(entry["type"] != "directory" for entry in entries),
                failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List frozen campaigns and their manifests")
    locate = commands.add_parser("locate", help="Resolve a current or historical path")
    locate.add_argument("path")
    verify = commands.add_parser("verify", help="Hash a campaign's results and supporting artifacts")
    verify.add_argument("campaign")
    verify.add_argument("--out", type=Path, help="JSON report; defaults to the verification store")
    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps(registry()["campaigns"], ensure_ascii=False, indent=2))
    elif args.command == "locate":
        print(paths.resolve_recorded(args.path))
    else:
        result = verify_campaign(args.campaign)
        check = "integrity-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = args.out or paths.evaluation_artifact_dir("verification", args.campaign, check) / "report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dict(result, report=str(out)), ensure_ascii=False))
        if not result["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
