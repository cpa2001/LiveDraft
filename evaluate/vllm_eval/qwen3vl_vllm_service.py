"""Client tools for a separately started official vllm serve.

Model loading lives in ``shell/scripts/qwen3vl_vllm_service.sh serve``.
This module only talks to that HTTP service.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import REPO_ROOT as ROOT

from backends.vllm_http import CONNECT_HINT, DEFAULT_BASE_URL, EngineCache, VLLMHttpClient


def _reject_state_dir(argv):
    if any(item == "--state-dir" or item.startswith("--state-dir=") for item in argv):
        raise SystemExit(
            "--state-dir is a historical resident-socket path and is not read. "
            "Start official vllm serve and pass --vllm-base-url.")


def _client(args):
    client = VLLMHttpClient(args.vllm_base_url, timeout=getattr(args, "vllm_timeout", 600))
    client.connect()
    return client


def main():
    _reject_state_dir(sys.argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "cache.clear", "run"):
        child = sub.add_parser(command)
        child.add_argument("--vllm-base-url", default=os.environ.get("VLLM_BASE_URL", DEFAULT_BASE_URL))
        child.add_argument("--vllm-timeout", type=float, default=600)
        if command == "run":
            child.add_argument("script", help="evaluate.<package>.<module>, or its .py path")
            child.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "status":
        info = _client(args).info
        print(json.dumps(info, indent=2))
        return
    if args.command == "cache.clear":
        client = _client(args)
        row = EngineCache(client).clear("cli")
        print(json.dumps(row, indent=2))
        return
    target = args.script
    if target.endswith(".py"):
        try:
            target = ".".join(Path(target).resolve().relative_to(ROOT).with_suffix("").parts)
        except ValueError:
            target = ""
    if not target.startswith("evaluate."):
        raise SystemExit("only repository evaluate.* modules are accepted")
    argv = list(args.argv)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if "--vllm-base-url" not in argv:
        argv = ["--vllm-base-url", args.vllm_base_url] + argv
    # The caller's working directory is kept, so relative paths in argv mean what they meant.
    path = os.environ.get("PYTHONPATH")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + (os.pathsep + path if path else ""))
    raise SystemExit(subprocess.call([sys.executable, "-m", target] + argv, env=env))


if __name__ == "__main__":
    main()
