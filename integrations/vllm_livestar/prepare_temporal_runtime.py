"""Clone upstream vLLM and apply the LiveDraft runtime patch.

By default, this script checks out the pinned upstream commit recorded in
``integrations/runtime_patches/manifest.json`` and verifies the patch SHA256
before applying it. Pass ``--revision <tag-or-commit>`` with ``--profile
runtime --three-way`` to bind LiveDraft onto a newer upstream vLLM release.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PATCH_ROOT = pathlib.Path(__file__).resolve().parents[1] / "runtime_patches"
MANIFEST_PATH = PATCH_ROOT / "manifest.json"


def _load_pinned_revision() -> str:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entry = next(
        row for row in manifest["runtimes"] if row["name"] == "livedraft"
    )
    return entry["upstream_commit"]


REVISION = _load_pinned_revision()


def prepare(
    target: pathlib.Path,
    runtime: str,
    repository: str = "https://github.com/vllm-project/vllm.git",
    revision: str | None = None,
    profile: str = "full",
    three_way: bool = False,
) -> None:
    """Create a fresh standalone vLLM checkout and optionally apply the patch."""
    if runtime not in {"livedraft", "native"}:
        raise ValueError("runtime must be livedraft or native")
    if profile not in {"full", "runtime", "core"}:
        raise ValueError("profile must be full, runtime, or core")
    if target.exists():
        raise ValueError(
            "target must not exist; choose a fresh server-local path"
        )
    target_rev = revision or REVISION
    patch = (
        None if runtime == "native" else PATCH_ROOT / "livedraft-vllm.patch"
    )
    if patch is not None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        entry = next(
            row for row in manifest["runtimes"] if row["patch"] == patch.name
        )
        if (
            hashlib.sha256(patch.read_bytes()).hexdigest()
            != entry["patch_sha256"]
        ):
            raise ValueError("runtime patch does not match its manifest")

    subprocess.run(
        [
            "git",
            "clone",
            "--no-local",
            "--no-hardlinks",
            "--no-checkout",
            repository,
            str(target),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(target), "checkout", "--detach", target_rev],
        check=True,
    )
    if patch is not None:
        if profile == "full" and not three_way:
            for options in (("--check",), ()):
                subprocess.run(
                    ["git", "-C", str(target), "apply", *options, str(patch)],
                    check=True,
                )
        else:
            sys.path.insert(0, str(REPO_ROOT))
            from tools import vllm_compat  # pylint: disable=import-outside-toplevel

            vllm_compat.apply_patch(
                target,
                profile=profile,
                three_way=three_way,
                dry_run=False,
                patch_path=patch,
                manifest_path=MANIFEST_PATH,
            )
    print(target.resolve())


def main() -> None:
    """Prepare sources only; leave wheel compilation to the target environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=pathlib.Path, required=True)
    parser.add_argument(
        "--runtime",
        choices=("livedraft", "native"),
        required=True,
    )
    parser.add_argument(
        "--repository", default="https://github.com/vllm-project/vllm.git"
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional upstream vLLM tag, branch, or commit (defaults to manifest pin)",
    )
    parser.add_argument(
        "--profile",
        choices=("full", "runtime", "core"),
        default="full",
        help="Patch scope: full (paper exact), runtime (no upstream tests), core (model-agnostic)",
    )
    parser.add_argument(
        "--three-way",
        action="store_true",
        help="Use git apply --3way when targeting a newer upstream vLLM revision",
    )
    args = parser.parse_args()
    prepare(
        args.target,
        args.runtime,
        args.repository,
        revision=args.revision,
        profile=args.profile,
        three_way=args.three_way,
    )


if __name__ == "__main__":
    main()
