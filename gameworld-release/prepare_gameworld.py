"""Prepare standalone Ours or Native GameWorld workspaces from upstream."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any

DEFAULT_REPOSITORY = "https://github.com/gameworld-project/gameworld.git"
DEFAULT_BRANCH = "fine-control-400-steps-202608"
DEFAULT_REVISION = "d550661ee1eface31a023181d79d03f070a68084"
RELEASE_ROOT = pathlib.Path(__file__).resolve().parent
PATCH_ROOT = RELEASE_ROOT / "patches"


def load_manifest(patch_root: pathlib.Path = PATCH_ROOT) -> dict[str, Any]:
    """Load and return the GameWorld patch manifest."""
    manifest_path = patch_root / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def canonical_lf_bytes(data: bytes) -> bytes:
    """Return LF canonical bytes; Git may rewrite newlines on checkout."""
    return data.replace(b"\r\n", b"\n")


def load_verified_patch(
    patch_root: pathlib.Path,
    entry: dict[str, Any],
) -> tuple[pathlib.Path, bytes]:
    """Verify patch size/SHA256 on LF canonical bytes and return them."""
    patch_name = entry.get("patch")
    if not isinstance(patch_name, str) or not patch_name:
        raise ValueError("Manifest mode entry is missing a patch filename")
    patch_path = patch_root / patch_name
    if not patch_path.is_file():
        raise FileNotFoundError(f"Patch file does not exist: {patch_path}")
    data = canonical_lf_bytes(patch_path.read_bytes())
    expected_bytes = entry.get("patch_bytes")
    if expected_bytes is not None and len(data) != int(expected_bytes):
        raise ValueError("GameWorld patch byte size does not match manifest")
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry.get("patch_sha256"):
        raise ValueError("GameWorld patch SHA256 does not match manifest")
    return patch_path, data


def verify_patch(
    patch_root: pathlib.Path,
    entry: dict[str, Any],
) -> pathlib.Path:
    """Verify patch size and SHA256 digest against the manifest entry."""
    patch_path, _ = load_verified_patch(patch_root, entry)
    return patch_path


def apply_canonical_patch(
    target: pathlib.Path,
    canonical: bytes,
    patch_name: str,
) -> None:
    """Apply canonical LF patch bytes to ``target`` with ``git apply``."""
    canonical = canonical_lf_bytes(canonical)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_patch = pathlib.Path(tmp) / patch_name
        tmp_patch.write_bytes(canonical)
        for options in (("--check",), ()):
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(target),
                    "-c",
                    "core.autocrlf=false",
                    "apply",
                    *options,
                    str(tmp_patch),
                ],
                check=True,
            )


def _validate_relative(rel: str) -> pathlib.PurePosixPath:
    """Reject empty, absolute, or escaping relative paths."""
    if not rel:
        raise ValueError("Relative path must not be empty")
    parsed = pathlib.PurePosixPath(rel)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"Unsafe relative path in manifest: {rel}")
    return parsed


def _checkout_from_local(
    upstream: pathlib.Path,
    target: pathlib.Path,
    revision: str,
) -> None:
    """Fetch all refs from a local clone and detach at the pinned revision."""
    if not upstream.is_dir():
        raise FileNotFoundError(
            f"Upstream repository does not exist: {upstream}"
        )
    has_commit = subprocess.run(
        [
            "git",
            "-C",
            str(upstream),
            "cat-file",
            "-e",
            f"{revision}^{{commit}}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if has_commit.returncode != 0:
        raise ValueError(
            f"Revision {revision} not found in {upstream}; fetch branch "
            f"{DEFAULT_BRANCH} without --depth 1."
        )
    target.mkdir(parents=True, exist_ok=False)
    subprocess.run(["git", "-C", str(target), "init", "-q"], check=True)
    refspecs = [
        "+refs/heads/*:refs/remotes/upstream/heads/*",
        "+refs/remotes/*:refs/remotes/upstream/remotes/*",
        "+HEAD:refs/remotes/upstream/HEAD",
    ]
    subprocess.run(
        ["git", "-C", str(target), "fetch", "-q", "--no-tags", str(upstream)]
        + refspecs,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(target),
            "-c",
            "core.autocrlf=false",
            "checkout",
            "-q",
            "--detach",
            revision,
        ],
        check=True,
    )


def _checkout_from_remote(
    repository: str,
    branch: str,
    target: pathlib.Path,
    revision: str,
) -> None:
    """Clone the specified upstream branch and checkout the pinned revision."""
    subprocess.run(
        [
            "git",
            "clone",
            "--no-local",
            "--no-hardlinks",
            "--no-checkout",
            "--branch",
            branch,
            repository,
            str(target),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(target),
            "-c",
            "core.autocrlf=false",
            "checkout",
            "-q",
            "--detach",
            revision,
        ],
        check=True,
    )


def _copy_entry(
    release_root: pathlib.Path,
    target: pathlib.Path,
    src_rel: str,
    dst_rel: str,
    *,
    allow_overwrite: bool,
) -> None:
    """Copy one release file into target with overwrite guard."""
    src_posix = _validate_relative(src_rel)
    dst_posix = _validate_relative(dst_rel)
    src = release_root.joinpath(*src_posix.parts)
    dst = target.joinpath(*dst_posix.parts)
    if not src.is_file():
        raise FileNotFoundError(f"Release overlay file missing: {src}")
    if not allow_overwrite and dst.exists():
        raise FileExistsError(
            f"Overlay target unexpectedly exists in upstream: {dst_rel}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _apply_overlays(
    release_root: pathlib.Path,
    target: pathlib.Path,
    entry: dict[str, Any],
) -> None:
    """Copy mode-specific overwrites and new overlay files into target."""
    overwrite_pairs: list[tuple[str, str]] = []
    for rel in entry.get("overwrite_files", ()):
        overwrite_pairs.append((rel, rel))
    for src_rel, dst_rel in entry.get("overwrite_map", {}).items():
        overwrite_pairs.append((src_rel, dst_rel))

    overlay_pairs: list[tuple[str, str]] = []
    for rel in entry.get("overlay_files", ()):
        overlay_pairs.append((rel, rel))
    for src_rel, dst_rel in entry.get("overlay_map", {}).items():
        overlay_pairs.append((src_rel, dst_rel))

    for src_rel, dst_rel in overlay_pairs:
        dst_posix = _validate_relative(dst_rel)
        if target.joinpath(*dst_posix.parts).exists():
            raise FileExistsError(
                f"Overlay target unexpectedly exists in upstream: {dst_rel}"
            )

    for src_rel, dst_rel in overwrite_pairs:
        _copy_entry(
            release_root, target, src_rel, dst_rel, allow_overwrite=True
        )
    for src_rel, dst_rel in overlay_pairs:
        _copy_entry(
            release_root, target, src_rel, dst_rel, allow_overwrite=False
        )


def prepare(
    target: pathlib.Path,
    mode: str,
    *,
    upstream: pathlib.Path | None = None,
    repository: str = DEFAULT_REPOSITORY,
    revision: str | None = None,
    branch: str = DEFAULT_BRANCH,
    release_root: pathlib.Path = RELEASE_ROOT,
    patch_root: pathlib.Path = PATCH_ROOT,
) -> pathlib.Path:
    """Assemble an isolated Ours or Native GameWorld workspace at target."""
    if mode not in {"ours", "native"}:
        raise ValueError("mode must be 'ours' or 'native'")
    if target.exists():
        raise ValueError("target must not exist; choose a fresh directory")

    manifest = load_manifest(patch_root)
    modes = manifest.get("modes", {})
    if mode not in modes:
        raise ValueError(f"Mode {mode!r} is missing from manifest")
    entry = modes[mode]
    pinned_revision = revision or str(
        manifest.get("upstream_commit", DEFAULT_REVISION)
    )
    patch_path, patch_bytes = load_verified_patch(patch_root, entry)

    if upstream is not None:
        _checkout_from_local(upstream, target, pinned_revision)
    else:
        _checkout_from_remote(repository, branch, target, pinned_revision)

    apply_canonical_patch(target, patch_bytes, patch_path.name)

    _apply_overlays(release_root, target, entry)
    return target.resolve()


def main() -> int:
    """CLI entry point for preparing Ours or Native GameWorld trees."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=pathlib.Path, required=True)
    parser.add_argument("--mode", choices=("ours", "native"), required=True)
    parser.add_argument("--upstream", type=pathlib.Path, default=None)
    parser.add_argument("--repository", default=DEFAULT_REPOSITORY)
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    prepared = prepare(
        args.target,
        args.mode,
        upstream=args.upstream,
        repository=args.repository,
        revision=args.revision,
        branch=args.branch,
    )
    print(prepared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
