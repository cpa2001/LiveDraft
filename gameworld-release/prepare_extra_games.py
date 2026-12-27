"""Assemble supplemental GameWorld games 35-37 from pinned upstream repos."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.request

DEFAULT_PATCH_ROOT = (
    pathlib.Path(__file__).resolve().parent / "patches" / "extra_games"
)


def load_manifest(
    patch_root: pathlib.Path = DEFAULT_PATCH_ROOT,
) -> dict[str, Any]:
    """Load and return the extra-games patch manifest."""
    return json.loads(
        (patch_root / "manifest.json").read_text(encoding="utf-8")
    )


def canonical_lf_bytes(data: bytes) -> bytes:
    """Return LF canonical bytes; Git may rewrite newlines on checkout."""
    return data.replace(b"\r\n", b"\n")


def load_game_api_template(
    patch_root: pathlib.Path,
    manifest: dict[str, Any],
) -> str:
    """Load and verify the shared game_api.js template."""
    rel = manifest.get("game_api_template")
    if not isinstance(rel, str) or not rel:
        raise ValueError("Manifest is missing game_api_template")
    tmpl_path = patch_root / rel
    if not tmpl_path.is_file():
        raise FileNotFoundError(f"Template missing: {tmpl_path}")
    data = canonical_lf_bytes(tmpl_path.read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest.get("game_api_sha256"):
        raise ValueError("game_api template SHA256 does not match manifest")
    text = data.decode("utf-8")
    if "__GAME_ID__" not in text:
        raise ValueError("game_api template is missing __GAME_ID__")
    return text


def load_verified_patch(
    patch_root: pathlib.Path,
    entry: dict[str, Any],
) -> tuple[pathlib.Path, bytes]:
    """Verify patch size/SHA256 on LF canonical bytes and return them."""
    patch_name = entry.get("patch")
    if not isinstance(patch_name, str) or not patch_name:
        raise ValueError("Manifest game entry is missing a patch filename")
    patch_path = patch_root / patch_name
    if not patch_path.is_file():
        raise FileNotFoundError(f"Patch file does not exist: {patch_path}")
    data = canonical_lf_bytes(patch_path.read_bytes())
    expected_bytes = entry.get("patch_bytes")
    if expected_bytes is not None and len(data) != int(expected_bytes):
        raise ValueError("Extra-game patch byte size does not match manifest")
    digest = hashlib.sha256(data).hexdigest()
    if digest != entry.get("patch_sha256"):
        raise ValueError("Extra-game patch SHA256 does not match manifest")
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


def _checkout_local(
    upstream: pathlib.Path,
    work: pathlib.Path,
    commit: str,
) -> None:
    """Fetch refs from a local clone and detach at the pinned commit."""
    if not upstream.is_dir():
        raise FileNotFoundError(f"Upstream repository missing: {upstream}")
    has_commit = subprocess.run(
        [
            "git",
            "-C",
            str(upstream),
            "cat-file",
            "-e",
            f"{commit}^{{commit}}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if has_commit.returncode != 0:
        raise ValueError(f"Commit {commit} not found in {upstream}")
    work.mkdir(parents=True, exist_ok=False)
    subprocess.run(["git", "-C", str(work), "init", "-q"], check=True)
    refspecs = [
        "+refs/heads/*:refs/remotes/upstream/heads/*",
        "+refs/remotes/*:refs/remotes/upstream/remotes/*",
        "+HEAD:refs/remotes/upstream/HEAD",
    ]
    subprocess.run(
        [
            "git",
            "-C",
            str(work),
            "fetch",
            "-q",
            "--no-tags",
            "--update-shallow",
            str(upstream),
        ]
        + refspecs,
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(work),
            "-c",
            "core.autocrlf=false",
            "checkout",
            "-q",
            "--detach",
            commit,
        ],
        check=True,
    )


def _checkout_remote(
    repository: str,
    work: pathlib.Path,
    commit: str,
) -> None:
    """Clone upstream repository and detach at the pinned commit."""
    subprocess.run(
        [
            "git",
            "clone",
            "--no-local",
            "--no-hardlinks",
            "--no-checkout",
            repository,
            str(work),
        ],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(work),
            "-c",
            "core.autocrlf=false",
            "checkout",
            "-q",
            "--detach",
            commit,
        ],
        check=True,
    )


def _fetch_extra_download(
    spec: dict[str, Any],
    dest: pathlib.Path,
    *,
    local_override: pathlib.Path | None = None,
) -> None:
    """Read or download a pinned auxiliary asset and verify its checksum."""
    expected_sha = str(spec["sha256"])
    expected_bytes = int(spec["bytes"])
    data: bytes | None = None

    if local_override is not None:
        if not local_override.is_file():
            raise FileNotFoundError(
                f"Local override file does not exist: {local_override}"
            )
        data = local_override.read_bytes()
    else:
        last_error: Exception | None = None
        for url in spec.get("urls", ()):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "livedraft-prepare/1.0"}
                )
                with urllib.request.urlopen(req, timeout=30) as response:
                    data = response.read()
                break
            except Exception as exc:
                last_error = exc
        if data is None:
            raise RuntimeError(
                f"Failed to download {spec['filename']}: {last_error}"
            ) from last_error

    if len(data) != expected_bytes:
        raise ValueError(
            f"Size mismatch for {spec['filename']}: "
            f"expected {expected_bytes}, got {len(data)}"
        )
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha:
        raise ValueError(
            f"SHA256 mismatch for {spec['filename']}: "
            f"expected {expected_sha}, got {digest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def _copy_game_tree(
    work: pathlib.Path,
    dest: pathlib.Path,
    entry: dict[str, Any],
) -> None:
    """Copy patched browser assets from the upstream worktree into dest."""
    subdir = entry.get("subdir")
    excludes = set(entry.get("exclude_files", ()))
    src_root = work / subdir if subdir else work
    if not src_root.is_dir():
        raise FileNotFoundError(
            f"Expected source directory missing: {src_root}"
        )

    dest.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(src_root).as_posix()
        if ".git" in item.relative_to(work).parts or rel in excludes:
            continue
        out_path = dest.joinpath(*_validate_relative(rel).parts)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, out_path)

    for rel in entry.get("root_copy_files", ()):
        parsed = _validate_relative(rel)
        src = work.joinpath(*parsed.parts)
        if not src.is_file():
            raise FileNotFoundError(f"Missing root_copy_files entry: {src}")
        out_path = dest.joinpath(*parsed.parts)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_path)


def prepare_games(
    games_root: pathlib.Path,
    *,
    games: Sequence[str] | None = None,
    upstream_dir: pathlib.Path | None = None,
    jquery_path: pathlib.Path | None = None,
    force: bool = False,
    patch_root: pathlib.Path = DEFAULT_PATCH_ROOT,
) -> dict[str, str]:
    """Assemble supplemental games 35-37 under <games_root>/benchmark/."""
    manifest = load_manifest(patch_root)
    catalog = manifest.get("games", {})
    selected = list(games) if games is not None else sorted(catalog)
    for game_id in selected:
        if game_id not in catalog:
            raise ValueError(f"Unknown supplemental game: {game_id}")

    api_template = load_game_api_template(patch_root, manifest)
    verified_patches = {
        game_id: load_verified_patch(patch_root, catalog[game_id])
        for game_id in selected
    }

    bench_root = games_root.resolve() / "benchmark"
    for game_id in selected:
        dest = (bench_root / game_id).resolve()
        dest.relative_to(bench_root)
        if dest.exists() and not force:
            raise FileExistsError(
                f"Destination already exists (pass --force): {dest}"
            )

    results: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = pathlib.Path(tmp)
        for game_id in selected:
            entry = catalog[game_id]
            patch_path, patch_bytes = verified_patches[game_id]
            work = tmp_root / game_id
            commit = str(entry["commit"])
            if upstream_dir is not None:
                _checkout_local(upstream_dir / game_id, work, commit)
            else:
                _checkout_remote(str(entry["repository"]), work, commit)

            apply_canonical_patch(work, patch_bytes, patch_path.name)

            dest = (bench_root / game_id).resolve()
            dest.relative_to(bench_root)
            if dest.exists():
                shutil.rmtree(dest)
            _copy_game_tree(work, dest, entry)

            api_rendered = api_template.replace("__GAME_ID__", game_id)
            (dest / "game_api.js").write_text(
                api_rendered, encoding="utf-8", newline="\n"
            )

            for dl in entry.get("extra_downloads", ()):
                filename = str(dl["filename"])
                override = (
                    jquery_path if filename == "jquery.min.js" else None
                )
                _fetch_extra_download(
                    dl,
                    dest.joinpath(*_validate_relative(filename).parts),
                    local_override=override,
                )

            results[game_id] = str(dest)

    return results


def main() -> int:
    """CLI entry point for assembling supplemental games 35-37."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games-root", type=pathlib.Path, required=True)
    parser.add_argument("--games", nargs="+", default=None)
    parser.add_argument("--upstream-dir", type=pathlib.Path, default=None)
    parser.add_argument("--jquery-path", type=pathlib.Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepared = prepare_games(
        args.games_root,
        games=args.games,
        upstream_dir=args.upstream_dir,
        jquery_path=args.jquery_path,
        force=args.force,
    )
    print(json.dumps(prepared, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
