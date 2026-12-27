"""CPU tests for LiveDraft runtime patch verification and preparation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREPARE_PATH = (
    ROOT / "integrations" / "vllm_livestar" / "prepare_temporal_runtime.py"
)
PATCH_PATH = ROOT / "integrations" / "runtime_patches" / "livedraft-vllm.patch"
MANIFEST_PATH = ROOT / "integrations" / "runtime_patches" / "manifest.json"


def _load_prepare():
    spec = importlib.util.spec_from_file_location(
        "livedraft_prepare_temporal_runtime", PREPARE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _livedraft_entry() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return next(
        row for row in manifest["runtimes"] if row["name"] == "livedraft"
    )


def _init_lf_repo(repo: pathlib.Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "ci@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "CI"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "core.autocrlf", "false"],
        check=True,
    )


def _git_stdout(repo: pathlib.Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
    )
    return proc.stdout.decode("utf-8").strip()


def test_load_verified_patch_accepts_crlf_checkout(
    tmp_path: pathlib.Path,
) -> None:
    prepare = _load_prepare()
    canonical = prepare.canonical_patch_bytes(PATCH_PATH.read_bytes())
    crlf_patch = tmp_path / "livedraft-vllm.patch"
    crlf_patch.write_bytes(canonical.replace(b"\n", b"\r\n"))
    verified = prepare.load_verified_patch(crlf_patch, _livedraft_entry())
    assert verified == canonical


def test_load_verified_patch_rejects_content_change(
    tmp_path: pathlib.Path,
) -> None:
    prepare = _load_prepare()
    canonical = prepare.canonical_patch_bytes(PATCH_PATH.read_bytes())
    tampered = tmp_path / "livedraft-vllm.patch"
    tampered.write_bytes(canonical + b"\n# tampered\n")
    with pytest.raises(ValueError, match="does not match its manifest"):
        prepare.load_verified_patch(tampered, _livedraft_entry())


def test_load_verified_patch_rejects_lone_cr(
    tmp_path: pathlib.Path,
) -> None:
    prepare = _load_prepare()
    canonical = prepare.canonical_patch_bytes(PATCH_PATH.read_bytes())
    lone_cr = tmp_path / "livedraft-vllm.patch"
    lone_cr.write_bytes(canonical.replace(b"\n", b"\r", 1))
    with pytest.raises(ValueError, match="does not match its manifest"):
        prepare.load_verified_patch(lone_cr, _livedraft_entry())


def test_apply_canonical_patch_accepts_crlf_source(
    tmp_path: pathlib.Path,
) -> None:
    prepare = _load_prepare()
    repo = tmp_path / "repo"
    _init_lf_repo(repo)
    target = repo / "hello.txt"
    target.write_bytes(b"line1\nline2\n")
    subprocess.run(["git", "-C", str(repo), "add", "hello.txt"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True
    )

    lf_patch = (
        b"diff --git a/hello.txt b/hello.txt\n"
        b"--- a/hello.txt\n"
        b"+++ b/hello.txt\n"
        b"@@ -1,2 +1,3 @@\n"
        b" line1\n"
        b" line2\n"
        b"+line3\n"
    )
    canonical = prepare.canonical_patch_bytes(lf_patch.replace(b"\n", b"\r\n"))
    prepare.apply_canonical_patch(repo, canonical, "hello.patch")
    assert target.read_bytes() == b"line1\nline2\nline3\n"


def _build_mock_upstream_and_patch(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, str, str, pathlib.Path, pathlib.Path, bytes]:
    """Create a tiny local mock vLLM repo and a CRLF synthetic patch."""
    origin = tmp_path / "mock-origin"
    _init_lf_repo(origin)

    spec_file = origin / "vllm" / "config" / "speculative.py"
    spec_file.parent.mkdir(parents=True, exist_ok=True)
    spec_file.write_bytes(
        b"class SpeculativeConfig:\n"
        b"    method = 'ngram'\n"
        b"    num_tokens = 4\n"
    )
    test_file = origin / "tests" / "test_dummy.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_bytes(b"def test_ok():\n    assert True\n")

    subprocess.run(["git", "-C", str(origin), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-q", "-m", "base"], check=True
    )
    base_rev = _git_stdout(origin, "rev-parse", "HEAD")

    # Build a 2-file unified diff spanning core-spec-decode and upstream-tests.
    spec_file.write_bytes(
        b"class SpeculativeConfig:\n"
        b"    method = 'ngram'\n"
        b"    num_tokens = 4\n"
        b"    temporal_lookup = False\n"
    )
    test_file.write_bytes(
        b"def test_ok():\n    assert True\n    assert 1 == 1\n"
    )
    diff_proc = subprocess.run(
        ["git", "-C", str(origin), "diff", "HEAD"],
        capture_output=True,
        check=True,
    )
    canonical_patch = diff_proc.stdout
    assert b"\r\n" not in canonical_patch

    subprocess.run(
        ["git", "-C", str(origin), "checkout", "-q", "--", "."], check=True
    )

    # Create a second commit with shifted top context to exercise --three-way.
    spec_file.write_bytes(
        b"# shifted upstream header\n"
        b"class SpeculativeConfig:\n"
        b"    method = 'ngram'\n"
        b"    num_tokens = 4\n"
    )
    subprocess.run(["git", "-C", str(origin), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(origin), "commit", "-q", "-m", "shift"], check=True
    )
    shifted_rev = _git_stdout(origin, "rev-parse", "HEAD")

    patch_root = tmp_path / "runtime_patches"
    patch_root.mkdir()
    patch_file = patch_root / "livedraft-vllm.patch"
    # Store as CRLF on disk to simulate Windows core.autocrlf=true checkout.
    patch_file.write_bytes(canonical_patch.replace(b"\n", b"\r\n"))

    manifest_path = patch_root / "manifest.json"
    manifest = {
        "schema_version": 1,
        "runtimes": [
            {
                "name": "livedraft",
                "upstream_commit": base_rev,
                "patch": "livedraft-vllm.patch",
                "patch_sha256": hashlib.sha256(canonical_patch).hexdigest(),
                "patch_bytes": len(canonical_patch),
                "changed_tracked_files": [
                    "tests/test_dummy.py",
                    "vllm/config/speculative.py",
                ],
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return (
        origin,
        base_rev,
        shifted_rev,
        patch_root,
        manifest_path,
        canonical_patch,
    )


def test_prepare_native_and_full_keep_lf_checkout(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare = _load_prepare()
    origin, base_rev, _, patch_root, manifest_path, _ = (
        _build_mock_upstream_and_patch(tmp_path)
    )
    monkeypatch.setattr(prepare, "PATCH_ROOT", patch_root)
    monkeypatch.setattr(prepare, "MANIFEST_PATH", manifest_path)

    native_dir = tmp_path / "native-out"
    prepare.prepare(
        native_dir,
        "native",
        repository=str(origin),
        revision=base_rev,
    )
    native_spec = (native_dir / "vllm/config/speculative.py").read_bytes()
    assert b"\r\n" not in native_spec
    assert b"temporal_lookup" not in native_spec

    full_dir = tmp_path / "full-out"
    prepare.prepare(
        full_dir,
        "livedraft",
        repository=str(origin),
        revision=base_rev,
        profile="full",
        three_way=False,
    )
    full_spec = (full_dir / "vllm/config/speculative.py").read_bytes()
    full_test = (full_dir / "tests/test_dummy.py").read_bytes()
    assert b"\r\n" not in full_spec
    assert b"temporal_lookup = False\n" in full_spec
    assert b"\r\n" not in full_test
    assert b"assert 1 == 1\n" in full_test


def test_prepare_upgrade_path_uses_verified_canonical_bytes(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare = _load_prepare()
    origin, _, shifted_rev, patch_root, manifest_path, canonical = (
        _build_mock_upstream_and_patch(tmp_path)
    )
    monkeypatch.setattr(prepare, "PATCH_ROOT", patch_root)
    monkeypatch.setattr(prepare, "MANIFEST_PATH", manifest_path)

    from tools import vllm_compat  # pylint: disable=import-outside-toplevel

    seen_canonical: list[bytes | None] = []
    real_apply = vllm_compat.apply_patch

    def spy_apply(*args, **kwargs):
        seen_canonical.append(kwargs.get("canonical_bytes"))
        return real_apply(*args, **kwargs)

    monkeypatch.setattr(vllm_compat, "apply_patch", spy_apply)

    upgrade_dir = tmp_path / "upgrade-out"
    prepare.prepare(
        upgrade_dir,
        "livedraft",
        repository=str(origin),
        revision=shifted_rev,
        profile="core",
        three_way=True,
    )
    assert seen_canonical == [canonical]
    upgrade_spec = (upgrade_dir / "vllm/config/speculative.py").read_bytes()
    upgrade_test = (upgrade_dir / "tests/test_dummy.py").read_bytes()
    assert b"\r\n" not in upgrade_spec
    assert b"# shifted upstream header\n" in upgrade_spec
    assert b"temporal_lookup = False\n" in upgrade_spec
    # core profile must exclude upstream-tests
    assert b"assert 1 == 1" not in upgrade_test
