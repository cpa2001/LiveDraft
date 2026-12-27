"""CPU unit tests for LiveDraft's vLLM compatibility and upgrade tooling."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess

import pytest

from tools import vllm_compat


def _init_lf_mock_vllm(repo: pathlib.Path) -> pathlib.Path:
    """Create a synthetic LF git repo satisfying all plugin API contracts."""
    repo.mkdir()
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

    for rel_path, symbols in vllm_compat.PLUGIN_API_CONTRACTS:
        p = repo / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(
            f"{sym}:\n    pass" if sym.startswith("class ") else sym
            for sym in symbols
        )
        p.write_bytes((body + "\n").encode("utf-8"))

    target_file = repo / "vllm" / "config" / "speculative.py"
    target_file.write_bytes(
        b"class SpeculativeConfig:\n    method = 'ngram'\n"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True
    )
    return target_file


def _write_mini_manifest(
    manifest_path: pathlib.Path,
    canonical_bytes: bytes,
    changed_files: list[str],
    upstream_commit: str = "0" * 40,
) -> None:
    payload = {
        "schema_version": 1,
        "runtimes": [
            {
                "name": "livedraft",
                "upstream_commit": upstream_commit,
                "patch": "mini.patch",
                "patch_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
                "patch_bytes": len(canonical_bytes),
                "changed_tracked_files": changed_files,
            }
        ],
    }
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")


def test_manifest_integrity_matches_shipped_patch() -> None:
    """Shipped patch must match manifest SHA256, bytes, and files."""
    report = vllm_compat.verify_manifest_integrity()
    assert report["ok"], report["errors"]
    assert report["file_count"] == 24
    assert report["patch_bytes"] > 0


def test_manifest_integrity_accepts_crlf_checkout(
    tmp_path: pathlib.Path,
) -> None:
    """A Git CRLF checkout of the pinned patch must still match the manifest."""
    canonical = vllm_compat.canonical_patch_bytes(
        vllm_compat.DEFAULT_PATCH_PATH.read_bytes()
    )
    crlf_patch = tmp_path / "livedraft-vllm.patch"
    crlf_patch.write_bytes(canonical.replace(b"\n", b"\r\n"))
    report = vllm_compat.verify_manifest_integrity(patch_path=crlf_patch)
    assert report["ok"], report["errors"]
    assert report["patch_bytes"] == len(canonical)


def test_manifest_integrity_rejects_content_change(
    tmp_path: pathlib.Path,
) -> None:
    """Newline canonicalization must not hide a real patch edit."""
    canonical = vllm_compat.canonical_patch_bytes(
        vllm_compat.DEFAULT_PATCH_PATH.read_bytes()
    )
    tampered = tmp_path / "livedraft-vllm.patch"
    tampered.write_bytes(canonical + b"\n# tampered\n")
    report = vllm_compat.verify_manifest_integrity(patch_path=tampered)
    assert report["ok"] is False


def test_manifest_integrity_rejects_lone_cr_and_mixed_endings(
    tmp_path: pathlib.Path,
) -> None:
    """Lone CR or mixed endings not canonicalizing to the pin must fail."""
    canonical = vllm_compat.canonical_patch_bytes(
        vllm_compat.DEFAULT_PATCH_PATH.read_bytes()
    )
    lone_cr = tmp_path / "lone_cr.patch"
    lone_cr.write_bytes(canonical.replace(b"\n", b"\r", 1))
    report = vllm_compat.verify_manifest_integrity(patch_path=lone_cr)
    assert report["ok"] is False

    mixed = tmp_path / "mixed.patch"
    mixed.write_bytes(b"\r" + canonical.replace(b"\n", b"\r\n"))
    mixed_report = vllm_compat.verify_manifest_integrity(patch_path=mixed)
    assert mixed_report["ok"] is False


def test_manifest_integrity_fails_closed_on_bad_utf8(
    tmp_path: pathlib.Path,
) -> None:
    """Invalid UTF-8 bytes must return ok=False with an error, never raise."""
    bad_bytes = b"\xff\xfe\x00not-utf8\n"
    bad_patch = tmp_path / "bad.patch"
    bad_patch.write_bytes(bad_bytes)

    # Against the real manifest (SHA256 + byte size + UTF-8 errors).
    report = vllm_compat.verify_manifest_integrity(patch_path=bad_patch)
    assert report["ok"] is False
    assert any("SHA256" in err for err in report["errors"])
    assert any("Byte size" in err for err in report["errors"])
    assert any("UTF-8" in err for err in report["errors"])

    # Even if SHA256 and byte size match, invalid UTF-8 still fails closed.
    manifest = tmp_path / "manifest.json"
    _write_mini_manifest(manifest, bad_bytes, [])
    matched_report = vllm_compat.verify_manifest_integrity(
        manifest_path=manifest, patch_path=bad_patch
    )
    assert matched_report["ok"] is False
    assert any("UTF-8" in err for err in matched_report["errors"])


def test_patch_classification_and_profile_filtering() -> None:
    """Every patched file must classify cleanly and filter across profiles."""
    shipped = vllm_compat.canonical_patch_bytes(
        vllm_compat.DEFAULT_PATCH_PATH.read_bytes()
    ).decode("utf-8")
    sections = vllm_compat.parse_patch(shipped)
    assert len(sections) == 24
    assert all(sec.subsystem != "other" for sec in sections)

    full = vllm_compat.filter_patch(sections, "full")
    runtime = vllm_compat.filter_patch(sections, "runtime")
    core = vllm_compat.filter_patch(sections, "core")

    assert len(full) == 24
    assert len(runtime) == 16
    assert all(not sec.path.startswith("tests/") for sec in runtime)
    assert len(core) == 13
    assert all(
        sec.subsystem in {"core-spec-decode", "core-scheduler"}
        for sec in core
    )

    rebuilt_full = vllm_compat.render_patch(full)
    assert rebuilt_full == shipped


def test_check_and_apply_on_synthetic_lf_git_repo(
    tmp_path: pathlib.Path,
) -> None:
    """Verify check_compatibility and apply_patch against an LF mock repo."""
    repo = tmp_path / "mock-vllm"
    target_file = _init_lf_mock_vllm(repo)
    original_bytes = target_file.read_bytes()
    assert b"\r\n" not in original_bytes

    mini_lf = (
        b"diff --git a/vllm/config/speculative.py "
        b"b/vllm/config/speculative.py\n"
        b"--- a/vllm/config/speculative.py\n"
        b"+++ b/vllm/config/speculative.py\n"
        b"@@ -1,2 +1,3 @@\n"
        b" class SpeculativeConfig:\n"
        b"     method = 'ngram'\n"
        b"+    temporal_lookup = False\n"
    )
    lf_patch = tmp_path / "mini_lf.patch"
    lf_patch.write_bytes(mini_lf)
    crlf_patch = tmp_path / "mini_crlf.patch"
    crlf_patch.write_bytes(mini_lf.replace(b"\n", b"\r\n"))

    manifest_path = tmp_path / "manifest.json"
    _write_mini_manifest(
        manifest_path, mini_lf, ["vllm/config/speculative.py"]
    )

    # Both LF and CRLF copies must report clean on an LF mock repo on Windows.
    for candidate in (lf_patch, crlf_patch):
        report = vllm_compat.check_compatibility(
            repo, profile="core", three_way=True, patch_path=candidate
        )
        assert report["compatible"] is True
        assert report["summary"]["clean"] == 1
        assert report["summary"]["conflicts"] == 0
        assert report["summary"]["plugin_contracts_ok"] is True

    # Negative cases: tampered content and lone CR must fail before applying.
    tampered = tmp_path / "tampered.patch"
    tampered.write_bytes(mini_lf + b"+    extra = 1\n")
    with pytest.raises(ValueError, match="Manifest integrity check failed"):
        vllm_compat.apply_patch(
            repo,
            profile="core",
            dry_run=False,
            patch_path=tampered,
            manifest_path=manifest_path,
        )

    lone_cr = tmp_path / "lone_cr.patch"
    lone_cr.write_bytes(mini_lf.replace(b"\n", b"\r", 1))
    with pytest.raises(ValueError, match="Manifest integrity check failed"):
        vllm_compat.apply_patch(
            repo,
            profile="core",
            dry_run=False,
            patch_path=lone_cr,
            manifest_path=manifest_path,
        )
    assert target_file.read_bytes() == original_bytes

    # dry_run on CRLF copy succeeds without modifying working tree.
    vllm_compat.apply_patch(
        repo,
        profile="core",
        dry_run=True,
        patch_path=crlf_patch,
        manifest_path=manifest_path,
    )
    assert target_file.read_bytes() == original_bytes

    # Real apply on CRLF copy applies cleanly and preserves LF bytes.
    vllm_compat.apply_patch(
        repo,
        profile="core",
        dry_run=False,
        patch_path=crlf_patch,
        manifest_path=manifest_path,
    )
    patched_bytes = target_file.read_bytes()
    assert b"\r\n" not in patched_bytes
    assert patched_bytes == (
        b"class SpeculativeConfig:\n"
        b"    method = 'ngram'\n"
        b"    temporal_lookup = False\n"
    )

    # export_rebased_patch captures raw bytes from git diff --binary HEAD.
    exported = vllm_compat.export_rebased_patch(
        repo,
        patch_path=tmp_path / "exported.patch",
        manifest_path=manifest_path,
        update_manifest=False,
    )
    assert exported["changed_tracked_files"] == ["vllm/config/speculative.py"]
    assert exported["patch_bytes"] > 0
