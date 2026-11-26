"""CPU unit tests for LiveDraft's vLLM compatibility and upgrade tooling."""

from __future__ import annotations

import pathlib
import subprocess

from tools import vllm_compat


def test_manifest_integrity_matches_shipped_patch() -> None:
    """Shipped livedraft-vllm.patch must match manifest SHA256, bytes, and files."""
    report = vllm_compat.verify_manifest_integrity()
    assert report["ok"], report["errors"]
    assert report["file_count"] == 24
    assert report["patch_bytes"] > 0


def test_patch_classification_and_profile_filtering() -> None:
    """Every patched file must classify cleanly and filter across profiles."""
    sections = vllm_compat.parse_patch(
        vllm_compat.DEFAULT_PATCH_PATH.read_text(encoding="utf-8")
    )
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
    assert rebuilt_full == vllm_compat.DEFAULT_PATCH_PATH.read_text(
        encoding="utf-8"
    )


def test_check_and_apply_on_synthetic_git_repo(tmp_path: pathlib.Path) -> None:
    """Verify check_compatibility and apply_patch against a local git repo."""
    repo = tmp_path / "mock-vllm"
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

    # Create minimal plugin contract files + one target file for a custom patch
    for rel_path, symbols in vllm_compat.PLUGIN_API_CONTRACTS:
        p = repo / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(f"{sym}:\n    pass" if sym.startswith("class ") else sym for sym in symbols)
        p.write_text(body + "\n", encoding="utf-8")

    target_file = repo / "vllm" / "config" / "speculative.py"
    target_file.write_text(
        "class SpeculativeConfig:\n    method = 'ngram'\n", encoding="utf-8"
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True
    )

    # Create a tiny valid unified diff targeting vllm/config/speculative.py
    patch_file = tmp_path / "mini.patch"
    patch_file.write_text(
        "diff --git a/vllm/config/speculative.py b/vllm/config/speculative.py\n"
        "--- a/vllm/config/speculative.py\n"
        "+++ b/vllm/config/speculative.py\n"
        "@@ -1,2 +1,3 @@\n"
        " class SpeculativeConfig:\n"
        "     method = 'ngram'\n"
        "+    temporal_lookup = False\n",
        encoding="utf-8",
    )

    report = vllm_compat.check_compatibility(
        repo, profile="core", three_way=True, patch_path=patch_file
    )
    assert report["compatible"] is True
    assert report["summary"]["clean"] == 1
    assert report["summary"]["conflicts"] == 0
    assert report["summary"]["plugin_contracts_ok"] is True
