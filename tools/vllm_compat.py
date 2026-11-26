"""vLLM upstream compatibility, scoped patching, and manifest maintenance tool.

LiveDraft separates its vLLM integration into two layers:
  1. Official entry-point plugins (``vllm.endpoint_plugins`` and
     ``vllm.general_plugins``) under ``integrations/vllm_livestar*``.
  2. A minimal unified engine patch (``integrations/runtime_patches/livedraft-vllm.patch``)
     pinned to a verified upstream vLLM commit in ``manifest.json``.

This pure-Python CLI makes rebasing LiveDraft onto newer upstream vLLM releases
repeatable and auditable:
  * ``inspect``  — categorize every patched file by subsystem and verify manifest integrity.
  * ``check``    — test patch compatibility (exact + 3-way) and plugin API symbols
                   against any local upstream vLLM checkout.
  * ``apply``    — apply the full patch or a scoped subset (``runtime`` excludes
                   upstream tests; ``core`` excludes model-specific ViT/GDN hunks).
  * ``export``   — regenerate ``livedraft-vllm.patch`` and update ``manifest.json``
                   atomically after rebasing onto a new vLLM release.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PATCH_DIR = REPO_ROOT / "integrations" / "runtime_patches"
MANIFEST_PATH = PATCH_DIR / "manifest.json"
DEFAULT_PATCH_PATH = PATCH_DIR / "livedraft-vllm.patch"

PROFILES = ("full", "runtime", "core")

# Architectural subsystem classification for every file touched by the patch.
SUBSYSTEM_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("upstream-tests", ("tests/",)),
    (
        "model-qwen35-gdn",
        ("vllm/v1/attention/backends/gdn_attn.py",),
    ),
    (
        "model-qwen3vl",
        (
            "vllm/model_executor/models/qwen3_vl.py",
            "vllm/v1/attention/ops/vit_attn_wrappers.py",
        ),
    ),
    (
        "core-scheduler",
        (
            "vllm/v1/core/kv_cache_manager.py",
            "vllm/v1/core/sched/",
        ),
    ),
    (
        "core-spec-decode",
        (
            "vllm/config/",
            "vllm/entrypoints/",
            "vllm/sampling_params.py",
            "vllm/v1/engine/",
            "vllm/v1/outputs.py",
            "vllm/v1/request.py",
            "vllm/v1/sample/",
            "vllm/v1/worker/",
        ),
    ),
)

PROFILE_SUBSYSTEMS: dict[str, frozenset[str]] = {
    "full": frozenset(
        {
            "core-spec-decode",
            "core-scheduler",
            "model-qwen3vl",
            "model-qwen35-gdn",
            "upstream-tests",
            "other",
        }
    ),
    "runtime": frozenset(
        {
            "core-spec-decode",
            "core-scheduler",
            "model-qwen3vl",
            "model-qwen35-gdn",
            "other",
        }
    ),
    "core": frozenset({"core-spec-decode", "core-scheduler"}),
}

# Upstream vLLM files and symbols relied on by LiveDraft plugins.
PLUGIN_API_CONTRACTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "vllm/v1/spec_decode/ngram_proposer_gpu.py",
        ("class NgramProposerGPU",),
    ),
    (
        "vllm/entrypoints/chat_utils.py",
        ("class AsyncMultiModalItemTracker",),
    ),
    (
        "vllm/entrypoints/generate/beam_search/online.py",
        ("class BeamSearchOnlineMixin",),
    ),
    (
        "vllm/inputs/__init__.py",
        ("TokensPrompt",),
    ),
    (
        "vllm/sampling_params.py",
        ("class SamplingParams", "class BeamSearchParams"),
    ),
    (
        "vllm/v1/worker/gpu_model_runner.py",
        ("class GPUModelRunner",),
    ),
    (
        "vllm/config/speculative.py",
        ("class SpeculativeConfig",),
    ),
)


@dataclass(frozen=True)
class PatchFileSection:
    """Single-file unified diff section parsed from a git patch."""

    path: str
    subsystem: str
    content: str
    insertions: int
    deletions: int


def classify_path(rel_path: str) -> str:
    """Map an upstream vLLM relative path to its LiveDraft subsystem."""
    for subsystem, prefixes in SUBSYSTEM_RULES:
        if any(rel_path.startswith(prefix) for prefix in prefixes):
            return subsystem
    return "other"


def load_manifest(manifest_path: pathlib.Path = MANIFEST_PATH) -> dict:
    """Load the runtime patch manifest JSON."""
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_livedraft_manifest_entry(
    manifest_path: pathlib.Path = MANIFEST_PATH,
) -> dict:
    """Return the ``livedraft`` runtime entry from ``manifest.json``."""
    manifest = load_manifest(manifest_path)
    return next(
        row for row in manifest["runtimes"] if row["name"] == "livedraft"
    )


def verify_manifest_integrity(
    manifest_path: pathlib.Path = MANIFEST_PATH,
    patch_path: pathlib.Path = DEFAULT_PATCH_PATH,
) -> dict:
    """Verify patch SHA256, byte size, and tracked file list against manifest."""
    entry = get_livedraft_manifest_entry(manifest_path)
    raw = patch_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    actual_bytes = len(raw)
    sections = parse_patch(raw.decode("utf-8"))
    actual_files = sorted(sec.path for sec in sections)
    expected_files = sorted(entry["changed_tracked_files"])

    errors: list[str] = []
    if actual_sha != entry["patch_sha256"]:
        errors.append(
            f"SHA256 mismatch: expected {entry['patch_sha256']}, got {actual_sha}"
        )
    if actual_bytes != entry["patch_bytes"]:
        errors.append(
            f"Byte size mismatch: expected {entry['patch_bytes']}, got {actual_bytes}"
        )
    if actual_files != expected_files:
        errors.append(
            f"Tracked file list mismatch: manifest has {len(expected_files)}, "
            f"patch has {len(actual_files)}"
        )
    return {
        "ok": not errors,
        "upstream_commit": entry["upstream_commit"],
        "patch_sha256": actual_sha,
        "patch_bytes": actual_bytes,
        "file_count": len(actual_files),
        "errors": errors,
    }


def parse_patch(patch_text: str) -> list[PatchFileSection]:
    """Split a unified git diff into per-file sections."""
    sections: list[PatchFileSection] = []
    chunks = patch_text.splitlines(keepends=True)
    current_lines: list[str] = []
    current_path: str | None = None

    def flush() -> None:
        if current_path is None or not current_lines:
            return
        body = "".join(current_lines)
        ins = sum(
            1
            for line in current_lines
            if line.startswith("+") and not line.startswith("+++")
        )
        dels = sum(
            1
            for line in current_lines
            if line.startswith("-") and not line.startswith("---")
        )
        sections.append(
            PatchFileSection(
                path=current_path,
                subsystem=classify_path(current_path),
                content=body,
                insertions=ins,
                deletions=dels,
            )
        )

    for line in chunks:
        if line.startswith("diff --git "):
            flush()
            parts = line.strip().split()
            b_part = parts[-1]
            current_path = b_part[2:] if b_part.startswith("b/") else b_part
            current_lines = [line]
        else:
            current_lines.append(line)
    flush()
    return sections


def filter_patch(
    sections: list[PatchFileSection],
    profile: str = "full",
) -> list[PatchFileSection]:
    """Select patch sections belonging to ``profile`` (full/runtime/core)."""
    if profile not in PROFILE_SUBSYSTEMS:
        raise ValueError(
            f"Unknown profile {profile!r}; choose from {', '.join(PROFILES)}"
        )
    allowed = PROFILE_SUBSYSTEMS[profile]
    return [sec for sec in sections if sec.subsystem in allowed]


def render_patch(sections: list[PatchFileSection]) -> str:
    """Reassemble filtered sections into a unified diff string."""
    return "".join(sec.content for sec in sections)


def _git(
    vllm_dir: pathlib.Path,
    *args: str,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(vllm_dir), *args],
        input=input_text,
        text=True,
        capture_output=True,
        check=False,
    )


def check_plugin_contracts(vllm_dir: pathlib.Path) -> list[dict]:
    """Verify upstream vLLM files and symbols imported by LiveDraft plugins."""
    results: list[dict] = []
    for rel_path, symbols in PLUGIN_API_CONTRACTS:
        target = vllm_dir / rel_path
        if not target.is_file():
            results.append(
                {
                    "file": rel_path,
                    "status": "missing-file",
                    "missing_symbols": list(symbols),
                }
            )
            continue
        text = target.read_text(encoding="utf-8", errors="replace")
        missing = [sym for sym in symbols if sym not in text]
        results.append(
            {
                "file": rel_path,
                "status": "ok" if not missing else "missing-symbol",
                "missing_symbols": missing,
            }
        )
    return results


def check_compatibility(
    vllm_dir: pathlib.Path,
    profile: str = "full",
    three_way: bool = True,
    patch_path: pathlib.Path = DEFAULT_PATCH_PATH,
) -> dict:
    """Check plugin API symbols and per-file patch applicability on ``vllm_dir``."""
    vllm_dir = vllm_dir.resolve()
    head_proc = _git(vllm_dir, "rev-parse", "HEAD")
    head_commit = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
    desc_proc = _git(vllm_dir, "describe", "--tags", "--always")
    head_describe = desc_proc.stdout.strip() if desc_proc.returncode == 0 else ""

    sections = filter_patch(
        parse_patch(patch_path.read_text(encoding="utf-8")), profile
    )
    file_results: list[dict] = []
    for sec in sections:
        target = vllm_dir / sec.path
        if not target.exists():
            file_results.append(
                {
                    "path": sec.path,
                    "subsystem": sec.subsystem,
                    "status": "missing-file",
                    "detail": "target file not found in upstream checkout",
                }
            )
            continue
        exact = _git(vllm_dir, "apply", "--check", "-", input_text=sec.content)
        if exact.returncode == 0:
            file_results.append(
                {
                    "path": sec.path,
                    "subsystem": sec.subsystem,
                    "status": "clean",
                    "detail": "",
                }
            )
            continue
        if three_way:
            fuzzy = _git(
                vllm_dir,
                "apply",
                "--check",
                "--3way",
                "-",
                input_text=sec.content,
            )
            if fuzzy.returncode == 0:
                file_results.append(
                    {
                        "path": sec.path,
                        "subsystem": sec.subsystem,
                        "status": "3way-ok",
                        "detail": "applies cleanly with git apply --3way",
                    }
                )
                continue
            detail = (fuzzy.stderr or exact.stderr).strip().splitlines()[0]
        else:
            detail = exact.stderr.strip().splitlines()[0] if exact.stderr else ""
        file_results.append(
            {
                "path": sec.path,
                "subsystem": sec.subsystem,
                "status": "conflict",
                "detail": detail,
            }
        )

    plugin_contracts = check_plugin_contracts(vllm_dir)
    all_patches_ok = all(
        row["status"] in {"clean", "3way-ok"} for row in file_results
    )
    all_plugins_ok = all(row["status"] == "ok" for row in plugin_contracts)
    return {
        "vllm_dir": str(vllm_dir),
        "vllm_commit": head_commit,
        "vllm_describe": head_describe,
        "profile": profile,
        "compatible": all_patches_ok and all_plugins_ok,
        "summary": {
            "total_files": len(file_results),
            "clean": sum(r["status"] == "clean" for r in file_results),
            "three_way_ok": sum(r["status"] == "3way-ok" for r in file_results),
            "conflicts": sum(
                r["status"] in {"conflict", "missing-file"}
                for r in file_results
            ),
            "plugin_contracts_ok": all_plugins_ok,
        },
        "plugin_contracts": plugin_contracts,
        "files": file_results,
    }


def apply_patch(
    vllm_dir: pathlib.Path,
    profile: str = "full",
    three_way: bool = False,
    dry_run: bool = False,
    patch_path: pathlib.Path = DEFAULT_PATCH_PATH,
    manifest_path: pathlib.Path = MANIFEST_PATH,
) -> None:
    """Apply the full or profile-filtered LiveDraft patch to ``vllm_dir``."""
    integrity = verify_manifest_integrity(manifest_path, patch_path)
    if not integrity["ok"]:
        raise ValueError(
            "Manifest integrity check failed: " + "; ".join(integrity["errors"])
        )
    sections = filter_patch(
        parse_patch(patch_path.read_text(encoding="utf-8")), profile
    )
    patch_text = render_patch(sections)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".patch", encoding="utf-8", delete=True
    ) as tmp:
        tmp.write(patch_text)
        tmp.flush()
        flags = ["apply"]
        if dry_run:
            flags.append("--check")
        if three_way:
            flags.append("--3way")
        flags.append(tmp.name)
        proc = _git(vllm_dir.resolve(), *flags)
        if proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(flags)} failed:\n{proc.stderr.strip()}"
            )


def export_rebased_patch(
    vllm_dir: pathlib.Path,
    patch_path: pathlib.Path = DEFAULT_PATCH_PATH,
    manifest_path: pathlib.Path = MANIFEST_PATH,
    update_manifest: bool = False,
) -> dict:
    """Export ``git diff HEAD`` from a rebased vLLM checkout and refresh manifest."""
    vllm_dir = vllm_dir.resolve()
    head = _git(vllm_dir, "rev-parse", "HEAD")
    if head.returncode != 0:
        raise RuntimeError(f"Not a git repository: {vllm_dir}")
    upstream_commit = head.stdout.strip()

    diff_proc = _git(vllm_dir, "diff", "--binary", "HEAD")
    if diff_proc.returncode != 0 or not diff_proc.stdout.strip():
        raise RuntimeError("No tracked diff found against HEAD in vllm_dir")

    patch_bytes = diff_proc.stdout.encode("utf-8")
    sections = parse_patch(diff_proc.stdout)
    tracked_files = sorted(sec.path for sec in sections)
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    if update_manifest:
        patch_path.write_bytes(patch_bytes)
        manifest = load_manifest(manifest_path)
        for row in manifest["runtimes"]:
            row["upstream_commit"] = upstream_commit
            if row["name"] == "livedraft":
                row["patch_sha256"] = patch_sha
                row["patch_bytes"] = len(patch_bytes)
                row["changed_tracked_files"] = tracked_files
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    return {
        "upstream_commit": upstream_commit,
        "patch_sha256": patch_sha,
        "patch_bytes": len(patch_bytes),
        "changed_tracked_files": tracked_files,
        "updated": update_manifest,
    }


def _print_inspect(as_json: bool) -> int:
    integrity = verify_manifest_integrity()
    sections = parse_patch(DEFAULT_PATCH_PATH.read_text(encoding="utf-8"))
    by_sub: dict[str, list[dict]] = {}
    for sec in sections:
        by_sub.setdefault(sec.subsystem, []).append(
            {
                "path": sec.path,
                "insertions": sec.insertions,
                "deletions": sec.deletions,
            }
        )
    payload = {"manifest": integrity, "subsystems": by_sub}
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        status = "OK" if integrity["ok"] else "FAILED"
        print(
            f"Manifest integrity: {status} "
            f"(upstream={integrity['upstream_commit'][:12]}, "
            f"files={integrity['file_count']}, bytes={integrity['patch_bytes']})"
        )
        for sub, items in by_sub.items():
            ins = sum(i["insertions"] for i in items)
            dels = sum(i["deletions"] for i in items)
            print(f"\n[{sub}] ({len(items)} files, +{ins}/-{dels})")
            for item in items:
                print(
                    f"  - {item['path']} (+{item['insertions']}/-{item['deletions']})"
                )
    return 0 if integrity["ok"] else 1


def _print_check(report: dict, as_json: bool) -> int:
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        s = report["summary"]
        verdict = "COMPATIBLE" if report["compatible"] else "NEEDS REBASE"
        print(
            f"vLLM compatibility ({report['profile']}): {verdict}\n"
            f"  checkout: {report['vllm_describe']} ({report['vllm_commit'][:12]})\n"
            f"  patches : {s['clean']} clean, {s['three_way_ok']} 3-way, "
            f"{s['conflicts']} conflicts / {s['total_files']} files\n"
            f"  plugins : {'all contracts OK' if s['plugin_contracts_ok'] else 'CONTRACT MISMATCH'}"
        )
        for row in report["plugin_contracts"]:
            if row["status"] != "ok":
                print(
                    f"  [plugin {row['status']}] {row['file']}: "
                    f"missing {row['missing_symbols']}"
                )
        for row in report["files"]:
            if row["status"] != "clean":
                print(
                    f"  [{row['status']}] ({row['subsystem']}) {row['path']}"
                    + (f" — {row['detail']}" if row["detail"] else "")
                )
    return 0 if report["compatible"] else 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for LiveDraft vLLM compatibility & upgrade workflows."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser(
        "inspect", help="Verify manifest integrity and list patch subsystems"
    )
    p_inspect.add_argument("--json", action="store_true")

    p_check = sub.add_parser(
        "check", help="Check patch and plugin compatibility against a vLLM checkout"
    )
    p_check.add_argument("--vllm-dir", type=pathlib.Path, required=True)
    p_check.add_argument("--profile", choices=PROFILES, default="runtime")
    p_check.add_argument(
        "--no-three-way", action="store_true", help="Require exact context match"
    )
    p_check.add_argument("--json", action="store_true")

    p_apply = sub.add_parser(
        "apply", help="Apply full or scoped LiveDraft patch to a vLLM checkout"
    )
    p_apply.add_argument("--vllm-dir", type=pathlib.Path, required=True)
    p_apply.add_argument("--profile", choices=PROFILES, default="full")
    p_apply.add_argument("--three-way", action="store_true")
    p_apply.add_argument("--dry-run", action="store_true")

    p_export = sub.add_parser(
        "export",
        help="Regenerate patch and manifest.json after rebasing onto a new vLLM commit",
    )
    p_export.add_argument("--vllm-dir", type=pathlib.Path, required=True)
    p_export.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write updated patch and manifest.json in place",
    )

    args = parser.parse_args(argv)
    if args.command == "inspect":
        return _print_inspect(as_json=args.json)
    if args.command == "check":
        report = check_compatibility(
            args.vllm_dir,
            profile=args.profile,
            three_way=not args.no_three_way,
        )
        return _print_check(report, as_json=args.json)
    if args.command == "apply":
        apply_patch(
            args.vllm_dir,
            profile=args.profile,
            three_way=args.three_way,
            dry_run=args.dry_run,
        )
        mode = "dry-run succeeded" if args.dry_run else "applied cleanly"
        print(f"LiveDraft patch ({args.profile}) {mode} on {args.vllm_dir}")
        return 0
    if args.command == "export":
        info = export_rebased_patch(
            args.vllm_dir, update_manifest=args.update_manifest
        )
        print(json.dumps(info, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
