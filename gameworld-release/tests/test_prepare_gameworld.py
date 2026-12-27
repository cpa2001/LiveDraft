"""CPU-only tests for de-vendored GameWorld preparation and manifests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import tempfile
import unittest

import prepare_gameworld

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCH_ROOT = ROOT / "patches"


def _git(repo: pathlib.Path, *args: str) -> str:
    """Run git in repo and return stdout."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _commit_file(repo: pathlib.Path, rel: str, content: str, msg: str) -> str:
    """Write a file, stage it, commit it, and return the commit SHA."""
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", rel)
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class PrepareGameWorldTests(unittest.TestCase):
    """Validate patch checksums, manifest completeness, and offline assembly."""

    def test_manifest_checksums_and_sources_exist(self) -> None:
        manifest = prepare_gameworld.load_manifest(PATCH_ROOT)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(
            manifest["upstream_commit"], prepare_gameworld.DEFAULT_REVISION
        )
        modes = manifest["modes"]
        self.assertEqual(set(modes), {"ours", "native"})

        for mode_name, entry in modes.items():
            with self.subTest(mode=mode_name):
                patch_path = prepare_gameworld.verify_patch(PATCH_ROOT, entry)
                self.assertTrue(patch_path.is_file())
                for rel in entry.get("overwrite_files", ()):
                    self.assertTrue((ROOT / rel).is_file(), rel)
                for rel in entry.get("overlay_files", ()):
                    self.assertTrue((ROOT / rel).is_file(), rel)
                for src_rel in entry.get("overwrite_map", {}):
                    self.assertTrue((ROOT / src_rel).is_file(), src_rel)
                for src_rel in entry.get("overlay_map", {}):
                    self.assertTrue((ROOT / src_rel).is_file(), src_rel)

    def test_prepare_rejects_existing_target_and_missing_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            existing = tmp_path / "existing"
            existing.mkdir()
            with self.assertRaises(ValueError):
                prepare_gameworld.prepare(existing, "ours")

            upstream = tmp_path / "upstream"
            upstream.mkdir()
            _git(upstream, "init", "-q")
            _git(upstream, "config", "user.email", "test@example.com")
            _git(upstream, "config", "user.name", "Test")
            _commit_file(upstream, "README.md", "upstream\n", "init")

            with self.assertRaises(ValueError):
                prepare_gameworld.prepare(
                    tmp_path / "out",
                    "ours",
                    upstream=upstream,
                    revision="0" * 40,
                )

    def test_prepare_ours_and_native_end_to_end_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            origin = tmp_path / "origin"
            origin.mkdir()
            _git(origin, "init", "-q")
            _git(origin, "config", "user.email", "test@example.com")
            _git(origin, "config", "user.name", "Test")
            _git(origin, "config", "core.autocrlf", "false")
            _commit_file(origin, "main.py", "print('main')\n", "init")
            branch = "fine-control-400-steps-202608"
            _git(origin, "checkout", "-q", "-b", branch)
            _commit_file(
                origin, "pyproject.toml", "[project]\nname='gw'\n", "p"
            )
            pinned = _commit_file(
                origin,
                "agents/mm_agents/qwen3_vl_general/models.yaml",
                "base: 1\n",
                "models",
            )
            _git(origin, "checkout", "-q", "main")

            # Simulate a user clone that only checked out default branch;
            # fine-control commit lives only under refs/remotes/origin/*.
            user_clone = tmp_path / "user_clone"
            subprocess.run(
                ["git", "clone", "-q", str(origin), str(user_clone)],
                check=True,
            )

            # Build synthetic patch & release overlay in temp directories.
            work = tmp_path / "diff_work"
            work.mkdir()
            _git(work, "init", "-q")
            _git(work, "config", "core.autocrlf", "false")
            _git(work, "fetch", "-q", str(origin), pinned)
            _git(work, "checkout", "-q", "--detach", pinned)
            (work / "agents/mm_agents/qwen3_vl_general/models.yaml").write_text(
                "base: 1\nours: 2\n", encoding="utf-8", newline="\n"
            )
            ours_patch = _git(work, "diff", "--no-ext-diff") + "\n"
            (work / "agents/mm_agents/qwen3_vl_general/models.yaml").write_text(
                "base: 1\nnative: 3\n", encoding="utf-8", newline="\n"
            )
            native_patch = _git(work, "diff", "--no-ext-diff") + "\n"

            rel_root = tmp_path / "release"
            patch_dir = rel_root / "patches"
            patch_dir.mkdir(parents=True)
            (rel_root / "pyproject.toml").write_text(
                "[project]\nname='ours'\n", encoding="utf-8", newline="\n"
            )
            (rel_root / "run_harness_rt.py").write_text(
                "MODE = 'ours'\n", encoding="utf-8", newline="\n"
            )
            (rel_root / "catalog/games").mkdir(parents=True)
            (rel_root / "catalog/games/35_columns.yaml").write_text(
                "id: 35\n", encoding="utf-8", newline="\n"
            )
            (rel_root / "integrations/native").mkdir(parents=True)
            (rel_root / "integrations/native/pyproject.toml").write_text(
                "[project]\nname='native'\n", encoding="utf-8", newline="\n"
            )
            (rel_root / "integrations/native/worker.py").write_text(
                "MODE = 'native'\n", encoding="utf-8", newline="\n"
            )

            ours_bytes = ours_patch.encode("utf-8")
            native_bytes = native_patch.encode("utf-8")
            # Write CRLF working copies while pinning canonical LF digests.
            (patch_dir / "ours.patch").write_bytes(
                ours_bytes.replace(b"\n", b"\r\n")
            )
            (patch_dir / "native.patch").write_bytes(
                native_bytes.replace(b"\n", b"\r\n")
            )
            manifest = {
                "schema_version": 1,
                "upstream_commit": pinned,
                "modes": {
                    "ours": {
                        "patch": "ours.patch",
                        "patch_sha256": hashlib.sha256(ours_bytes).hexdigest(),
                        "patch_bytes": len(ours_bytes),
                        "overwrite_files": ["pyproject.toml"],
                        "overlay_files": [
                            "run_harness_rt.py",
                            "catalog/games/35_columns.yaml",
                        ],
                    },
                    "native": {
                        "patch": "native.patch",
                        "patch_sha256": hashlib.sha256(
                            native_bytes
                        ).hexdigest(),
                        "patch_bytes": len(native_bytes),
                        "overwrite_map": {
                            "integrations/native/pyproject.toml": (
                                "pyproject.toml"
                            )
                        },
                        "overlay_map": {
                            "integrations/native/worker.py": "worker.py",
                            "catalog/games/35_columns.yaml": (
                                "catalog/games/35_columns.yaml"
                            ),
                        },
                    },
                },
            }
            (patch_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8", newline="\n"
            )

            ours_out = prepare_gameworld.prepare(
                tmp_path / "ours_target",
                "ours",
                upstream=user_clone,
                release_root=rel_root,
                patch_root=patch_dir,
            )
            native_out = prepare_gameworld.prepare(
                tmp_path / "native_target",
                "native",
                upstream=user_clone,
                release_root=rel_root,
                patch_root=patch_dir,
            )

            self.assertIn(
                "ours: 2",
                (
                    ours_out / "agents/mm_agents/qwen3_vl_general/models.yaml"
                ).read_text(encoding="utf-8"),
            )
            self.assertTrue((ours_out / "run_harness_rt.py").is_file())
            self.assertFalse((ours_out / "worker.py").exists())
            self.assertTrue(
                (ours_out / "catalog/games/35_columns.yaml").is_file()
            )

            self.assertIn(
                "native: 3",
                (
                    native_out
                    / "agents/mm_agents/qwen3_vl_general/models.yaml"
                ).read_text(encoding="utf-8"),
            )
            self.assertTrue((native_out / "worker.py").is_file())
            self.assertFalse((native_out / "run_harness_rt.py").exists())
            self.assertTrue(
                (native_out / "catalog/games/35_columns.yaml").is_file()
            )

            # Verify tampered patch content is still rejected.
            (patch_dir / "ours.patch").write_bytes(
                ours_bytes + b"\n# tampered\n"
            )
            with self.assertRaises(ValueError):
                prepare_gameworld.verify_patch(
                    patch_dir, manifest["modes"]["ours"]
                )
            (patch_dir / "ours.patch").write_bytes(ours_bytes)

            # Verify collision guard rejects overlaying an existing file.
            manifest["modes"]["ours"]["overlay_files"].append("main.py")
            (rel_root / "main.py").write_text(
                "collision\n", encoding="utf-8", newline="\n"
            )
            (patch_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8", newline="\n"
            )
            with self.assertRaises(FileExistsError):
                prepare_gameworld.prepare(
                    tmp_path / "collision_target",
                    "ours",
                    upstream=user_clone,
                    release_root=rel_root,
                    patch_root=patch_dir,
                )


if __name__ == "__main__":
    unittest.main()
