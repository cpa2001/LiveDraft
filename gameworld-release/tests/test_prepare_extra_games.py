"""CPU-only tests for supplemental GameWorld games 35-37 preparation."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import tempfile
import unittest

import prepare_extra_games

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXTRA_PATCH_ROOT = ROOT / "patches" / "extra_games"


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
    """Write a file, stage it, commit it, and return its commit SHA."""
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", rel)
    _git(repo, "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


class PrepareExtraGamesTests(unittest.TestCase):
    """Validate extra-game manifests, checksums, and offline assembly."""

    def test_manifest_checksums_and_template(self) -> None:
        manifest = prepare_extra_games.load_manifest(EXTRA_PATCH_ROOT)
        self.assertEqual(manifest["schema_version"], 1)
        template = prepare_extra_games.load_game_api_template(
            EXTRA_PATCH_ROOT, manifest
        )
        self.assertIn("__GAME_ID__", template)
        games = manifest["games"]
        self.assertEqual(
            set(games), {"35_columns", "36_dr-mario", "37_puyo-puyo"}
        )
        for game_id, entry in games.items():
            with self.subTest(game_id=game_id):
                patch = prepare_extra_games.verify_patch(
                    EXTRA_PATCH_ROOT, entry
                )
                self.assertTrue(patch.is_file())

    def test_prepare_extra_games_offline_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            upstream_dir = tmp_path / "upstream"

            # Synthetic repo A: subdir='www' + root_copy_files=['LICENSE.md']
            repo_a = upstream_dir / "35_columns"
            repo_a.mkdir(parents=True)
            _git(repo_a, "init", "-q")
            _git(repo_a, "config", "user.email", "test@example.com")
            _git(repo_a, "config", "user.name", "Test")
            _git(repo_a, "config", "core.autocrlf", "false")
            _commit_file(repo_a, "LICENSE.md", "MIT\n", "license")
            commit_a = _commit_file(
                repo_a, "www/index.html", "<html>base</html>\n", "init www"
            )

            # Synthetic repo B: root layout + exclude_files + extra_downloads
            repo_b = upstream_dir / "37_puyo-puyo"
            repo_b.mkdir(parents=True)
            _git(repo_b, "init", "-q")
            _git(repo_b, "config", "user.email", "test@example.com")
            _git(repo_b, "config", "user.name", "Test")
            _git(repo_b, "config", "core.autocrlf", "false")
            _commit_file(repo_b, "bundle.js.map", "{}\n", "sourcemap")
            commit_b = _commit_file(
                repo_b, "index.html", "<html>puyo</html>\n", "init puyo"
            )

            # Build synthetic patches
            patch_dir = tmp_path / "patches"
            patch_dir.mkdir()
            (repo_a / "www/index.html").write_text(
                "<html>patched-cols</html>\n", encoding="utf-8", newline="\n"
            )
            patch_a = (_git(repo_a, "diff", "--no-ext-diff") + "\n").encode(
                "utf-8"
            )
            _git(repo_a, "checkout", "-q", "--", "www/index.html")

            (repo_b / "index.html").write_text(
                "<html>patched-puyo</html>\n", encoding="utf-8", newline="\n"
            )
            patch_b = (_git(repo_b, "diff", "--no-ext-diff") + "\n").encode(
                "utf-8"
            )
            _git(repo_b, "checkout", "-q", "--", "index.html")

            # Write CRLF working copies while pinning canonical LF digests.
            (patch_dir / "a.patch").write_bytes(
                patch_a.replace(b"\n", b"\r\n")
            )
            (patch_dir / "b.patch").write_bytes(
                patch_b.replace(b"\n", b"\r\n")
            )

            api_bytes = b'const gameId = "__GAME_ID__";\n'
            (patch_dir / "game_api.js.in").write_bytes(
                api_bytes.replace(b"\n", b"\r\n")
            )

            jq_bytes = b"/*! jQuery v2.2.4 */\n"
            jq_path = tmp_path / "jquery-2.2.4.min.js"
            jq_path.write_bytes(jq_bytes)

            manifest = {
                "schema_version": 1,
                "game_api_template": "game_api.js.in",
                "game_api_sha256": hashlib.sha256(api_bytes).hexdigest(),
                "games": {
                    "35_columns": {
                        "repository": "https://invalid.example/a.git",
                        "commit": commit_a,
                        "patch": "a.patch",
                        "patch_sha256": hashlib.sha256(patch_a).hexdigest(),
                        "patch_bytes": len(patch_a),
                        "subdir": "www",
                        "root_copy_files": ["LICENSE.md"],
                        "exclude_files": [],
                        "extra_downloads": [],
                    },
                    "37_puyo-puyo": {
                        "repository": "https://invalid.example/b.git",
                        "commit": commit_b,
                        "patch": "b.patch",
                        "patch_sha256": hashlib.sha256(patch_b).hexdigest(),
                        "patch_bytes": len(patch_b),
                        "subdir": None,
                        "root_copy_files": [],
                        "exclude_files": ["bundle.js.map"],
                        "extra_downloads": [
                            {
                                "filename": "jquery.min.js",
                                "urls": [],
                                "sha256": hashlib.sha256(
                                    jq_bytes
                                ).hexdigest(),
                                "bytes": len(jq_bytes),
                            }
                        ],
                    },
                },
            }
            (patch_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8", newline="\n"
            )

            games_root = tmp_path / "games_root"
            res = prepare_extra_games.prepare_games(
                games_root,
                upstream_dir=upstream_dir,
                jquery_path=jq_path,
                patch_root=patch_dir,
            )
            self.assertEqual(set(res), {"35_columns", "37_puyo-puyo"})

            dir_a = games_root / "benchmark/35_columns"
            self.assertEqual(
                (dir_a / "index.html").read_text(encoding="utf-8"),
                "<html>patched-cols</html>\n",
            )
            self.assertEqual(
                (dir_a / "LICENSE.md").read_text(encoding="utf-8"), "MIT\n"
            )
            self.assertEqual(
                (dir_a / "game_api.js").read_text(encoding="utf-8"),
                'const gameId = "35_columns";\n',
            )

            dir_b = games_root / "benchmark/37_puyo-puyo"
            self.assertEqual(
                (dir_b / "index.html").read_text(encoding="utf-8"),
                "<html>patched-puyo</html>\n",
            )
            self.assertFalse((dir_b / "bundle.js.map").exists())
            self.assertEqual((dir_b / "jquery.min.js").read_bytes(), jq_bytes)
            self.assertEqual(
                (dir_b / "game_api.js").read_text(encoding="utf-8"),
                'const gameId = "37_puyo-puyo";\n',
            )

            # Reject existing destination unless force=True
            with self.assertRaises(FileExistsError):
                prepare_extra_games.prepare_games(
                    games_root,
                    upstream_dir=upstream_dir,
                    jquery_path=jq_path,
                    patch_root=patch_dir,
                )
            prepare_extra_games.prepare_games(
                games_root,
                games=["37_puyo-puyo"],
                upstream_dir=upstream_dir,
                jquery_path=jq_path,
                force=True,
                patch_root=patch_dir,
            )

            # Reject tampered patch and tampered game_api.js.in
            (patch_dir / "a.patch").write_bytes(patch_a + b"\n# tampered\n")
            with self.assertRaises(ValueError):
                prepare_extra_games.verify_patch(
                    patch_dir, manifest["games"]["35_columns"]
                )
            (patch_dir / "a.patch").write_bytes(patch_a)

            (patch_dir / "game_api.js.in").write_bytes(
                api_bytes + b"// tampered\n"
            )
            with self.assertRaises(ValueError):
                prepare_extra_games.load_game_api_template(patch_dir, manifest)
            (patch_dir / "game_api.js.in").write_bytes(api_bytes)

            # Reject corrupted jquery_path
            bad_jq = tmp_path / "bad_jq.js"
            bad_jq.write_bytes(b"wrong" + b"!" * (len(jq_bytes) - 5))
            with self.assertRaises(ValueError):
                prepare_extra_games.prepare_games(
                    games_root,
                    games=["37_puyo-puyo"],
                    upstream_dir=upstream_dir,
                    jquery_path=bad_jq,
                    force=True,
                    patch_root=patch_dir,
                )


if __name__ == "__main__":
    unittest.main()
