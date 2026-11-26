"""Source and game identity for checkouts and installed packages."""

import dataclasses
import hashlib
import importlib.metadata
import pathlib
import subprocess


@dataclasses.dataclass(frozen=True)
class SourceIdentity:
    """Identity of the installed package or source checkout."""

    version: str
    git_commit: str | None


def identify(root: pathlib.Path) -> SourceIdentity:
    """Returns checkout identity or the installed distribution version."""
    commit = None
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            commit = result.stdout.strip()
    try:
        version = importlib.metadata.version("gameworld")
    except importlib.metadata.PackageNotFoundError:
        version = "0.1.0"
    return SourceIdentity(version, commit)


def game_identity(root: pathlib.Path) -> dict[str, str]:
    """Returns the identity of the configured external game repository."""

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    actual = git("rev-parse", "HEAD")
    return {
        "commit": actual,
        "remote": git("remote", "get-url", "origin"),
    }


def livestar_sources() -> dict[str, str]:
    """Records installed client Python sources without a checkout layout."""
    distribution = importlib.metadata.distribution("livedraft")
    return {
        str(path): hashlib.sha256(
            distribution.locate_file(path).read_bytes()
        ).hexdigest()
        for path in distribution.files or ()
        if str(path).endswith(".py")
    }
