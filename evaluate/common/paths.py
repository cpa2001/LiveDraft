"""Where shared inputs and experiment results live. Everything else imports these.

RESULTS_ROOT   experiment outputs, the one results store   LIVESTAR_RESULTS    default <repo>/eval_result
OMNISTAR_ROOT  OmniStar-RNG frames and ground truth         LIVESTAR_OMNISTAR   default <repo>/OmniStar-RNG
JUDGE_ENV      judge API key file                           LIVESTAR_JUDGE_ENV  default <repo>/.env

"""
from __future__ import annotations
import os
import hashlib
import json
from functools import lru_cache
from pathlib import Path, PurePosixPath

from evaluate import REPO_ROOT


def _root(env, default):
    value = os.environ.get(env)
    return Path(value).expanduser() if value else default


RESULTS_ROOT = _root("LIVESTAR_RESULTS", REPO_ROOT / "eval_result")
ARTIFACTS_ROOT = _root("LIVESTAR_EVAL_ARTIFACTS", REPO_ROOT / "artifacts" / "evaluation")
OMNISTAR_ROOT = _root("LIVESTAR_OMNISTAR", REPO_ROOT / "OmniStar-RNG")
JUDGE_ENV = _root("LIVESTAR_JUDGE_ENV", REPO_ROOT / ".env")


def _valid_location(text):
    if not isinstance(text, str):
        return False
    path = PurePosixPath(text)
    return (not path.is_absolute() and ".." not in path.parts
            and (text.startswith("eval_result/")
                 or text.startswith("artifacts/evaluation/")))


def _relative_location(path):
    """Return a safe store-relative location, if one was supplied."""
    text = str(path)
    if text.startswith(("eval_result/", "artifacts/evaluation/")):
        return text
    for root, prefix in ((RESULTS_ROOT, "eval_result/"),
                         (ARTIFACTS_ROOT, "artifacts/evaluation/")):
        try:
            return prefix + Path(path).relative_to(root).as_posix()
        except ValueError:
            pass
    return None


@lru_cache(maxsize=4)
def _read_redirects(filename, mtime_ns, size):
    index = json.loads(Path(filename).read_text(encoding="utf-8"))
    if index.get("schema_version") != 1:
        raise ValueError("unsupported artifact index schema")
    redirects = index.get("redirects", {})
    if not isinstance(redirects, dict) or any(
        not _valid_location(source) or not _valid_location(target)
        for source, target in redirects.items()
    ):
        raise ValueError("artifact redirects must be safe repository-relative locations")
    return redirects


def _redirects():
    index = RESULTS_ROOT / "index.json"
    try:
        info = index.stat()
    except FileNotFoundError:
        return {}
    return _read_redirects(str(index), info.st_mtime_ns, info.st_size)


def resolve_recorded(path, *, source_repo=None):
    """Resolve a result or verification path through its optional index."""
    del source_repo  # Kept for callers that used the pre-release API.
    relative = _relative_location(path)
    if relative is None:
        return Path(path)
    redirects, seen = _redirects(), set()
    while True:
        if relative in seen or len(seen) >= 32:
            raise ValueError("cycle in artifact redirects: " + relative)
        seen.add(relative)
        parts = relative.split("/")
        match = next(("/".join(parts[:n]) for n in range(len(parts), 0, -1)
                      if "/".join(parts[:n]) in redirects), None)
        if match is None:
            break
        relative = redirects[match] + relative[len(match):]
    if relative.startswith("eval_result/"):
        return RESULTS_ROOT / relative[len("eval_result/"):]
    return ARTIFACTS_ROOT / relative[len("artifacts/evaluation/"):]


def evaluation_artifact_dir(category, campaign, execution):
    """Directory for new verification, operational, smoke or cache outputs."""
    if category not in {"verification", "operations", "smoke", "cache"}:
        raise ValueError("unknown evaluation artifact category")
    for component in (campaign, execution):
        if not component or component in {".", ".."} or Path(component).name != component:
            raise ValueError("artifact identifiers must be single path components")
    return ARTIFACTS_ROOT / category / campaign / execution


def verification_output(source, check_name, filename="validation.json"):
    """Route a check beside its campaign in the separate verification store."""
    source = resolve_recorded(source).absolute()
    try:
        relative = source.relative_to(RESULTS_ROOT.absolute())
    except ValueError:
        identity = source.parent.name + "-" + hashlib.sha256(str(source).encode()).hexdigest()[:12]
        return evaluation_artifact_dir("verification", identity, check_name) / filename
    parts = relative.parts
    if len(parts) < 3:
        raise ValueError("expected eval_result/<benchmark>/<campaign>/<input>")
    return evaluation_artifact_dir("verification", parts[1], check_name).joinpath(*parts[2:-1], filename)
