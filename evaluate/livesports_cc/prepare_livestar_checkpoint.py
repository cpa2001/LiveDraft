#!/usr/bin/env python3
"""Build an immutable LiveStar-8B snapshot from worktree code + original weights."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

from evaluate import REPO_ROOT as ROOT

from evaluate.livesports_cc.artifacts import atomic_write_json
from evaluate.livesports_cc.protocol import ProtocolError, sha256_file


CODE_FILES = (
    "config.json",
    "configuration_livestar_chat.py",
    "configuration_livestar_llm.py",
    "configuration_livestar_vit.py",
    "modeling_livestar_chat.py",
    "modeling_livestar_llm.py",
    "modeling_livestar_vit.py",
    "conversation.py",
    "tokenization_internlm2.py",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
    "model.safetensors.index.json",
)


def _same_file(left: Path, right: Path) -> bool:
    if not left.exists() or not right.exists():
        return False
    return sha256_file(left) == sha256_file(right)


def _copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)


def _hardlink_or_copy(src: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.is_symlink():
            raise ProtocolError("refusing existing symlink %s" % dest)
        if sha256_file(src) != sha256_file(dest):
            raise ProtocolError("refusing to overwrite different content: %s" % dest)
        return "reused"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    try:
        os.link(src, tmp)
        method = "hardlink"
    except OSError:
        shutil.copy2(src, tmp)
        method = "copy"
    os.replace(tmp, dest)
    if dest.is_symlink():
        raise ProtocolError("snapshot must not contain symlinks: %s" % dest)
    return method


def weight_names(index_path: Path):
    index = json.loads(index_path.read_text(encoding="utf-8"))
    names = sorted(set(index["weight_map"].values()))
    if not names:
        raise ProtocolError("empty weight map in %s" % index_path)
    return names


def snapshot_identity(out: Path, code_files, weight_files) -> dict:
    files = {}
    for name in list(code_files) + list(weight_files):
        files[name] = sha256_file(out / name)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-source", required=True)
    parser.add_argument("--weights-source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    code_src = Path(args.code_source).resolve()
    weight_src = Path(args.weights_source).resolve()
    out = Path(args.out).resolve()
    if not code_src.is_dir() or not weight_src.is_dir():
        raise SystemExit("code-source and weights-source must be directories")
    missing_code = [name for name in CODE_FILES if not (code_src / name).is_file()]
    if missing_code:
        raise SystemExit("code-source missing: %s" % missing_code)
    weights = weight_names(code_src / "model.safetensors.index.json")
    missing_w = [name for name in weights if not (weight_src / name).is_file()]
    if missing_w:
        raise SystemExit("weights-source missing: %s" % missing_w)

    manifest_path = out / "snapshot_manifest.json"
    planned_code = {name: sha256_file(code_src / name) for name in CODE_FILES}
    planned_weights = {name: sha256_file(weight_src / name) for name in weights}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (existing.get("code_sha256") == planned_code
                and existing.get("weight_sha256") == planned_weights
                and existing.get("files") == snapshot_identity(out, CODE_FILES, weights)):
            print(json.dumps({"reused": True, "out": str(out)}, indent=2))
            return
        raise SystemExit(
            "existing snapshot %s has different hashes; refuse overwrite" % out
        )

    out.mkdir(parents=True, exist_ok=True)
    methods = {}
    for name in CODE_FILES:
        dest = out / name
        if dest.exists() and not _same_file(code_src / name, dest):
            raise SystemExit("refusing to overwrite different code file %s" % dest)
        _copy_file(code_src / name, dest)
        if dest.is_symlink():
            raise SystemExit("snapshot must not contain symlinks: %s" % dest)
        methods[name] = "copy"
    for name in weights:
        methods[name] = _hardlink_or_copy(weight_src / name, out / name)
    files = snapshot_identity(out, CODE_FILES, weights)
    record = {
        "code_source": str(code_src),
        "weights_source": str(weight_src),
        "code_sha256": planned_code,
        "weight_sha256": planned_weights,
        "files": files,
        "methods": methods,
        "note": (
            "remote code, config, tokenizer, and index from the code source; "
            "safetensors hardlinked (or copied) from the original LiveStar weights"
        ),
    }
    atomic_write_json(manifest_path, record)
    print(json.dumps({"reused": False, "out": str(out), "n_files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
