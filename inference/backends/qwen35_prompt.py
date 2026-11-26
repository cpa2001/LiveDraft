"""Qwen3.5-specific chat-template strategy.

Separates whether thinking is allowed from whether the template emits
thinking markers. Phase 1 is non-thinking: generation and scoring both call
``apply_chat_template(..., enable_thinking=False)`` and accept the official
empty thinking prefix. The client submits token IDs, so this local template
is the one that must take effect.
"""
import hashlib
import json
from pathlib import Path

from .qwen3vl_prompt import AnswerPolicy

OFFICIAL_EMPTY_THINK_SUFFIX = "assistant\n<think>\n\n</think>\n\n"
ENABLE_THINKING = False


def policy_from_processor(processor):
    return AnswerPolicy.from_processor(processor, enable_thinking=False)


def template_fingerprint_text(processor):
    """Same definition as the resident plugin's ``chat_template_sha256``."""
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
        tokenize=False, add_generation_prompt=True)


def generation_prefix_text(processor):
    """The generation prefix this backend actually submits."""
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)


def checkpoint_identity(model_path, processor):
    path = Path(model_path)
    files = (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    )
    digest = hashlib.sha256()
    present = []
    for name in files:
        fp = path / name
        if fp.is_file():
            digest.update(fp.read_bytes())
            present.append(name)
    config = {}
    config_path = path / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
    vision = config.get("vision_config") or {}
    image_processor = getattr(processor, "image_processor", None)
    tokenizer = getattr(processor, "tokenizer", None)
    return {
        "model_type": config.get("model_type"),
        "architectures": list(config.get("architectures") or ()),
        "revision_sha256": digest.hexdigest(),
        "revision_files": present,
        "processor_class": type(processor).__name__,
        "tokenizer_class": type(tokenizer).__name__ if tokenizer is not None else None,
        "image_processor_class": type(image_processor).__name__ if image_processor is not None else None,
        "patch_size": getattr(image_processor, "patch_size", vision.get("patch_size")),
        "merge_size": getattr(image_processor, "merge_size", vision.get("spatial_merge_size")),
    }
