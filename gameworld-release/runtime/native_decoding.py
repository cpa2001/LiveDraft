"""Exact native message rendering shared by runtime replay and LiveStar decisions."""
from pathlib import Path


def prepare_request(engine, payload, image_paths, label_ids=()):
    from backends.qwen3vl_frames import MERGE_SIZE
    from backends.qwen3vl_prompt import expand_image_pads
    from backends.qwen3vl_vllm import EnginePrompt
    frames = tuple(engine.load_frame(Path(path)) for path in image_paths)
    text = engine.processor.apply_chat_template(payload['messages'], tokenize=False,
        add_generation_prompt=True, **payload.get('chat_template_kwargs', {'enable_thinking': False}))
    raw = tuple(engine.tokenizer(text).input_ids)
    expanded = tuple(engine.tokenizer(expand_image_pads(text, [f.grid for f in frames], MERGE_SIZE)).input_ids)
    labels = tuple(label_ids)
    if len(expanded)+len(labels) >= engine.max_model_len:
        raise ValueError('Native request exceeds context budget')
    return EnginePrompt(raw+labels, expanded+labels, frames,
        (len(expanded), len(expanded)+len(labels)) if labels else None,
        (len(raw), len(raw)+len(labels)) if labels else None)
