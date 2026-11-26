"""Backend selection for the streaming stack.

A backend supplies the model, the tokenizer, the frame loader and the two id
sets the top-k gate needs. Its `.model` satisfies the method contract of
inference/modeling_livestar_chat.py's InternVLChatModel -- chat, _score_chat,
_generate_chat, _prepare_generation_chat, _generate_prepared_chat,
extract_feature, plus .device and .language_model -- because StreamingSession
calls those by name and must not learn which backbone it stands on.

Modules are imported lazily rather than at package import time because
backbones have distinct ``transformers`` version requirements.
"""

import importlib

BACKEND_NAMES = ("livestar", "qwen3vl", "internvl3")

_MODULES = {
    "livestar": ".livestar",
    "qwen3vl": ".qwen3vl",
    "internvl3": ".internvl3",
}


def make_backend(name, model_path, device="cuda", **kwargs):
    if name not in _MODULES:
        raise SystemExit(
            "unknown --backend %r; valid backends are: %s"
            % (name, ", ".join(BACKEND_NAMES))
        )
    module = importlib.import_module(_MODULES[name], __name__)
    return module.build(model_path, device=device, **kwargs)


__all__ = ["make_backend", "BACKEND_NAMES"]
