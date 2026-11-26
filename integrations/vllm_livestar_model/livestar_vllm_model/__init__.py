"""Registers ``LiveStarChatModel`` with vLLM.

vLLM calls ``register`` in every process (API server, engine core, workers), so it
only names the class by import path; the module that imports vLLM's InternVL code
loads when the model is built.
"""

PLUGIN_NAME = "livestar_model"
ARCHITECTURE = "LiveStarChatModel"


def register():
    from vllm import ModelRegistry

    if ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(ARCHITECTURE, "livestar_vllm_model.model:LiveStarChatModel")
