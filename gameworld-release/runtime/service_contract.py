"""Compare a connected service with the explicit experiment budget."""

from typing import Any

from runtime import experiment_config


def validate(
    info: dict[str, Any],
    profile: experiment_config.ExperimentConfig,
    expected_fingerprint: str | None = None,
) -> None:
    """Rejects mismatched runtime settings before the first game request."""
    profile.validate()
    if profile.method != "ours":
        raise ValueError("Native must use its separate upstream worker")
    if (
        expected_fingerprint
        and info.get("engine_fingerprint") != expected_fingerprint
    ):
        raise ValueError("Connected engine fingerprint differs from registry")
    model = info["model"]
    expected = {
        "max_model_len": profile.context_tokens,
        "gpu_memory_utilization": profile.gpu_memory_utilization,
    }
    if any(model.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Connected service has different context/memory budgets"
        )
    images = model.get("mm_processor_kwargs", {})
    if (
        images.get("min_pixels") != profile.min_pixels
        or images.get("max_pixels") != profile.max_pixels
    ):
        raise ValueError("Connected service has a different image budget")
    if not info.get("capabilities", {}).get("top1_gated_generate_v1"):
        raise ValueError("Connected service lacks the Ours gate capability")
