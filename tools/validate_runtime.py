"""Run local text/image decoding checks in an independently installed runtime.

This is a compatibility smoke test, not a benchmark or paper evaluation.
Run each runtime/model combination in a separate process and output directory.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import io
import json
import math
import os
import pathlib
import time


def _messages(with_image: bool) -> list[dict]:
    """Build a fixed local input without fetching an image or game asset."""
    from PIL import Image  # pylint: disable=import-outside-toplevel

    if not with_image:
        return [{"role": "user", "content": "What is two plus three?"}]
    buffer = io.BytesIO()
    Image.new("RGB", (112, 112), color=(220, 20, 20)).save(buffer, "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                },
                {"type": "text", "text": "Describe the image in one sentence."},
            ],
        }
    ]


def _check_native() -> None:
    """Reject LiveDraft plugins or temporal patches in the Native process."""
    import vllm  # pylint: disable=import-outside-toplevel

    if os.environ.get("VLLM_PLUGINS") != "":
        raise ValueError("Native requires explicitly empty VLLM_PLUGINS")
    for name in ("livestar-vllm-service", "livestar-vllm-model"):
        try:
            importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        raise ValueError(f"Native environment contains {name}")
    config = pathlib.Path(vllm.__file__).parent / "config/speculative.py"
    if '"temporal_gpu"' in config.read_text():
        raise ValueError("Native environment contains the temporal patch")


def run(args: argparse.Namespace) -> dict:
    """Load one model and check generation, verification and prompt scoring."""
    import torch  # pylint: disable=import-outside-toplevel
    import vllm  # pylint: disable=import-outside-toplevel

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one explicitly allocated GPU")
    if args.native:
        _check_native()
    model = args.model.resolve(strict=True)
    config = model / "config.json"
    options = {
        "model": str(model),
        "trust_remote_code": True,
        "dtype": "auto",
        "seed": 7,
        "tensor_parallel_size": 1,
        "max_model_len": 3072,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 3072,
        "gpu_memory_utilization": 0.8,
        "enforce_eager": not args.graphs,
        "enable_prefix_caching": True,
        "async_scheduling": True,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
    }
    if args.temporal:
        options["per_request_spec_decode_metrics"] = "detailed"
        options["speculative_config"] = {
            "method": "temporal_gpu",
            "num_speculative_tokens": 4,
            "temporal_lookup": args.lookup,
        }
    if args.graphs:
        options["compilation_config"] = {
            "cudagraph_capture_sizes": [1, 2, 4, 8],
            "max_cudagraph_capture_size": 8,
        }
    start = time.monotonic()
    llm = vllm.LLM(**options)
    rows = []
    for with_image in (False, True):
        messages = _messages(with_image)

        def generate(
            conversation: list[dict], draft: list[int] | None = None
        ) -> object:
            params = vllm.SamplingParams(
                temperature=0,
                max_tokens=24,
                ignore_eos=True,
                extra_args=(
                    {"livestar_temporal_draft": draft}
                    if draft is not None
                    else None
                ),
            )
            return llm.chat(
                conversation,
                params,
                use_tqdm=False,
                chat_template_kwargs={"enable_thinking": False},
            )[0]

        baseline = generate(messages)
        ids = list(baseline.outputs[0].token_ids)
        if len(ids) != 24:
            raise AssertionError(f"Expected 24 generated tokens, got {ids}")
        checks = []
        draft_metrics = {}
        if args.temporal and not args.lookup:
            wrong = (ids[2] + 1) % llm.model_config.get_vocab_size()
            for label, draft in (
                ("matching", ids),
                ("rejection", ids[:2] + [wrong]),
                ("empty", []),
            ):
                output = generate(messages, draft)
                actual = list(output.outputs[0].token_ids)
                if actual != ids:
                    raise AssertionError(
                        f"{label} changed greedy output: {actual} != {ids}"
                    )
                metrics = output.outputs[0].spec_decode_metrics
                if metrics is None:
                    raise AssertionError("Missing speculative decode metrics")
                measured = metrics.to_dict()
                if label == "matching" and measured["num_draft_tokens"] == 0:
                    raise AssertionError("Matching draft was never verified")
                draft_metrics[label] = measured
                checks.append(label)
        elif args.lookup:
            metrics = baseline.outputs[0].spec_decode_metrics
            if metrics is None or metrics.num_draft_tokens == 0:
                raise AssertionError("Lookup never verified a candidate")
            replay = generate(messages)
            if list(replay.outputs[0].token_ids) != ids:
                raise AssertionError("Lookup changed repeated greedy output")
            draft_metrics["lookup"] = metrics.to_dict()
            checks.append("lookup_repeatability")
        scored = (
            llm.generate(
                {"prompt_token_ids": baseline.prompt_token_ids + ids[:4]},
                vllm.SamplingParams(
                    temperature=0, max_tokens=1, prompt_logprobs=0
                ),
                use_tqdm=False,
            )[0]
            if not with_image
            else None
        )
        if scored is not None:
            probabilities = scored.prompt_logprobs
            if not probabilities or len(probabilities) < 2:
                raise AssertionError("Prompt scoring returned no logprobs")
            for position in probabilities[1:]:
                if not position or not all(
                    math.isfinite(value.logprob) for value in position.values()
                ):
                    raise AssertionError(
                        "Prompt scoring returned nonfinite data"
                    )
            checks.append("prompt_logprobs")
        rows.append(
            {
                "input": "image" if with_image else "text",
                "token_ids": ids,
                "text": baseline.outputs[0].text,
                "checks": checks,
                "draft_metrics": draft_metrics,
            }
        )
    return {
        "purpose": "compatibility smoke; no research score or speed claim",
        "model_name": model.name,
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "vllm_version": vllm.__version__,
        "vllm_file": vllm.__file__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_backend_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "native": args.native,
        "temporal": args.temporal,
        "lookup": args.lookup,
        "graphs": args.graphs,
        "elapsed_seconds": time.monotonic() - start,
        "outputs": rows,
    }


def main() -> None:
    """Write evidence only after all assertions complete successfully."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--temporal", action="store_true")
    parser.add_argument("--lookup", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    if args.lookup and not args.temporal:
        parser.error("--lookup requires --temporal")
    if args.output.exists():
        parser.error("--output must be a new file")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
