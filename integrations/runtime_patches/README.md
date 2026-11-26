# Runtime Patches for vLLM

LiveDraft builds on pinned upstream vLLM at commit
`58ad1f3b8973b23943107b51230d594050b42ec3` with **one unified patch**
(`livedraft-vllm.patch`) plus two official vLLM entry-point plugins
(`integrations/vllm_livestar` and `integrations/vllm_livestar_model`):

- **`--runtime livedraft`** (`livedraft-vllm.patch`): enables `temporal_gpu`
  self-speculative regeneration and processed prompt log-probabilities across
  `Qwen3-VL`, `InternVL3`, `LiveStar-8B`, and the `Qwen3.5` family (Qwen3.5/GDN
  paths are gated on hybrid model types).
- **`--runtime native`**: unmodified upstream vLLM with plugins disabled
  (`VLLM_PLUGINS=`).

## Prepare the Pinned Paper Runtime

```sh
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --target /LOCAL_DISK/livedraft-vllm
python -m pip wheel --no-build-isolation /LOCAL_DISK/livedraft-vllm -w /LOCAL_DISK/wheels
python -m pip install /LOCAL_DISK/wheels/vllm-*.whl
python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
```

Use separate source checkouts, virtual environments, and caches for LiveDraft
and Native. Disabling speculation inside a patched runtime is not equivalent to
Native.

## Upgrading to Newer Upstream vLLM Releases

LiveDraft ships `tools/vllm_compat.py` so you can check compatibility, apply
scoped patch profiles (`full` / `runtime` / `core`), and refresh `manifest.json`
when binding to newer vLLM versions:

```sh
# 1. Inspect manifest integrity and per-subsystem patch breakdown
python tools/vllm_compat.py inspect

# 2. Check plugin API contracts and patch applicability on a newer vLLM checkout
python tools/vllm_compat.py check --vllm-dir /LOCAL_DISK/vllm-next --profile runtime

# 3. Prepare directly against a newer upstream tag/commit with 3-way merge
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --revision <vllm-tag-or-commit> \
  --profile runtime --three-way --target /LOCAL_DISK/livedraft-vllm-next

# 4. After GPU parity validation (tools/validate_runtime.py), export refreshed patch
python tools/vllm_compat.py export --vllm-dir /LOCAL_DISK/vllm-next --update-manifest
```

See [docs/VLLM_INTEGRATION.md](../../docs/VLLM_INTEGRATION.md) for the complete
layered architecture, hook contract, and upgrade checklist.
