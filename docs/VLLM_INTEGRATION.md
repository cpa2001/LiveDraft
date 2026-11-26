# vLLM Integration & Upstream Upgrade Guide

LiveDraft is designed to track upstream vLLM releases with minimal maintenance
surface. Its integration is partitioned into **three decoupled layers** so that
serving endpoints, model registration, and client-side streaming control never
require forks of upstream vLLM files.

## 1. Layered Architecture

| Layer | Location | vLLM Coupling | Purpose |
| :--- | :--- | :--- | :--- |
| **Client Controller** | `inference/`, `evaluate/` | HTTP JSON only | Token-level verification ($G_1$), agreement-gated revision (`public-clip`), and streaming scheduling |
| **Official Plugins** | `integrations/vllm_livestar/`, `integrations/vllm_livestar_model/` | Public entry points (`vllm.endpoint_plugins`, `vllm.general_plugins`) | `/v1/livestar/*` endpoints, Triton GPU temporal $n$-gram proposer (`NgramProposerGPU` subclass), and `LiveStar-8B` model registration |
| **Minimal Core Patch** | `integrations/runtime_patches/livedraft-vllm.patch` | Scoped V1 engine hooks | Request-scoped speculative draft plumbing, processed logprobs, prefix-cache rollback safety, and optional model-specific ViT/GDN hooks |

### Core Patch Subsystems

Run `python tools/vllm_compat.py inspect` to verify `manifest.json` integrity
and inspect all patched files grouped into five subsystems:

| Subsystem | Scope Profiles | Files | Responsibility |
| :--- | :--- | :---: | :--- |
| `core-spec-decode` | `full`, `runtime`, `core` | 10 | Registers `temporal_gpu` in `SpeculativeConfig`, wires `GPUModelRunner` + `SamplingParams` + processed logprobs + draft-aware `bad_words` |
| `core-scheduler` | `full`, `runtime`, `core` | 3 | Keeps `KVCacheManager`, `Scheduler`, and `AsyncScheduler` prefix-cache consistent under speculative verification/rollback |
| `model-qwen3vl` | `full`, `runtime` | 2 | Qwen3-VL ViT attention wrapper compatibility |
| `model-qwen35-gdn` | `full`, `runtime` | 1 | Qwen3.5 / Gated DeltaNet hybrid attention metadata for speculative steps (gated on Qwen3.5/hybrid model families) |
| `upstream-tests` | `full` | 8 | Upstream vLLM unit tests (optional when targeting newer vLLM releases) |

## 2. Reproducing the Pinned Paper Runtime

For exact paper reproduction against the verified upstream vLLM commit recorded
in `integrations/runtime_patches/manifest.json`:

```bash
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --target /LOCAL_DISK/livedraft-vllm
python -m pip wheel --no-build-isolation /LOCAL_DISK/livedraft-vllm -w /LOCAL_DISK/wheels
python -m pip install /LOCAL_DISK/wheels/vllm-*.whl
python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
```

Keep Native baselines isolated in a separate environment built with
`--runtime native` and `VLLM_PLUGINS=`.

## 3. Binding to Newer Upstream vLLM Versions

LiveDraft provides `tools/vllm_compat.py` to check, apply, validate, and
re-export patches against any newer upstream vLLM tag or branch.

### Step 1: Run automated compatibility & plugin-API check

```bash
git clone https://github.com/vllm-project/vllm.git /LOCAL_DISK/vllm-next
git -C /LOCAL_DISK/vllm-next checkout <target-tag-or-commit>

# Check plugin API symbols + per-file patch applicability (skips upstream tests)
python tools/vllm_compat.py check --vllm-dir /LOCAL_DISK/vllm-next --profile runtime
```

The checker reports:
- **Plugin contract status**: verifies that `NgramProposerGPU`,
  `AsyncMultiModalItemTracker`, `BeamSearchOnlineMixin`, `TokensPrompt`,
  `SamplingParams`, `GPUModelRunner`, and `SpeculativeConfig` remain available
  at their expected import paths.
- **Per-file patch status**: classifies every file as `clean`, `3way-ok`,
  `conflict`, or `missing-file`, grouped by subsystem.

### Step 2: Apply a scoped patch with 3-way merge

Use `--profile runtime` (omits upstream unit tests, which churn most across
releases) or `--profile core` (model-agnostic temporal spec-decode + scheduler
only, when targeting non-Qwen3-VL/Qwen3.5 backbones):

```bash
# Directly via prepare_temporal_runtime.py:
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --revision <target-tag-or-commit> \
  --profile runtime --three-way --target /LOCAL_DISK/livedraft-vllm-next

# Or onto an existing checkout via vllm_compat.py:
python tools/vllm_compat.py apply \
  --vllm-dir /LOCAL_DISK/vllm-next --profile runtime --three-way
```

### Step 3: Verify lossless greedy parity & prompt logprobs on GPU

After building the new vLLM wheel and installing `integrations/vllm_livestar`,
verify exact greedy equivalence (matching, rejection, empty draft, and lookup
repeatability) and finite prompt log-probabilities:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/validate_runtime.py \
  --model /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
  --temporal --lookup \
  --output /LOCAL_DISK/validation/vllm_next_check.json
```

### Step 4: Export refreshed patch and manifest

Once validated on the new upstream release, regenerate `livedraft-vllm.patch`
and update `manifest.json` atomically:

```bash
python tools/vllm_compat.py export \
  --vllm-dir /LOCAL_DISK/vllm-next --update-manifest
python tools/vllm_compat.py inspect
```
