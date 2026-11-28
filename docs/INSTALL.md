# Installation

Use Python 3.10+ (`gameworld-release/` requires Python 3.12+) in an isolated
virtual environment. Set `TMPDIR`, `PIP_CACHE_DIR`, `HF_HOME`,
`TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, and `TORCH_EXTENSIONS_DIR` to local disk
directories with sufficient free space.

## 1. Core LiveDraft Client & Evaluators

Install a platform-matched `torch`/`torchvision` pair first, then install
LiveDraft:

```bash
python -m pip install -r requirements/livedraft.txt
python -m pip install --no-deps -e .
# Optional: test, lint, and packaging tools
python -m pip install -r requirements/dev.txt
```

This installs the streaming client, evaluators, result-summary tools, and CPU
test suite (`livedraft-vllm` and `livedraft-livesports`). Preparing causal
video frames and auditing benchmark media (`prepare_qwen3vl_arrivals`,
`prepare_livesports_cc`, and `evaluate.livingscreen.prepare_data`) also requires
`ffprobe` (from `ffmpeg`) on `PATH`. Model weights,
datasets, and game assets are supplied locally at runtime via CLI flags or
environment variables (`LIVEDRAFT_MODEL_PATH`, `VLLM_BASE_URL`,
`LIVESTAR_OMNISTAR`, `LIVESTAR_RESULTS`, `LIVESTAR_EVAL_ARTIFACTS`,
`LIVESTAR_JUDGE_ENV`).

Note: Running the legacy Hugging Face `LiveStarPro` baseline (`eval_omnistar_rng_pro`)
requires LiveStar's original `transformers==4.37.2` pin in a separate
environment.

## 2. Patched vLLM Serving Runtime

Install the patched vLLM runtime and LiveDraft plugins in a dedicated server
virtual environment (kept separate from the clean upstream Native environment):

```bash
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --target /LOCAL_DISK/livedraft-vllm
python -m pip wheel --no-build-isolation /LOCAL_DISK/livedraft-vllm -w /LOCAL_DISK/wheels
python -m pip install /LOCAL_DISK/wheels/vllm-*.whl
python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar_model  # LiveStar-8B only
```

For clean Native baselines, build `--runtime native` in a separate environment
with no LiveDraft plugins installed and launch with `VLLM_PLUGINS=`.

## 3. External Upstream Sources

Third-party upstream repositories are not vendored and must be fetched
separately under their respective licenses:

- **vLLM**: `https://github.com/vllm-project/vllm` @ `58ad1f3b8973b23943107b51230d594050b42ec3`
  (prepared via `integrations/vllm_livestar/prepare_temporal_runtime.py`).
- **LivingScreen**: pinned evaluation commit `8c036d93373cddd7bcc689c1a7d66899944aa338`
  (passed via `--livingscreen <path>`).
- **LiveCC / LiveSports-3K**: pinned evaluation commit `fdaa91e08861f72ece8166cb6571ed2f7fbac671`.
- **GameWorld**: `https://github.com/gameworld-project/gameworld`, branch
  `fine-control-400-steps-202608` @ `d550661ee1eface31a023181d79d03f070a68084`
  (prepared via `gameworld-release/prepare_gameworld.py --mode ours|native`).
- **GameWorld-Games**: `https://github.com/gameworld-project/GameWorld-Games` @ `55322928fa8bd51cb1719bd3807a32634aa5d3cb`
  (passed via `--games-root <path>`; assemble supplemental games 35–37 with
  `gameworld-release/prepare_extra_games.py --games-root <path>`).

For full end-to-end commands across all four benchmarks, see
[REPRODUCTION.md](REPRODUCTION.md) and [gameworld-release/README.md](../gameworld-release/README.md).
