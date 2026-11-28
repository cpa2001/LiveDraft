<div align="center">

<h1>LiveDraft: Speculative Revision for Streaming Vision-Language Inference</h1>

<p>
<b>Pengan Chen</b> · <b>Kaisheng Zheng</b> · <b>Liang Hong</b> · <b>Lixia Yi</b> · <b>Jiayi Li</b> · <b>Ziqian Lin</b> · <b>Xinyuan Liu</b> · <b>Jiyue Jiang</b> · <b>Zhanqiu Zhang</b> · <b>Yiwen Guo</b> · <b>Yu Li</b>
</p>

<p>
The Chinese University of Hong Kong · Fudan University · Carnegie Mellon University · LIGHTSPEED
</p>

[![arXiv](https://img.shields.io/badge/arXiv-release%20soon-b31b1b?logo=arxiv&logoColor=white)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Trigger-then-decode versus verify-then-revise">
</p>

## Method

LiveDraft is a training-free inference framework that turns streaming vision-language
inference into **speculative revision**. It keeps the current output as a revisable live draft,
verifies it against every new frame in one parallel forward pass, and regenerates it only when
the frame refutes it.

<p align="center">
  <img src="assets/method.png" width="100%" alt="The LiveDraft verify-then-revise loop">
</p>

Each incoming frame runs one step of a **verify-then-revise** loop over the live draft:

| Step | What it does | Code |
| :--- | :--- | :--- |
| **Token-level verification** | Re-scores the draft under the new frame in one parallel pass and fires only when the *peak* per-token surprisal rise exceeds a threshold, so a localized refutation is not diluted by sentence length. | [`inference/gate_core.py`](inference/gate_core.py) |
| **Self-speculative regeneration** | Proposes tokens by n-gram lookup over the model's own context, reusing the still-valid prefix and recurring phrases, and accepts them in parallel with exact greedy equivalence. | [`integrations/vllm_livestar/`](integrations/vllm_livestar/livestar_vllm_service/temporal_proposer.py) |
| **Agreement-gated revision** | If the new draft keeps the opening of the old one, it **revises** the line in place; otherwise it **commits** the old line and opens a new one. | [`inference/revise.py`](inference/revise.py) |

See [docs/METHOD.md](docs/METHOD.md) for the full algorithm, equations, and a mapping between
paper terms and code names.

## Results

### Streaming video commentary (OmniStar-RNG)

<p align="center">
  <img src="assets/omnistar_results.png" width="100%" alt="FPS and judged quality versus event coverage on OmniStar-RNG">
</p>

At matched event coverage (`TimCover = 0.82`; 200 videos and 993 events at 1 FPS; quality judged
by GPT-5.4 mini on a 0 to 10 scale):

| Backbone | System | FPS ↑ | Lag (s) ↓ | Acc. ↑ | Compl. ↑ | Flu. ↑ | Conc. ↑ | Cons. ↑ | TimRedun ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LiveStar-8B | LiveStarPro | 2.27 | 1.45 | 2.72 | 3.00 | 5.07 | 2.00 | 4.43 | 1.33 |
| | vLLM | 4.73 | 0.35 | 2.76 | 3.21 | 5.52 | 2.93 | 4.58 | 1.49 |
| | **LiveDraft** | **6.08** (2.7×) | **0.31** | **3.07** | **3.30** | **6.32** | **4.22** | **5.42** | **1.07** |
| Qwen3-VL-8B | LiveStarPro | 1.26 | 4.26 | 3.93 | 4.09 | 5.08 | 2.66 | 4.43 | 1.35 |
| | vLLM | 2.66 | 0.64 | 4.03 | 4.16 | 5.22 | 2.72 | 4.44 | 1.34 |
| | **LiveDraft** | **5.27** (4.2×) | **0.32** | **4.98** | **4.56** | **8.45** | **6.77** | **7.63** | **1.09** |
| InternVL3-9B | LiveStarPro | 0.87 | 11.5 | 3.92 | 3.93 | 4.71 | 2.50 | 4.06 | 1.79 |
| | vLLM | 2.00 | 0.78 | 3.72 | 3.68 | 4.29 | 2.30 | 3.84 | 1.83 |
| | **LiveDraft** | **3.84** (4.4×) | **0.43** | **4.70** | **4.17** | **8.07** | **6.04** | **6.99** | **1.12** |

### Interactive streaming agents

**LivingScreen** GUI agents (499 tasks, mean ± std over three runs):

| Backbone | Harness | Success (%) ↑ | Inference / task (s) ↓ | Time / task (s) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| Qwen3-VL-8B | Native | **33.00 ± 0.64** | 7.11 ± 0.40 | 27.01 ± 1.32 |
| | **LiveDraft** | 32.13 ± 0.93 | **3.69 ± 0.57** | **17.08 ± 1.53** |
| InternVL3-9B | Native | 9.89 ± 0.42 | 16.68 ± 0.61 | 39.63 ± 3.25 |
| | **LiveDraft** | **10.15 ± 0.31** | **7.32 ± 0.28** | **29.68 ± 3.91** |

**GameWorld** real-time game agents (153 tasks across 33 games):

| Backbone | Harness | Success (%) ↑ | Progress (%) ↑ | FPS ↑ | Time / task (s) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Qwen3-VL-32B-FP8 | Native | 15.69 | 34.87 | 0.81 | 428.0 |
| | **LiveDraft** | **18.30** | **36.45** | **1.51** | **380.7** |
| Qwen3.5-9B | Native | 15.03 | 34.91 | 1.36 | 264.0 |
| | **LiveDraft** | **16.99** | **36.48** | **2.53** | **242.4** |

<details>
<summary><b>More results</b>: component ablation, LiveSports-3K, sampling-rate scaling, and per-dimension quality</summary>

<br>

**Component ablation** (LiveStar-8B, OmniStar-RNG, `TimCover = 0.82`).

| Variant | Lines ↓ | Acc. ↑ | Compl. ↑ | Flu. ↑ | Conc. ↑ | Cons. ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vLLM | 10.4 | 2.76 | 3.21 | 5.52 | 2.93 | 4.58 |
| LiveDraft w/o revision | 8.9 | 2.99 | **3.30** | 6.05 | 4.04 | 5.30 |
| **LiveDraft** | **7.6** | **3.07** | **3.30** | **6.32** | **4.22** | **5.42** |

**LiveSports-3K**: pairwise win rate (%) against GPT-4o reference commentary and FPS
(1,702 events, matched trigger counts).

| Metric | System | Qwen3-VL-8B | InternVL3-9B | LiveStar-8B | Qwen3.5-9B |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Win rate ↑ | vLLM | 42.10 | 30.88 | 16.39 | 38.45 |
| | LiveDraft w/o revision | 45.71 | 31.96 | 18.39 | 43.95 |
| | **LiveDraft** (γ = 0.1) | **46.06** | **35.93** | 17.66 | 43.98 |
| FPS ↑ | vLLM | 3.45 | 2.10 | 7.34 | 3.22 |
| | **LiveDraft** (γ = 0.1) | **6.37** | **3.77** | **9.20** | **5.33** |

**Sampling-rate scaling** (Qwen3-VL-8B, OmniStar-RNG, fixed thresholds).

| System | Input rate | TimCover ↑ | TimRedun ↓ | FPS ↑ | Lag (s) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| vLLM | 1 / 2 / 4 FPS | 0.82 / 0.79 / 0.75 | 1.41 / 1.98 / 2.58 | 2.55 / 2.96 / 3.59 | 0.65 / 1.30 / 6.25 |
| **LiveDraft** | 1 / 2 / 4 FPS | **0.83 / 0.81 / 0.82** | **1.13 / 1.61 / 2.10** | **5.32 / 5.96 / 6.92** | **0.30 / 0.30 / 0.37** |

**Per-dimension judged quality** on OmniStar-RNG:

<p align="center"><img src="assets/omnistar_quality_dimensions.png" width="100%" alt="Five judged quality dimensions versus TimCover"></p>

All numbers are shipped in [`reproduction/data/`](reproduction/data) and can be re-rendered on
CPU with `python -m reproduction.rebuild_results --benchmark all`.

</details>

## Installation

LiveDraft uses two Python environments: a **client** that runs the streaming loop and the
evaluators, and a **server** with a pinned, patched vLLM that serves the VLM. Install a
`torch`/`torchvision` pair that matches your CUDA version first.

```bash
git clone https://github.com/cpa2001/LiveDraft.git
cd LiveDraft

# Client: streaming loop, evaluators, and CPU tests (Python >= 3.10)
python -m venv .venv-livedraft && source .venv-livedraft/bin/activate
pip install -r requirements/dev.txt
pip install --no-deps -e .
```

```bash
# Server: pinned vLLM + LiveDraft patch and plugins (separate venv)
python -m venv .venv-vllm-livedraft && source .venv-vllm-livedraft/bin/activate
python integrations/vllm_livestar/prepare_temporal_runtime.py \
    --runtime livedraft --target /path/to/livedraft-vllm
pip wheel --no-build-isolation /path/to/livedraft-vllm -w /path/to/wheels
pip install /path/to/wheels/vllm-*.whl
pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
```

See [docs/INSTALL.md](docs/INSTALL.md) for the native-vLLM baseline runtime, LiveStar-8B
weights, GameWorld (Python 3.12), and pinned upstream commits.

## Quick Start

**1. Sanity check on CPU** (no GPU, weights, or data needed):

```bash
python -m pytest -q tests                              # unit tests
python tools/vllm_compat.py inspect                    # vLLM patch manifest
python -m reproduction.rebuild_results --benchmark all # paper tables
```

**2. Stream a video with Qwen3-VL-8B on one GPU.** Start the server:

```bash
VLLM_TEMPORAL_ROOT=/path/to/livedraft-vllm CUDA_VISIBLE_DEVICES=0 \
TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4 \
bash shell/scripts/qwen3vl_temporal_service.sh serve /path/to/Qwen3-VL-8B-Instruct \
    --served-model-name livestar-qwen3vl-instruct --host 127.0.0.1 --port 8012 \
    --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.5 \
    --enable-prefix-caching --seed 0 --limit-mm-per-prompt '{"image":32,"video":0}' \
    --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}'
```

Then extract 1 FPS frames and run the LiveDraft client against it:

```bash
python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
    --data-root /path/to/omnistar --video-ids ids.txt --fps 1 --out-dir inputs/omnistar_1fps

livedraft-vllm --backend qwen3vl --model-kind instruct \
    --model-path /path/to/Qwen3-VL-8B-Instruct --clock virtual \
    --frame-manifest inputs/omnistar_1fps/f1_r1/frame_manifest.jsonl \
    --video-ids ids.txt --input-fps 1 \
    --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt \
    --gate-theta 13.5548 --vllm-base-url http://127.0.0.1:8012 \
    --out-dir runs/qwen3vl8b_livedraft

python -m evaluate.vllm_eval.score_revise --run runs/qwen3vl8b_livedraft
```

The run directory holds the delivered commentary (`public_lines`), every regeneration event,
and measured timings.

**3. Reproduce the paper.** [docs/REPRODUCTION.md](docs/REPRODUCTION.md) gives the full
commands for OmniStar-RNG, LiveSports-3K, LivingScreen, and GameWorld, and
[docs/DATA.md](docs/DATA.md) describes how to obtain and lay out each benchmark.

## Documentation

| Document | Contents |
| :--- | :--- |
| [INSTALL](docs/INSTALL.md) | Client and server environments, native-vLLM baseline, pinned upstreams |
| [DATA](docs/DATA.md) | Benchmarks, where to obtain them, and the expected directory layout |
| [METHOD](docs/METHOD.md) | Algorithm, equations, defaults, and paper-to-code glossary |
| [REPRODUCTION](docs/REPRODUCTION.md) | End-to-end commands for every table and figure |
| [STREAMING_RUNTIME](docs/STREAMING_RUNTIME.md) | Request construction, gate, speculative decoding, and revision internals |
| [STREAMING_CLIENT](docs/STREAMING_CLIENT.md) | Client driver, clock modes, and `/v1/livestar/*` endpoints |
| [VLLM_INTEGRATION](docs/VLLM_INTEGRATION.md) | Plugin and patch architecture, upgrading to newer vLLM releases |

<details>
<summary><b>Repository structure</b></summary>

```text
LiveDraft/
├── inference/              # Core algorithm: verification, speculation, revision, model backends
├── integrations/           # vLLM V1 plugins and the manifest-checked engine patch
├── evaluate/               # Benchmark drivers, prompts, and scorers
│   ├── omnistar/           #   OmniStar-RNG
│   ├── livesports_cc/      #   LiveSports-3K
│   ├── livingscreen/       #   LivingScreen GUI agents
│   ├── vllm_eval/          #   Streaming client (livedraft-vllm) and revision scorers
│   └── common/ prompts/ sentinel/
├── gameworld-release/      # GameWorld real-time game-agent harness (Python 3.12)
├── reproduction/           # Paper result tables (CSV/JSON) and the table rebuild script
├── tools/                  # vLLM compatibility CLI and GPU runtime validator
├── shell/scripts/          # vLLM server launch scripts
├── tests/                  # CPU unit tests
├── docs/                   # Documentation
└── assets/                 # README figures
```

</details>

## Citation

If you find LiveDraft useful in your research, please consider citing it. The arXiv version will be released soon; we will update the entry below with its identifier.

```bibtex
@article{chen2026livedraft,
  title   = {LiveDraft: Speculative Revision for Streaming Vision-Language Inference},
  author  = {Chen, Pengan and Zheng, Kaisheng and Hong, Liang and Yi, Lixia and Li, Jiayi and
             Lin, Ziqian and Liu, Xinyuan and Jiang, Jiyue and Zhang, Zhanqiu and Guo, Yiwen and
             Li, Yu},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

LiveDraft builds on [vLLM](https://github.com/vllm-project/vllm),
[LiveStar](https://arxiv.org/abs/2511.05299),
[InternVL](https://github.com/OpenGVLab/InternVL), and
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL). We evaluate on [OmniStar-RNG](https://github.com/sotayang/LiveStar),
[LiveSports-3K](https://github.com/showlab/livecc),
[LivingScreen](https://arxiv.org/abs/2606.04701), and
[GameWorld](https://github.com/gameworld-project/gameworld). We thank their authors for
releasing code and data.

## License

This project is released under the [MIT License](LICENSE). Files adapted from third-party
projects keep their original licenses; see [NOTICE](NOTICE).
