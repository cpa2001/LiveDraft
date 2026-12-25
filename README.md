<div align="center">

<h1>LiveDraft: Speculative Revision for Streaming Vision-Language Inference</h1>

[![arXiv](https://img.shields.io/badge/arXiv-2612.40183-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.40183)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Trigger-then-decode versus verify-then-revise">
</p>

LiveDraft is a training-free inference framework that turns streaming vision-language
inference into **speculative revision**. It keeps the current output as a revisable live draft,
verifies it against every new frame in one parallel forward pass, and regenerates it only when
the frame refutes it. See the [paper](https://arxiv.org/abs/2612.40183) for details and results.

## Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="The LiveDraft verify-then-revise loop">
</p>

| Step | What it does | Code |
| :--- | :--- | :--- |
| **Token-level verification** | Re-scores the draft under the new frame and fires when the *peak* per-token surprisal rise exceeds a threshold. | [`gate_core.py`](inference/gate_core.py) |
| **Self-speculative regeneration** | Proposes tokens by n-gram lookup over the model's own context and verifies them in parallel. | [`temporal_proposer.py`](integrations/vllm_livestar/livestar_vllm_service/temporal_proposer.py) |
| **Agreement-gated revision** | Revises the current line in place if the new draft keeps its opening; otherwise commits it and opens a new line. | [`revise.py`](inference/revise.py) |

## Installation

LiveDraft uses two Python environments. Install a `torch`/`torchvision` pair that matches your
CUDA version in each of them first.

```bash
# Client
pip install -r requirements/livedraft.txt
pip install --no-deps -e .
```

```bash
# Server: vLLM with the LiveDraft patch and plugin
python integrations/vllm_livestar/prepare_temporal_runtime.py \
    --runtime livedraft --target /path/to/livedraft-vllm
pip wheel --no-build-isolation /path/to/livedraft-vllm -w /path/to/wheels
pip install /path/to/wheels/vllm-*.whl
pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
```

## Quick Start

The example uses Qwen3-VL. InternVL3, Qwen3.5, and LiveStar (with the
[`vllm_livestar_model`](integrations/vllm_livestar_model) plugin) are supported as well.

**1. Start the server.**

```bash
VLLM_ENV_PREFIX=/path/to/server-env VLLM_TEMPORAL_ROOT=/path/to/livedraft-vllm \
TEMPORAL_LOOKUP=1,4 \
bash shell/scripts/qwen3vl_temporal_service.sh serve /path/to/Qwen3-VL-8B-Instruct \
    --host 127.0.0.1 --port 8012 --max-model-len 8192 --enable-prefix-caching \
    --limit-mm-per-prompt '{"image":32,"video":0}' \
    --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}'
```

**2. Extract frames (needs `ffmpeg`) and run the client.** `ids.txt` lists one video ID per line.

```bash
python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
    --data-root /path/to/OmniStar-RNG --video-ids ids.txt --fps 1 --out-dir inputs/frames

livedraft-vllm --backend qwen3vl --model-kind instruct \
    --model-path /path/to/Qwen3-VL-8B-Instruct --clock virtual \
    --frame-manifest inputs/frames/f1_r1/frame_manifest.jsonl \
    --video-ids ids.txt --input-fps 1 \
    --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt \
    --gate-theta "$THETA" --vllm-base-url http://127.0.0.1:8012 \
    --out-dir runs/demo
```

`--gate-theta` sets how strongly a frame must contradict the draft before it is regenerated.
Tune it for your model and data. Speed and quality vary with the model, hardware, and settings.

## Evaluation

| Benchmark | Code | Data |
| :--- | :--- | :--- |
| OmniStar-RNG | [`evaluate/vllm_eval`](evaluate/vllm_eval), [`evaluate/omnistar`](evaluate/omnistar) | [LiveStar](https://github.com/sotayang/LiveStar) |
| LiveSports-3K | [`evaluate/livesports_cc`](evaluate/livesports_cc) | [LiveCC](https://github.com/showlab/livecc) |
| LivingScreen | [`evaluate/livingscreen`](evaluate/livingscreen) | [LivingScreen](https://github.com/BITHLP/LivingScreen) |
| GameWorld | [`gameworld-release`](gameworld-release) | [GameWorld](https://github.com/gameworld-project/gameworld) |

Every script lists its options with `--help`.

## Citation

```bibtex
@misc{chen2026livedraftspeculativerevisionstreaming,
      title={LiveDraft: Speculative Revision for Streaming Vision-Language Inference},
      author={Pengan Chen and Kaisheng Zheng and Liang Hong and Lixia Yi and Jiayi Li and Ziqian Lin and Xinyuan Liu and Jiyue Jiang and Yu Li and Zhanqiu Zhang and Yiwen Guo},
      year={2026},
      eprint={2612.40183},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.40183},
}
```

## Acknowledgements

LiveDraft builds on [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0),
[LiveStar](https://github.com/sotayang/LiveStar),
[InternVL](https://github.com/OpenGVLab/InternVL) (MIT),
[InternLM](https://github.com/InternLM/InternLM) (Apache-2.0),
[FastChat](https://github.com/lm-sys/FastChat) (Apache-2.0), and
[ToMe](https://github.com/facebookresearch/ToMe) (CC BY-NC 4.0).
Code adapted from these projects keeps its original license. We thank the authors for their work.

## License

[MIT](LICENSE)
