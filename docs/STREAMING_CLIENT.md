# Streaming captioning on vLLM

## Local prompt logprobs

The shared runtime supports `prompt_logprobs_start` and
`prompt_logprobs_end` with `prompt_logprobs=0`. They select target positions
`[start, end)` in the **final model input**, after template rendering,
truncation and multimodal expansion. Both integer bounds are required, with
`1 <= start < end <= prompt_length`. Position zero cannot be scored. Omitting
the bounds retains full-prompt scoring.

The runtime contract is the final model input, a numeric target interval
and cache controls. The runtime validates bounds, computes token logprobs
and returns them at their original positions. Each agent harness owns target
selection, mapping targets to final token positions, checking returned IDs
and coverage, score aggregation, gate decisions and retry policy. Normal
model input tokenization remains in the serving stack; task-specific
text-to-position mapping belongs to the harness.

```python
sampling = {
    "prompt_logprobs": 0,
    "prompt_logprobs_start": 1024,
    "prompt_logprobs_end": 1040,
    "skip_reading_prefix_cache": False,
    "max_tokens": 1,
}
```

Use these fields directly in `/v1/chat/completions`, or inside `sampling` in
`/v1/livestar/generate`. The response retains one `prompt_logprobs` entry per
input token, with `null` outside the scored interval. Probabilities are raw
teacher-forced conditional probabilities; sampling penalties do not change
them.

Only target hidden-state rows reach the LM head. KV reads stop at the
block-aligned boundary at or before `start - 1` computed tokens, so the hidden
state predicting the first target is recomputed even after a complete cache
hit. Set `skip_reading_prefix_cache=True` for fresh scoring. Without an
explicit cache setting, scoring still defaults to fresh. Pure score requests
reserve no speculative lookahead or draft slots.

The endpoint advertises `capabilities.local_prompt_logprobs_v1` only when
the runtime and its configuration support it, without a model or task
allowlist for local scoring. Caption clients use `answer_span`; LivingScreen
resolves its tool/state targets through `/tokenize` using the same template
and media parameters. It scores their covering interval but retains the
original discrete gate targets, checks the returned token IDs, and shares
the task's stable cache salt with generation. Include tokenization time when
measuring GUI latency. Missing target coverage retries full fresh once.
Older services retain the existing scoring paths.

This interface has been verified with Qwen3-VL, InternVL3-9B and
LiveStar-8B/InternLM2 using model runner V1 (selected by the temporal
launcher). V2, external KV
transfer, fast KV-sharing prefill, prompt embeddings, logits-only output
and streaming chat responses do not support this range interface. These
combinations are rejected explicitly.

The runtime patch and endpoint/client changes must be deployed together.
Validate against full fresh scores before drawing performance conclusions;
uncached context still requires a Transformer forward and exact probabilities
still require vocabulary normalization.

## Streaming pipeline

The streaming pipeline on vLLM has two parts:
- **Gate.** For every arriving frame, a top-1-ppl rise gate decides whether to speak.
- **Caption.** When the gate opens, a vLLM caption request writes one sentence.

Caption generation is sped up by temporal speculative decoding in **lookup mode**:
- each step drafts the K=4 tokens that followed the latest earlier occurrence of the last 1–4 generated tokens in the request's own prompt and output;
- the target model verifies drafts with its native greedy or rejection sampler.

Supported backends for the shared runtime:

| `--backend` | model |
|---|---|
| `qwen3vl` | Qwen3-VL-8B-Instruct |
| `internvl3` | InternVL3-9B |
| `qwen35` | Qwen3.5-9B (see [§Qwen3.5](#qwen35)) |
| `livestar_vllm` | LiveStar-8B, through `integrations/vllm_livestar_model` |

Runtime and regression constraints are in the
[runtime builds](../integrations/runtime_patches/README.md), algorithm details
in [mechanisms](STREAMING_RUNTIME.md).

## 1. Runtime

LiveDraft (OmniStar-RNG, LiveSports, and LivingScreen) uses an isolated vLLM checkout pinned to
commit `58ad1f3b8973b23943107b51230d594050b42ec3` with the runtime patch
applied (temporal proposer, lookup mode, vectorized bad words). No shared
installation is modified.

```bash
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --target /LOCAL_DISK/livedraft-vllm
pip install --no-deps --no-build-isolation -e integrations/vllm_livestar        # endpoint plugin
pip install --no-deps --no-build-isolation -e integrations/vllm_livestar_model  # LiveStar-8B only
```

See [runtime builds](../integrations/runtime_patches/README.md) for the pinned
commit, `livedraft-vllm.patch`, and Native runtime isolation
rules (clean upstream with `VLLM_PLUGINS=` and no LiveDraft plugins).

`shell/scripts/qwen3vl_vllm_service.sh` sets the CUDA and library paths. Point `VLLM_ENV_PREFIX` at the vLLM conda environment.

## 2. Service

One service per GPU. Keep services loaded between runs; isolate runs with `POST /v1/livestar/cache/clear`, not with a restart.

```bash
VLLM_TEMPORAL_ROOT=/LOCAL_DISK/livedraft-vllm \
CUDA_VISIBLE_DEVICES=0 TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4 \
bash shell/scripts/qwen3vl_temporal_service.sh serve <qwen3-vl-8b-instruct> \
  --served-model-name livestar-qwen3vl-instruct --host 127.0.0.1 --port 8012 \
  --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.5 \
  --enable-prefix-caching --seed 0 --limit-mm-per-prompt '{"image":32,"video":0}' \
  --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}'
```

`TEMPORAL_K=0` serves the plain baseline from the same runtime. Lookup supports greedy and sampled generation; prompt-logprob scoring disables drafts.
Lookup mode requires:
- `--max-num-seqs 1`, which the launcher sets;
- one GPU per service.

## 3. Frames and client

Freeze the frame evidence once (OpenCV environment). This writes the frames and `<inputs>/f1_r1/frame_manifest.jsonl`:

```bash
python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals --fps 1 --video-ids <ids.txt> --out-dir <inputs>
```

Run the B configuration (top-1 gate, `qwen3vl_1s_syntax_detail` prompt). The client does not change for lookup mode:

```bash
livedraft-vllm --backend qwen3vl --model-kind instruct --model-path <qwen3-vl-8b-instruct> \
  --clock virtual --frame-manifest <inputs>/f1_r1/frame_manifest.jsonl --video-ids <ids.txt> --input-fps 1 \
  --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt --gate-theta 13.5548 \
  --vllm-base-url http://127.0.0.1:8012 --out-dir <run>
```

A different prompt changes the speaking rate at the same threshold, so calibrate
the gate on a caller-supplied validation set before a new run.

`evaluate.vllm_eval.run_temporal_grid --jobs <jobs.json> --out-root <dir> --base-url <url>` runs a frozen job list against one endpoint and reuses only complete, provenance-matched jobs.

### Qwen3.5

The shared temporal runtime supports the whole Qwen3.5 family through the
unified `livedraft-vllm.patch`, which carries both the shared
scheduler/scoring work and the Qwen3.5-specific GDN state, fused
greedy-verification sampler and hybrid-prefill cudagraph guards;
the plugin accepts `qwen3_5`, `qwen3_5_moe`, `qwen3_5_text` and
`qwen3_5_moe_text`. Serve it like any other temporal model, with
`--max-num-seqs 1` and GDN-friendly cache settings (`--block-size 1024
--mamba-block-size 1024` for the 9B). GameWorld serves `qwen3.5-35b-a3b`
(`qwen3_5_moe`) in lookup mode.

### LiveStar-8B

LiveStar-8B is InternVideo2.5 (InternViT-300M + InternLM2.5-7B), fine-tuned with every frame merged from 256 to 16 tokens by ToMe. vLLM's InternVL has no merge step, so `integrations/vllm_livestar_model` adds one as a general vLLM plugin:

| file | role |
|---|---|
| `model.py` | Subclasses vLLM's InternVL. It sets the tokens per image to 16 and inserts the ToMe merge between pixel_shuffle and `mlp1`, where the HF code has it. |
| `tome.py` | Line-for-line port of the HF `merge_tokens`. `tests/test_livestar_vllm_model.py` checks it is bit-identical. |
| `checkpoint.py` | Builds the model directory `vllm serve` loads. |
| `__init__.py` | Registers `LiveStarChatModel`. |

`checkpoint.py` symlinks the weights and rewrites six small files:
- `config.json`: the plugin architecture and `num_tome_tokens=16`.
- The config class: a transformers 5 fix.
- `tokenizer.model`: the NUL piece 354, which new sentencepiece rejects, is renamed; every id keeps its number.
- The EOS declarations: unified on `<|im_end|>`, as LiveStar's `chat()` stops.

1. Prepare the HF directory `/LOCAL_DISK/models/LiveStar-8B-hf` first (see
   [DATA.md — Model Weights](DATA.md#model-weights)), then build the vLLM-ready
   model directory once with the plugin installed (§1):

   ```bash
   python -m livestar_vllm_model.checkpoint \
     --src /LOCAL_DISK/models/LiveStar-8B-hf \
     --out /LOCAL_DISK/models/LiveStar-8B-vllm
   ```

2. Serve with the model plugin enabled. The launcher appends the endpoint plugin `livestar_api` itself. One image tile per frame, no thumbnail:

   ```bash
   VLLM_TEMPORAL_ROOT=/LOCAL_DISK/livedraft-vllm \
   CUDA_VISIBLE_DEVICES=0 TEMPORAL_K=0 VLLM_PLUGINS=livestar_model \
   bash shell/scripts/qwen3vl_temporal_service.sh serve <livestar-8b-vllm> \
     --served-model-name livestar-8b --host 127.0.0.1 --port 8020 --trust-remote-code \
     --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.5 \
     --enable-prefix-caching --seed 0 --limit-mm-per-prompt '{"image":32,"video":0}' \
     --mm-processor-kwargs '{"min_dynamic_patch":1,"max_dynamic_patch":1,"dynamic_image_size":false,"use_thumbnail":false}'
   ```

3. Run the client with `--backend livestar_vllm`. LiveStar's B configuration keeps its native instruction (`qwen3vl_origin.txt`, identical to `streaming_infer.TASK_PROMPT`) and changes only the gate.
   - **`--l-max 160` is required.** The driver default of 2520 exceeds the 32-image limit.
   - **Arm A:** `--gate-k 0 --gate-alpha <α>` (mean-ppl rise gate).

   ```bash
   livedraft-vllm --backend livestar_vllm --model-kind instruct --model-path <livestar-8b-vllm> \
     --clock virtual --frame-manifest <inputs>/f1_r1/frame_manifest.jsonl --video-ids <ids.txt> --input-fps 1 \
     --task-prompt-file evaluate/prompts/qwen3vl_origin.txt --l-max 160 --gate-theta 1.0635 \
     --vllm-base-url http://127.0.0.1:8020 --out-dir <run>
   ```

Choose the LiveStar threshold for the target speaking rate in the same way as
the other backends.

## 4. Agreement-gated revision

By default, `livedraft-vllm` and `livedraft-livesports` run **online**
agreement-gated revision (`--history-session public-clip`, `--revision-ratio 0.1`),
replacing the live draft in place in both the output and the model history when
$\rho(y, y') \ge \gamma$ (see [METHOD.md §5](METHOD.md#5-online-revision-modes-and-ablation-flags)).

For post-hoc ablations on `--history-session inference` runs, `inference/revise.py`
can also apply the LCP fold offline without modifying inference history:

```bash
python -m evaluate.vllm_eval.derive_revise --run <temporal run> --ratio 0.1 --out-dir <folded>
python -m evaluate.vllm_eval.score_revise --run <folded>
```

## 5. Evaluation

| what | command | docs |
|---|---|---|
| Timing metrics for a run | `python -m evaluate.vllm_eval.score_revise --run <run>` | caller-supplied run |
| Content/Form quality judging | `python -m evaluate.omnistar.score_content_form_session <run>... --out-dir <dir> --tag <tag> --env <judge .env> --model gpt-5.4-mini --workers 128` | caller-supplied run |
| Report data export | `python -m evaluate.vllm_eval.report_temporal_results --help` | caller-supplied output |
| Figures from exported data | `python -m evaluate.omnistar.plot_rng_results --data-dir <report-data>` | caller-supplied output |

Reading rules:
- Compare arms at a matched speaking-rate target.
- Judge every arm you compare in one session.
