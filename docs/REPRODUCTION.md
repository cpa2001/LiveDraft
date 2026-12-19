# Quick Start and Full Benchmark Reproduction

This guide walks through a fast local setup (both CPU-only verification and a
first single-GPU streaming run) followed by full end-to-end reproduction steps
for **OmniStar-RNG**, **LiveSports-3K-CC**, **LivingScreen**, and **GameWorld**.

For background on the online algorithm, method options, and vLLM prompt-scoring
protocol, see [method overview](METHOD.md), [online public-clip](METHOD.md#5-online-revision-modes-and-ablation-flags),
and [vLLM streaming](STREAMING_CLIENT.md). Before running GPU benchmarks,
download model weights and datasets as described in [DATA.md](DATA.md).

It is recommended to use an agent to finish the deployment process.

---

## 1. Quick Start

### 1.1 CPU-only verification (no GPU, weights, or datasets)

Use this path to verify the package installation, run the core CPU test suite,
and render the shipped result tables and OmniStar curves.

1. **Clone the repository and create an isolated Python 3.10+ environment:**

   ```bash
   git clone https://github.com/cpa2001/LiveDraft.git
   cd LiveDraft

   python3 -m venv .venv-livedraft
   source .venv-livedraft/bin/activate

   export TMPDIR=/LOCAL_DISK/tmp
   export PIP_CACHE_DIR=/LOCAL_DISK/cache/pip
   export HF_HOME=/LOCAL_DISK/cache/hf
   export TRITON_CACHE_DIR=/LOCAL_DISK/cache/triton
   export CUDA_CACHE_PATH=/LOCAL_DISK/cache/cuda
   export TORCH_EXTENSIONS_DIR=/LOCAL_DISK/cache/torch_ext
   mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TRITON_CACHE_DIR" \
     "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
   ```

2. **Install a matching `torch`/`torchvision` pair for your platform, then install LiveDraft:**

   ```bash
   python -m pip install -r requirements/dev.txt   # livedraft.txt + test tools
   python -m pip install --no-deps -e .
   ```

3. **Verify the CLI entry points and CPU unit tests:**

   ```bash
   livedraft-vllm --help
   livedraft-livesports --help
   python -m pytest -q tests
   ```

4. [Optional] Rebuild the shipped summary tables and optional OmniStar SVG plots:

   You can rebuild the result with provided data, though this is not necessary
   for deployment.
   
   ```bash
   python -m reproduction.rebuild_results --benchmark all
   python -m reproduction.rebuild_results --benchmark omnistar \
     --plot /tmp/livedraft-omnistar.svg
   ```

   See [reproduction/README.md](../reproduction/README.md) for table scope and
   benchmark population notes.

---

### 1.2 Single-GPU first streaming run (`Qwen3-VL-8B-Instruct`)

> **Prerequisites:** Download `Qwen3-VL-8B-Instruct` to `/LOCAL_DISK/models/`
> (see [DATA.md — Model Weights](DATA.md#model-weights)) and `OmniStar-RNG` to
> `/LOCAL_DISK/datasets/omnistar` with a small `/LOCAL_DISK/ids_small.txt` (see
> [DATA.md — OmniStar-RNG](DATA.md#omnistar-rng)).

1. **Prepare and build the unified patched vLLM runtime in a dedicated environment:**

   Do not share this environment with Native upstream vLLM. See
   [runtime builds](../integrations/runtime_patches/README.md).

   ```bash
   # Inside a dedicated server virtual environment (.venv-vllm-livedraft)
   python integrations/vllm_livestar/prepare_temporal_runtime.py \
     --runtime livedraft --target /LOCAL_DISK/livedraft-vllm

   python -m pip wheel --no-build-isolation /LOCAL_DISK/livedraft-vllm \
     -w /LOCAL_DISK/wheels
   python -m pip install /LOCAL_DISK/wheels/vllm-*.whl

   # Endpoint plugin (add vllm_livestar_model as well when serving LiveStar-8B)
   python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
   python -m pip install --no-deps --no-build-isolation -e integrations/vllm_livestar_model
   ```

2. **Run a single-GPU compatibility smoke check:**

   ```bash
   CUDA_VISIBLE_DEVICES=0 python tools/validate_runtime.py \
     --model /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --temporal --lookup \
     --output /LOCAL_DISK/smoke/qwen3vl8b_livedraft.json
   ```

3. **Serve the model with `TEMPORAL_K=4` and history lookup enabled (`TEMPORAL_LOOKUP=1,4`):**

   One GPU per service; the launcher enforces `--max-num-seqs 1`.

   ```bash
   VLLM_ENV_PREFIX=/LOCAL_DISK/envs/vllm-livedraft \
   VLLM_TEMPORAL_ROOT=/LOCAL_DISK/livedraft-vllm \
   CUDA_VISIBLE_DEVICES=0 TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4 \
   bash shell/scripts/qwen3vl_temporal_service.sh serve \
     /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --served-model-name livestar-qwen3vl-instruct \
     --host 127.0.0.1 --port 8012 \
     --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.5 \
     --enable-prefix-caching --seed 0 \
     --limit-mm-per-prompt '{"image":32,"video":0}' \
     --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":262144}}'
   ```

4. **Prepare a small arrival manifest and run `livedraft-vllm`:**

   Run this in `.venv-livedraft` (default mode is `public-clip` + `temporal`).

   ```bash
   python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
     --data-root /LOCAL_DISK/datasets/omnistar \
     --video-ids /LOCAL_DISK/ids_small.txt \
     --fps 1 --out-dir /LOCAL_DISK/inputs/omnistar_1fps

   livedraft-vllm \
     --backend qwen3vl --model-kind instruct \
     --model-path /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --clock virtual \
     --frame-manifest /LOCAL_DISK/inputs/omnistar_1fps/f1_r1/frame_manifest.jsonl \
     --video-ids /LOCAL_DISK/ids_small.txt --input-fps 1 \
     --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt \
     --gate-theta 13.5548 \
     --vllm-base-url http://127.0.0.1:8012 \
     --out-dir /LOCAL_DISK/runs/quickstart_qwen3vl8b

   python -m evaluate.vllm_eval.score_revise \
     --run /LOCAL_DISK/runs/quickstart_qwen3vl8b
   ```

---

## 2. Environment Matrix, Pinned Upstreams & Shared Config

### 2.1 Isolated environments

Keep LiveDraft patched runtimes, clean Native upstream runtimes, evaluation
clients, and GameWorld workspaces in separate environments and processes:

| Environment | Python | Purpose | Isolation boundary |
| --- | --- | --- | --- |
| `.venv-vllm-livedraft` | 3.10+ | **LiveDraft vLLM server** (OmniStar, LiveSports, LivingScreen, GameWorld Ours) | Pinned vLLM + unified `livedraft-vllm.patch` + `integrations/vllm_livestar` (plus `vllm_livestar_model` for `LiveStar-8B`) |
| `.venv-vllm-native` | 3.10+ | **Native vLLM server** (LivingScreen & GameWorld Native baselines) | Clean upstream vLLM `58ad1f3b`, **no** LiveDraft plugins, run with `VLLM_PLUGINS=` |
| `.venv-livedraft` | 3.10+ | **Evaluation client** (OmniStar, LiveSports, LivingScreen) | `requirements/livedraft.txt` + `pip install --no-deps -e .` |
| `.venv-gameworld-ours` / `.venv-gameworld-native` | **3.12+** | **GameWorld clients** | `requirements/gameworld.txt` + Playwright; Ours and Native installed from separate prepared directories |

### 2.2 Pinned external upstream sources

Third-party upstream repositories are not bundled; fetch and prepare them from
their pinned commits (see [INSTALL.md](INSTALL.md) and
[DATA.md — Workspace & Downloads](DATA.md#recommended-workspace-layout)):

| Upstream | Pinned source / commit | Preparation command |
| --- | --- | --- |
| **vLLM** | `https://github.com/vllm-project/vllm` @ `58ad1f3b8973b23943107b51230d594050b42ec3` | `python integrations/vllm_livestar/prepare_temporal_runtime.py --runtime livedraft\|native --target <dir>` |
| **LivingScreen** | pinned commit `8c036d93373cddd7bcc689c1a7d66899944aa338` | Pass local checkout path via `--livingscreen <path>` |
| **LiveCC / LiveSports-3K-CC** | pinned commit `fdaa91e08861f72ece8166cb6571ed2f7fbac671` | Supply CC JSON and local video root |
| **GameWorld** | `https://github.com/gameworld-project/gameworld` branch `fine-control-400-steps-202608` @ `d550661ee1eface31a023181d79d03f070a68084` (do **not** use `main`) | `python gameworld-release/prepare_gameworld.py --mode ours\|native --target <dir>` |
| **GameWorld-Games** | `https://github.com/gameworld-project/GameWorld-Games` @ `55322928fa8bd51cb1719bd3807a32634aa5d3cb` + games `35`–`37` | Clone assets, then run `python gameworld-release/prepare_extra_games.py --games-root <path>` |

### 2.3 Shared paths and cache isolation

Set explicit paths and credentials locally before running full benchmarks (see
[DATA.md — Environment Variables & Credentials](DATA.md#environment-variables-and-credentials)
and [DATA.md — Model Weights](DATA.md#model-weights) for the full
`/LOCAL_DISK` layout and `judge.env` setup):

```bash
export LIVESTAR_OMNISTAR=/LOCAL_DISK/datasets/omnistar
export LIVESTAR_RESULTS=/LOCAL_DISK/results
export LIVESTAR_EVAL_ARTIFACTS=/LOCAL_DISK/eval_artifacts
export LIVESTAR_JUDGE_ENV=/LOCAL_DISK/secrets/judge.env  # contains OPENAI_API_KEY (and optional OPENAI_BASE_URL)
```

Keep resident vLLM services loaded between runs and clear prefix/session caches
via HTTP rather than restarting:

```bash
curl -X POST http://127.0.0.1:8012/v1/livestar/cache/clear
```

---

## 3. OmniStar-RNG (Main Benchmark)

> **Data & weights:** Download `OmniStar-RNG`, generate `video_ids.txt` (and
> optional `video_frames/` for HF `LiveStarPro`) following
> [DATA.md — OmniStar-RNG](DATA.md#omnistar-rng), and download the target
> backbone weights following [DATA.md — Model Weights](DATA.md#model-weights).

Supported backbones on the shared runtime: `Qwen3-VL-8B-Instruct`, `InternVL3-9B`,
`LiveStar-8B`, and `Qwen3.5-9B`. Baselines are `LiveStarPro` (official HF runtime)
and `vLLM` (same patched runtime with `TEMPORAL_K=0`).

1. **Freeze 1 FPS frame evidence and arrival manifest:**

   ```bash
   python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
     --data-root "$LIVESTAR_OMNISTAR" \
     --video-ids "$LIVESTAR_OMNISTAR/video_ids.txt" \
     --fps 1 --playback-rate 1.0 --workers 16 \
     --out-dir /LOCAL_DISK/inputs/omnistar_1fps
   ```

2. **Convert `LiveStar-8B` weights once (skip for other models):**

   ```bash
   python -m livestar_vllm_model.checkpoint \
     --src /LOCAL_DISK/models/LiveStar-8B-hf \
     --out /LOCAL_DISK/models/LiveStar-8B-vllm
   ```

3. **Launch the vLLM server for the target model and arm:**

   - **LiveDraft arm:** set `TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4`.
   - **vLLM trigger-then-decode baseline:** set `TEMPORAL_K=0` (unset `TEMPORAL_LOOKUP`).
   - **Model-specific serving flags:**
     - `Qwen3-VL-8B-Instruct` / `InternVL3-9B`: launch as in Quick Start §1.2.
     - `LiveStar-8B`: set `VLLM_PLUGINS=livestar_model`, pass `--trust-remote-code`, and set `--mm-processor-kwargs '{"min_dynamic_patch":1,"max_dynamic_patch":1,"dynamic_image_size":false,"use_thumbnail":false}'`.
     - `Qwen3.5-9B`: add GDN-friendly cache flags `--block-size 1024 --mamba-block-size 1024`.

4. **Run the online evaluation client and ablations:**

   ```bash
   livedraft-vllm \
     --backend qwen3vl --model-kind instruct \
     --model-path /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --clock virtual \
     --frame-manifest /LOCAL_DISK/inputs/omnistar_1fps/f1_r1/frame_manifest.jsonl \
     --video-ids "$LIVESTAR_OMNISTAR/video_ids.txt" --input-fps 1 \
     --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt \
     --gate-theta <calibrated_theta> \
     --vllm-base-url http://127.0.0.1:8012 \
     --out-dir "$LIVESTAR_RESULTS/omnistar/qwen3vl8b_livedraft"
   ```

   - For `LiveStar-8B`, pass `--backend livestar_vllm`, `--task-prompt-file evaluate/prompts/qwen3vl_origin.txt`, and `--l-max 160` (required to fit the 32-image prompt limit).
   - For batched threshold sweeps on one endpoint, use `python -m evaluate.vllm_eval.run_temporal_grid --jobs <jobs.json> --out-root <dir> --base-url <url>`.
   - Run ablations in separate online runs: `--gate-k 1|2|4`, `--revision-ratio 0.1|0.2|0.3`, `--revision-off`, and `--vllm-spec-decode off` (against `TEMPORAL_K=0`).
   - For the official HF `LiveStarPro` baseline (in its legacy transformers environment):

     ```bash
     python -m evaluate.omnistar.eval_omnistar_rng_pro \
       --model-path /LOCAL_DISK/models/LiveStar-8B-hf \
       --eval-file "$LIVESTAR_OMNISTAR/RNG_task_eval.jsonl" \
       --frames-root "$LIVESTAR_OMNISTAR" \
       --out-dir "$LIVESTAR_RESULTS/omnistar/livestar_pro_hf" --resume
     ```

5. **Score timing, judge quality in a single session, and export figures:**

   Compare arms at matched speaking-rate targets and judge all compared arms in
   one session using `gpt-5.4-mini`.

   ```bash
   # Timing and online-revision metrics / RNG metrics
   python -m evaluate.vllm_eval.score_revise \
     --run "$LIVESTAR_RESULTS/omnistar/qwen3vl8b_livedraft" \
     --gt "$LIVESTAR_OMNISTAR/RNG_task_eval.txt"
   python -m evaluate.omnistar.score_rng \
     --pred <pred.json> --gt "$LIVESTAR_OMNISTAR/RNG_task_eval.txt" --out-dir <score_dir>

   # Whole-video Content/Form and All-Resp judging across matched arms
   python -m evaluate.omnistar.score_content_form_session \
     "$LIVESTAR_RESULTS/omnistar/arm_baseline" \
     "$LIVESTAR_RESULTS/omnistar/qwen3vl8b_livedraft" \
     --gt "$LIVESTAR_OMNISTAR/RNG_task_eval.txt" --env "$LIVESTAR_JUDGE_ENV" \
     --model gpt-5.4-mini --workers 128 \
     --out-dir "$LIVESTAR_EVAL_ARTIFACTS/omnistar_cf" --tag main_cmp --resume

   python -m evaluate.omnistar.score_allresp_session \
     "$LIVESTAR_RESULTS/omnistar/arm_baseline" \
     "$LIVESTAR_RESULTS/omnistar/qwen3vl8b_livedraft" \
     --gt "$LIVESTAR_OMNISTAR/RNG_task_eval.txt" --env "$LIVESTAR_JUDGE_ENV" \
     --workers 128 \
     --out-dir "$LIVESTAR_EVAL_ARTIFACTS/omnistar_allresp" --tag main_cmp

   # Export summary data and render figures
   python -m evaluate.vllm_eval.report_temporal_results --help
   python -m evaluate.omnistar.plot_rng_results --data-dir <report_data_dir>
   ```

   For legacy SemCor / SumFluen pairs, see `evaluate.omnistar.build_sumfluen_allresp_pairs`
   and `evaluate.omnistar.score_semcor_sumfluen`.

---

## 4. LiveSports-3K-CC

> **Data & weights:** Download `stdKonjac/LiveSports-3K`, extract `GPT-4o.jsonl`
> from pinned `showlab/livecc`, and verify hashes (`--check-only`) following
> [DATA.md — LiveSports-3K](DATA.md#livesports-3k); download backbone weights
> following [DATA.md — Model Weights](DATA.md#model-weights).

1. **Prepare events and frozen arrival frames:**

   ```bash
   python -m evaluate.livesports_cc.prepare_livesports_cc \
     --cc-json /LOCAL_DISK/datasets/livesports_cc/cc.json \
     --videos-root /LOCAL_DISK/datasets/livesports_cc/videos \
     --baseline /LOCAL_DISK/datasets/livesports_cc/baseline.jsonl \
     --fps 1 --playback-rate 1.0 --workers 16 \
     --out-dir /LOCAL_DISK/inputs/livesports_cc --resume
   ```

2. **Serve the target model** with `.venv-vllm-livedraft`:
   - **LiveDraft arm:** set `TEMPORAL_K=8 TEMPORAL_LOOKUP=1,4` for `Qwen3-VL-8B`, `InternVL3-9B`, and `LiveStar-8B`, and `TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4` for `Qwen3.5-9B` (with `--block-size 1024 --mamba-block-size 1024`).
   - **vLLM baseline arm:** set `TEMPORAL_K=0` (unset `TEMPORAL_LOOKUP`).
   - Use `evaluate/prompts/qwen3vl_1s_syntax_detail.txt` for `Qwen3-VL-8B`, `InternVL3-9B`, and `Qwen3.5-9B`; retain the native prompt (`evaluate/prompts/qwen3vl_origin.txt` and `--l-max 160`) for `LiveStar-8B`.

3. **Run `livedraft-livesports` commentary generation:**

   ```bash
   livedraft-livesports \
     --backend qwen3vl --model-kind instruct \
     --model-path /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --events /LOCAL_DISK/inputs/livesports_cc/events.jsonl \
     --frame-manifest /LOCAL_DISK/inputs/livesports_cc/frame_manifest.jsonl \
     --event-ids /LOCAL_DISK/inputs/livesports_cc/subsets/full1702.txt \
     --task-prompt-file evaluate/prompts/qwen3vl_1s_syntax_detail.txt \
     --gate-theta <calibrated_theta> \
     --vllm-base-url http://127.0.0.1:8012 \
     --out-dir "$LIVESTAR_RESULTS/livesports_cc/qwen3vl8b_livedraft" \
     --resume
   ```

   Use `--shard-id` and `--num-shards` for manual sharding, or `python -m evaluate.livesports_cc.run_cc_pool` for multi-GPU event-level scheduling.

4. **Merge, validate coverage, and export campaign reports:**

   ```bash
   python -m evaluate.livesports_cc.merge_livesports_cc \
     --events /LOCAL_DISK/inputs/livesports_cc/events.jsonl \
     --event-ids /LOCAL_DISK/inputs/livesports_cc/subsets/full1702.txt \
     --run-dir "$LIVESTAR_RESULTS/livesports_cc/qwen3vl8b_livedraft"

   python -m evaluate.livesports_cc.validate_livesports_cc \
     --events /LOCAL_DISK/inputs/livesports_cc/events.jsonl \
     --baseline /LOCAL_DISK/datasets/livesports_cc/baseline.jsonl \
     --pred "$LIVESTAR_RESULTS/livesports_cc/qwen3vl8b_livedraft/predictions.jsonl" \
     --require-full \
     --out "$LIVESTAR_RESULTS/livesports_cc/qwen3vl8b_livedraft/validation.json"

   python -m evaluate.livesports_cc.report_livesports_cc \
     --campaign "$LIVESTAR_RESULTS/livesports_cc"

   python -m evaluate.livesports_cc.report_cc_curves \
     --campaign "$LIVESTAR_RESULTS/livesports_cc" \
     --session <judge_session_dir> \
     --out "$LIVESTAR_EVAL_ARTIFACTS/livesports_cc_curves"
   ```

---

## 5. LivingScreen (GUI Agent)

> **Data & weights:** Clone LivingScreen (`8c036d93373cddd7bcc689c1a7d66899944aa338`)
> and place `FakeSV`, `LiveBot`, and `Video-SafetyBench` under `static/data/`
> following [DATA.md — LivingScreen](DATA.md#livingscreen); download backbone
> weights following [DATA.md — Model Weights](DATA.md#model-weights).

Requires a local checkout of pinned LivingScreen (`8c036d93373cddd7bcc689c1a7d66899944aa338`)
and a browser binary (`--browser-executable`).

1. **Audit and extract LivingScreen task media:**

   ```bash
   python -m evaluate.livingscreen.prepare_data \
     --livingscreen /LOCAL_DISK/upstream/LivingScreen \
     --out /LOCAL_DISK/inputs/livingscreen_audit \
     --extract --workers 8
   ```

2. **Start separate vLLM endpoints:**

   - **LiveDraft Ours server** (`.venv-vllm-livedraft`): launch via `qwen3vl_temporal_service.sh` with `TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4` (exposes `local_prompt_logprobs_v1`).
   - **Native baseline server** (`.venv-vllm-native`): launch clean upstream `vllm serve` with `VLLM_PLUGINS=`.

3. **Run Ours and Native evaluators:**

   ```bash
   # LiveDraft Ours
   python -m evaluate.livingscreen.streaming_eval \
     --livingscreen /LOCAL_DISK/upstream/LivingScreen \
     --base-url http://127.0.0.1:8012 \
     --model <served_model_name> \
     --model-path /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --data-audit /LOCAL_DISK/inputs/livingscreen_audit \
     --temporal-k 4 --seed 7 \
     --out "$LIVESTAR_RESULTS/livingscreen/ours"

   # Clean Native baseline
   python -m evaluate.livingscreen.native_eval \
     --livingscreen /LOCAL_DISK/upstream/LivingScreen \
     --base-url http://127.0.0.1:8013 \
     --model <native_served_model_name> \
     --model-path /LOCAL_DISK/models/Qwen3-VL-8B-Instruct \
     --data-audit /LOCAL_DISK/inputs/livingscreen_audit \
     --seed 7 \
     --out "$LIVESTAR_RESULTS/livingscreen/native"
   ```

4. **Read and aggregate saved results:**

   ```bash
   python -m evaluate.livingscreen.read_results \
     "$LIVESTAR_RESULTS/livingscreen/ours" \
     --out "$LIVESTAR_EVAL_ARTIFACTS/livingscreen_ours.json"
   ```

---

## 6. GameWorld (Real-Time Game Agent, 33 Games / 153 Tasks)

> **Architecture & data rules:** GameWorld never applies commentary `public-clip`
> caption-overwrite rules. Assemble and install Ours (`--mode ours`) and Native
> (`--mode native`) in separate directories, virtual environments, and vLLM
> servers. Keep `recent2` (`native_recent`) and `recent1+STM1` (`native_recent_stm1`)
> as separate profiles. See [DATA.md — GameWorld](DATA.md#gameworld),
> [DATA.md — Model Weights](DATA.md#model-weights),
> [gameworld-release/README.md](../gameworld-release/README.md), and
> [gameworld-release/patches/README.md](../gameworld-release/patches/README.md).

1. **Assemble separate Ours and Native workspaces** from upstream branch
   `fine-control-400-steps-202608` at commit `d550661ee1eface31a023181d79d03f070a68084`
   (do **not** use upstream `main`):

   ```bash
   cd gameworld-release

   git clone --branch fine-control-400-steps-202608 \
     https://github.com/gameworld-project/gameworld.git /LOCAL_DISK/gameworld-upstream
   git -C /LOCAL_DISK/gameworld-upstream checkout d550661ee1eface31a023181d79d03f070a68084

   python prepare_gameworld.py --mode ours \
     --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-ours
   python prepare_gameworld.py --mode native \
     --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-native
   ```

2. **Prepare all 33 games (153 tasks) including supplemental games `35`–`37`:**

   ```bash
   git clone https://github.com/gameworld-project/GameWorld-Games.git \
     /LOCAL_DISK/gameworld-games
   git -C /LOCAL_DISK/gameworld-games checkout 55322928fa8bd51cb1719bd3807a32634aa5d3cb

   python prepare_extra_games.py --games-root /LOCAL_DISK/gameworld-games
   ```

3. **Install Ours and Native into separate Python 3.12+ environments:**

   ```bash
   # In .venv-gameworld-ours (Python 3.12+)
   python -m pip install -r ../requirements/livedraft.txt -r ../requirements/gameworld.txt
   python -m pip install --no-deps --no-build-isolation -e .. -e /LOCAL_DISK/gameworld-ours
   playwright install chromium

   # In .venv-gameworld-native (Python 3.12+; no LiveDraft server plugins)
   python -m pip install -r ../requirements/gameworld.txt
   python -m pip install --no-deps --no-build-isolation -e /LOCAL_DISK/gameworld-native
   playwright install chromium
   ```

4. **Run CPU boundary tests and `--validate-only` preflight checks:**

   ```bash
   PYTHONPATH=.:..:../inference:../integrations/vllm_livestar:benchmark/scripts \
     python -m pytest -q tests

   gameworld-profile benchmark/profiles/qwen35_9b_native_recent_stm1.json
   gameworld-rt --config 02_another-gentlemans-adventure+02_01+qwen3-vl-8b-instruct \
     --harness livestar-wait-gate --seed 7 \
     --out-dir /LOCAL_DISK/gw_validate --validate-only

   # Inside .venv-gameworld-native
   gameworld-native --profile benchmark/profiles/qwen35_9b_native.json --validate-only
   ```

5. **Run single-task checks or full 153-task campaigns against isolated servers:**

   - **Ours server** (`.venv-vllm-livedraft`): serve with `TEMPORAL_K=4 TEMPORAL_LOOKUP=1,4` (plus `--block-size 1024 --mamba-block-size 1024` for `Qwen3.5-9B`).
   - **Native server** (`.venv-vllm-native`): serve clean upstream vLLM with `VLLM_PLUGINS=` and record its PID and process start ticks in a registry JSON for `gameworld-native --registry` verification.

   ```bash
   # Single task — Ours (in .venv-gameworld-ours)
   gameworld-rt \
     --config 02_another-gentlemans-adventure+02_01+qwen3.5-9b \
     --harness livestar-wait-gate \
     --experiment-profile benchmark/profiles/qwen35_9b_native_recent_stm1.json \
     --model-endpoint http://127.0.0.1:19020 \
     --model-path /LOCAL_DISK/models/Qwen3.5-9B \
     --games-root /LOCAL_DISK/gameworld-games \
     --allow-speculative-runtime --seed 7 \
     --out-dir "$LIVESTAR_RESULTS/gameworld/ours_single"

   # Single task — Native (in .venv-gameworld-native)
   gameworld-native \
     --profile benchmark/profiles/qwen35_9b_native.json \
     --game 02_another-gentlemans-adventure --task 02_01 \
     --games-root /LOCAL_DISK/gameworld-games \
     --endpoint http://127.0.0.1:19030 \
     --registry /LOCAL_DISK/registries/native_qwen35_9b.json \
     --port 18130 \
     --out "$LIVESTAR_RESULTS/gameworld/native_single"

   # Full 153-task campaign (validate plan first, then execute)
   gameworld-campaign /LOCAL_DISK/plans/gameworld_153.json
   gameworld-campaign /LOCAL_DISK/plans/gameworld_153.json --execute
   ```

6. **Compute paired 153-task and common-success timing summaries:**

   Aggregate saved per-task records from Ours and Native runs with
   `gameworld-release/tools/result_summary.py` (run
   `python -m tools.result_summary --help` inside `gameworld-release/` or a
   prepared GameWorld workspace).
