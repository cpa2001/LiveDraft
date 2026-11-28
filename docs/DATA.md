# Data Preparation

This is an instruction on how to prepare each benchmark. Notice that the
summary numbers behind every paper table are shipped in
[`reproduction/data/`](../reproduction/data) and need no download.

| Benchmark | Task | Scale used in the paper | Source |
| --- | --- | --- | --- |
| OmniStar-RNG | Streaming video commentary | 200 test videos, 993 events, 1 FPS | [LiveStar](https://arxiv.org/abs/2511.05299) |
| LiveSports-3K | Live sports commentary | 1,702 events | [LiveCC](https://github.com/showlab/livecc) (pinned commit `fdaa91e0`) |
| LivingScreen | Streaming GUI agents | 499 tasks | [LivingScreen](https://arxiv.org/abs/2606.04701) (pinned commit `8c036d93`) |
| GameWorld | Real-time game agents | 153 tasks across 33 games | [GameWorld](https://github.com/gameworld-project/gameworld) + [GameWorld-Games](https://github.com/gameworld-project/GameWorld-Games) |

Exact pinned upstream commits are listed in
[INSTALL.md](INSTALL.md#3-external-upstream-sources). Once data and weights are
in place, follow [REPRODUCTION.md](REPRODUCTION.md) for serving and end-to-end
evaluation commands.

## Recommended Workspace Layout

Every `/LOCAL_DISK` path below (and in [REPRODUCTION.md](REPRODUCTION.md)) is a
placeholder for any local fast-storage directory with sufficient disk space;
adjust it freely as long as your CLI flags and environment variables match.

```text
/LOCAL_DISK/
├── cache/                     # TMPDIR, PIP_CACHE_DIR, HF_HOME, TRITON_CACHE_DIR, ...
├── wheels/                    # Built vLLM wheel(s)
├── livedraft-vllm/            # Patched vLLM checkout (--runtime livedraft)
├── native-vllm/               # Clean upstream vLLM checkout (--runtime native)
├── upstream/
│   ├── LivingScreen/          # BITHLP/LivingScreen @ 8c036d93 (with static/data/*)
│   └── livecc/                # showlab/livecc @ fdaa91e0 (for GPT-4o.jsonl baseline)
├── gameworld-upstream/        # gameworld-project/gameworld (fine-control-400-steps-202608)
├── gameworld-ours/            # Prepared via prepare_gameworld.py --mode ours
├── gameworld-native/          # Prepared via prepare_gameworld.py --mode native
├── gameworld-games/           # GameWorld-Games @ 55322928 + extra games 35–37
├── models/
│   ├── Qwen3-VL-8B-Instruct/
│   ├── InternVL3-9B/
│   ├── LiveStar-8B-hf/        # Raw HF weights (or assembled snapshot with inference/ code)
│   ├── LiveStar-8B-vllm/      # Converted once via livestar_vllm_model.checkpoint
│   ├── Qwen3.5-9B/
│   └── Qwen3-VL-32B-Instruct-FP8/
├── datasets/
│   ├── omnistar/              # $LIVESTAR_OMNISTAR (OmniStar-RNG)
│   └── livesports_cc/         # LiveSports-3K-CC JSON, videos/, and GPT-4o baseline
├── inputs/                    # Frozen 1 FPS frame manifests & LivingScreen audit
├── results/                   # $LIVESTAR_RESULTS (model run outputs)
├── eval_artifacts/            # $LIVESTAR_EVAL_ARTIFACTS (judge sessions & reports)
└── secrets/
    └── judge.env              # $LIVESTAR_JUDGE_ENV (never commit)
```

## Environment Variables and Credentials

Point the evaluators at local copies through environment variables. Each has a
repository-relative default (see `evaluate/common/paths.py`):

| Variable | Contents | Default |
| --- | --- | --- |
| `LIVESTAR_OMNISTAR` | OmniStar-RNG videos and annotations | `<repo>/OmniStar-RNG` |
| `LIVESTAR_RESULTS` | Run outputs | `<repo>/eval_result` |
| `LIVESTAR_EVAL_ARTIFACTS` | Judge sessions and reports | `<repo>/artifacts/evaluation` |
| `LIVESTAR_JUDGE_ENV` | File with `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) for the LLM judge | `<repo>/.env` |

Export the shared paths in your shell before running benchmarks:

```bash
export LIVESTAR_OMNISTAR=/LOCAL_DISK/datasets/omnistar
export LIVESTAR_RESULTS=/LOCAL_DISK/results
export LIVESTAR_EVAL_ARTIFACTS=/LOCAL_DISK/eval_artifacts
export LIVESTAR_JUDGE_ENV=/LOCAL_DISK/secrets/judge.env
```

LLM-as-a-judge scoring (`gpt-5.4-mini` for OmniStar-RNG and LiveSports-3K-CC)
reads credentials from `$LIVESTAR_JUDGE_ENV`. Create it locally and never
commit it (`.env` is git-ignored):

```bash
mkdir -p /LOCAL_DISK/secrets
cat <<'EOF' > /LOCAL_DISK/secrets/judge.env
OPENAI_API_KEY=sk-...
# Optional: custom OpenAI-compatible endpoint
# OPENAI_BASE_URL=https://api.openai.com/v1
EOF
chmod 600 /LOCAL_DISK/secrets/judge.env
```

## Model Weights

Install the Hugging Face CLI (`pip install -U huggingface_hub`) and download
only the backbones you plan to evaluate into `/LOCAL_DISK/models/`. Prefix
commands with `HF_ENDPOINT=https://hf-mirror.com` if `huggingface.co` is slow
or unreachable.

| Model | Benchmarks | Hugging Face Repo | Local Directory |
| --- | --- | --- | --- |
| `Qwen3-VL-8B-Instruct` | OmniStar-RNG, LiveSports-3K-CC, LivingScreen | `Qwen/Qwen3-VL-8B-Instruct` | `/LOCAL_DISK/models/Qwen3-VL-8B-Instruct` |
| `InternVL3-9B` | OmniStar-RNG, LiveSports-3K-CC, LivingScreen | `OpenGVLab/InternVL3-9B` | `/LOCAL_DISK/models/InternVL3-9B` |
| `LiveStar-8B` | OmniStar-RNG, LiveSports-3K-CC | `yzy666/LiveStar_8B` | `/LOCAL_DISK/models/LiveStar-8B-hf` |
| `Qwen3.5-9B` | OmniStar-RNG, LiveSports-3K-CC, GameWorld | `Qwen/Qwen3.5-9B` | `/LOCAL_DISK/models/Qwen3.5-9B` |
| `Qwen3-VL-32B-Instruct-FP8` | GameWorld | `Qwen/Qwen3-VL-32B-Instruct-FP8` | `/LOCAL_DISK/models/Qwen3-VL-32B-Instruct-FP8` |

```bash
mkdir -p /LOCAL_DISK/models

hf download Qwen/Qwen3-VL-8B-Instruct      --local-dir /LOCAL_DISK/models/Qwen3-VL-8B-Instruct
hf download OpenGVLab/InternVL3-9B         --local-dir /LOCAL_DISK/models/InternVL3-9B
hf download yzy666/LiveStar_8B             --local-dir /LOCAL_DISK/models/LiveStar-8B-hf
hf download Qwen/Qwen3.5-9B                --local-dir /LOCAL_DISK/models/Qwen3.5-9B
hf download Qwen/Qwen3-VL-32B-Instruct-FP8 --local-dir /LOCAL_DISK/models/Qwen3-VL-32B-Instruct-FP8
```

> **Note for `LiveStar-8B`:** `LiveDraft/inference/` ships only the `.py`
> remote-code files (`configuration_livestar_*.py`, `modeling_livestar_*.py`,
> `conversation.py`, `tokenization_internlm2.py`), not third-party
> `config.json`, `tokenizer.model`, or `model.safetensors.index.json`.
>
> 1. Download `yzy666/LiveStar_8B` into `/LOCAL_DISK/models/LiveStar-8B-hf`.
> 2. If that directory contains only `*.safetensors` (without `config.json`,
>    `tokenizer.model`, or `model.safetensors.index.json`), clone upstream
>    [`sotayang/LiveStar`](https://github.com/sotayang/LiveStar) and copy its
>    config and tokenizer files from `LiveStar/inference/` into
>    `/LOCAL_DISK/models/LiveStar-8B-hf` (or assemble an immutable snapshot using
>    `LiveStar/inference/` as `--code-source`):
>
>    ```bash
>    python -m evaluate.livesports_cc.prepare_livestar_checkpoint \
>      --code-source /LOCAL_DISK/upstream/LiveStar/inference \
>      --weights-source /LOCAL_DISK/models/LiveStar-8B-hf \
>      --out /LOCAL_DISK/models/LiveStar-8B-snapshot
>    ```
>
> 3. Ensure the `.py` remote-code files from `inference/` are present in the
>    assembled HF directory (`/LOCAL_DISK/models/LiveStar-8B-hf` or
>    `/LOCAL_DISK/models/LiveStar-8B-snapshot`).
> 4. Convert it once for vLLM serving:
>
>    ```bash
>    python -m livestar_vllm_model.checkpoint \
>      --src /LOCAL_DISK/models/LiveStar-8B-hf \
>      --out /LOCAL_DISK/models/LiveStar-8B-vllm
>    ```

## OmniStar-RNG

Download the dataset from Hugging Face into `$LIVESTAR_OMNISTAR`:

```bash
hf download yzy666/OmniStar-RNG --repo-type dataset \
  --local-dir "$LIVESTAR_OMNISTAR"
```

The frame-extraction and scoring scripts read the following layout:

```text
$LIVESTAR_OMNISTAR/
├── RNG_task_eval.jsonl      # per-video samples (200 videos; frame list and prompts)
├── RNG_task_eval.txt        # ground-truth narration with event timestamps
├── videos/<video_id>.mp4    # source videos (prepare_qwen3vl_arrivals also checks videos_2/)
├── videos_2/<video_id>.mp4  # optional overflow split on Hugging Face
└── video_frames/<vid>/      # only needed for legacy HF LiveStarPro (eval_omnistar_rng_pro)
```

Generate the full 200-video ID list (and an optional 5-video subset for the
single-GPU Quick Start) from `RNG_task_eval.jsonl`:

```bash
python -c '
import json, os, pathlib
root = pathlib.Path(os.environ["LIVESTAR_OMNISTAR"])
ids = [pathlib.Path(json.loads(l)["image"][0]).parent.name
       for l in (root / "RNG_task_eval.jsonl").read_text().splitlines() if l.strip()]
(root / "video_ids.txt").write_text("\n".join(ids) + "\n")
'
head -n 5 "$LIVESTAR_OMNISTAR/video_ids.txt" > /LOCAL_DISK/ids_small.txt
```

Freeze causal 1 FPS arrivals once and reuse them for every vLLM system so all
arms see identical frame evidence (`ffprobe` and `opencv-python` required):

```bash
python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
  --data-root "$LIVESTAR_OMNISTAR" --video-ids "$LIVESTAR_OMNISTAR/video_ids.txt" \
  --fps 1 --playback-rate 1.0 --workers 16 \
  --out-dir /LOCAL_DISK/inputs/omnistar_1fps
```

This writes `frames/<video_id>/`, a `frame_manifest.jsonl` per rate (under
`f1_r1/`), and a `summary.json` with source hashes. If you also run the legacy
HF `LiveStarPro` baseline (`evaluate.omnistar.eval_omnistar_rng_pro`), merge
`videos_2/*` into `videos/` and extract `video_frames/` using
`utils/extract_video_frame.py` from the upstream
[LiveStar](https://github.com/sotayang/LiveStar) repository.

## LiveSports-3K

LiveSports-3K-CC requires (a) the benchmark event JSON and source videos from
`stdKonjac/LiveSports-3K` (`LiveSports_3K_CC` split), and (b) the GPT-4o
reference commentary `GPT-4o.jsonl` from the pinned `showlab/livecc`
repository (`fdaa91e08861f72ece8166cb6571ed2f7fbac671`):

```bash
# 1. Benchmark videos & CC metadata (Hugging Face)
hf download stdKonjac/LiveSports-3K --repo-type dataset \
  --local-dir /LOCAL_DISK/datasets/livesports_cc

# 2. Pinned LiveCC repo for the GPT-4o reference baseline
git clone https://github.com/showlab/livecc.git /LOCAL_DISK/upstream/livecc
git -C /LOCAL_DISK/upstream/livecc checkout fdaa91e08861f72ece8166cb6571ed2f7fbac671
cp /LOCAL_DISK/upstream/livecc/evaluation/livesports3kcc/captions/GPT-4o.jsonl \
  /LOCAL_DISK/datasets/livesports_cc/baseline.jsonl
```

Place (or symlink) the extracted CC JSON, video directory, and baseline so that
`/LOCAL_DISK/datasets/livesports_cc/` contains:

```text
/LOCAL_DISK/datasets/livesports_cc/
├── cc.json          # LiveSports-3K-CC event list (1,702 events; verified by SHA256)
├── videos/          # Video files matching the relative "video" field in cc.json
└── baseline.jsonl   # GPT-4o reference commentary (from livecc GPT-4o.jsonl)
```

Verify the official input SHA256 hashes and video paths first, then freeze the
PTS-audited 1 FPS event frames (`ffprobe` and `opencv-python` required):

```bash
python -m evaluate.livesports_cc.prepare_livesports_cc \
  --cc-json /LOCAL_DISK/datasets/livesports_cc/cc.json \
  --videos-root /LOCAL_DISK/datasets/livesports_cc/videos \
  --baseline /LOCAL_DISK/datasets/livesports_cc/baseline.jsonl \
  --check-only

python -m evaluate.livesports_cc.prepare_livesports_cc \
  --cc-json /LOCAL_DISK/datasets/livesports_cc/cc.json \
  --videos-root /LOCAL_DISK/datasets/livesports_cc/videos \
  --baseline /LOCAL_DISK/datasets/livesports_cc/baseline.jsonl \
  --fps 1 --playback-rate 1.0 --workers 16 \
  --out-dir /LOCAL_DISK/inputs/livesports_cc --resume
```

This writes `events.jsonl`, `frame_manifest.jsonl`, and frozen subset lists
under `subsets/{smoke8,dev100,full1702}.txt`.

## LivingScreen

Clone the pinned LivingScreen repository into `/LOCAL_DISK/upstream/LivingScreen`:

```bash
git clone https://github.com/BITHLP/LivingScreen.git /LOCAL_DISK/upstream/LivingScreen
git -C /LOCAL_DISK/upstream/LivingScreen checkout 8c036d93373cddd7bcc689c1a7d66899944aa338
```

LivingScreen references three external short-video datasets under
`/LOCAL_DISK/upstream/LivingScreen/static/data/`. Obtain them from their
official releases and place them at the paths expected by
`evaluate.livingscreen.prepare_data --extract`:

| Dataset | Official Source | Expected Path under `LivingScreen/static/data/` |
| --- | --- | --- |
| **FakeSV** | `https://github.com/ICTMCG/FakeSV` | `FakeSV/videos.zip` and `FakeSV/dataset/data_complete.json` |
| **LiveBot** | `https://github.com/lancopku/livebot` | `livebot/videos/*.mp4` (or `LiveBot/videos/*.mp4`) |
| **Video-SafetyBench** | `BAAI/Video-SafetyBench` (Hugging Face dataset) | `Video-SafetyBench/video.tar.gz` |

```text
/LOCAL_DISK/upstream/LivingScreen/
├── data/
│   ├── gui_action.json
│   ├── cross_source_understanding.json
│   └── close_end_application.json
└── static/data/
    ├── FakeSV/
    │   ├── videos.zip
    │   └── dataset/data_complete.json
    ├── livebot/
    │   └── videos/<video>.mp4
    └── Video-SafetyBench/
        └── video.tar.gz
```

Extract only the referenced task videos (preserving archives, creating
required symlinks, and auditing every task with `ffprobe`):

```bash
python -m evaluate.livingscreen.prepare_data \
  --livingscreen /LOCAL_DISK/upstream/LivingScreen \
  --out /LOCAL_DISK/inputs/livingscreen_audit \
  --extract --workers 8
```

## GameWorld

GameWorld is assembled into separate LiveDraft (`--mode ours`) and Native
(`--mode native`) workspaces from upstream branch
`fine-control-400-steps-202608` at commit
`d550661ee1eface31a023181d79d03f070a68084` (do **not** use upstream `main`),
plus the 33-game asset repository (`GameWorld-Games` @
`55322928fa8bd51cb1719bd3807a32634aa5d3cb` and supplemental games `35`–`37`):

```bash
cd gameworld-release

git clone --branch fine-control-400-steps-202608 \
  https://github.com/gameworld-project/gameworld.git /LOCAL_DISK/gameworld-upstream
git -C /LOCAL_DISK/gameworld-upstream checkout d550661ee1eface31a023181d79d03f070a68084

python prepare_gameworld.py --mode ours \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-ours
python prepare_gameworld.py --mode native \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-native

git clone https://github.com/gameworld-project/GameWorld-Games.git \
  /LOCAL_DISK/gameworld-games
git -C /LOCAL_DISK/gameworld-games checkout 55322928fa8bd51cb1719bd3807a32634aa5d3cb
python prepare_extra_games.py --games-root /LOCAL_DISK/gameworld-games
```

### Supplemental Games (35–37)

`GameWorld-Games` only contains games `01`–`34` (30 of the 33 evaluated
single-player games / 150 of 153 tasks). The 3 remaining games (`35_columns`,
`36_dr-mario`, `37_puyo-puyo`) are assembled from their pinned upstream
repositories (`jcfieldsdev/columns` @ `8c6f90c6`, `kedholmmoch/Dr-Mario-JS` @
`eee7bb5c`, `shjang1007/puyo-puyo` @ `6814ab86`, plus jQuery 2.2.4) into
`<games-root>/benchmark/{35_columns,36_dr-mario,37_puyo-puyo}` by
`prepare_extra_games.py`.

By default, `prepare_extra_games.py` fetches those three repositories and jQuery
2.2.4 automatically online. On offline machines, pre-clone the three repositories
under `<upstream-dir>/{35_columns,36_dr-mario,37_puyo-puyo}` and download
`jquery-2.2.4.min.js`, then run:

```bash
python prepare_extra_games.py \
  --games-root /LOCAL_DISK/gameworld-games \
  --upstream-dir /LOCAL_DISK/extra-games-upstream \
  --jquery-path /LOCAL_DISK/jquery-2.2.4.min.js
```

See
[gameworld-release/patches/extra_games/README.md](../gameworld-release/patches/extra_games/README.md)
for full commit hashes, upstream licenses, and patch details,
[gameworld-release/README.md](../gameworld-release/README.md) for workspace
and wheel packaging details, and [REPRODUCTION.md](REPRODUCTION.md) for the
full run and scoring commands of every benchmark.
