# Data Preparation

LiveDraft is training-free, so data is only needed for evaluation. No videos,
model weights, judge logs, or game assets are bundled with this repository;
obtain each benchmark from its official release under its own license. The
summary numbers behind every paper table are shipped in
[`reproduction/data/`](../reproduction/data) and need no download.

| Benchmark | Task | Scale used in the paper | Source |
| --- | --- | --- | --- |
| OmniStar-RNG | Streaming video commentary | 200 test videos, 993 events, 1 FPS | [LiveStar](https://arxiv.org/abs/2511.05299) |
| LiveSports-3K | Live sports commentary | 1,702 events | [LiveCC](https://github.com/showlab/livecc) (pinned commit `fdaa91e0`) |
| LivingScreen | Streaming GUI agents | 499 tasks | [LivingScreen](https://arxiv.org/abs/2606.04701) (pinned commit `8c036d93`) |
| GameWorld | Real-time game agents | 153 tasks across 33 games | [GameWorld](https://github.com/gameworld-project/gameworld) + [GameWorld-Games](https://github.com/gameworld-project/GameWorld-Games) |

Exact pinned commits are listed in [INSTALL.md](INSTALL.md#3-external-upstream-sources).

## Where data lives

Point the evaluators at local copies through environment variables. Each has a
repository-relative default (see `evaluate/common/paths.py`).

| Variable | Contents | Default |
| --- | --- | --- |
| `LIVESTAR_OMNISTAR` | OmniStar-RNG videos and annotations | `<repo>/OmniStar-RNG` |
| `LIVESTAR_RESULTS` | Run outputs | `<repo>/eval_result` |
| `LIVESTAR_EVAL_ARTIFACTS` | Judge sessions and reports | `<repo>/artifacts/evaluation` |
| `LIVESTAR_JUDGE_ENV` | File with `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`) for the LLM judge | `<repo>/.env` |

Never commit the judge key file; `.env` is git-ignored.

## OmniStar-RNG

The frame-extraction and scoring scripts read the following files:

```text
$LIVESTAR_OMNISTAR/
├── RNG_task_eval.jsonl      # per-video samples (frame list and prompts)
├── RNG_task_eval.txt        # ground-truth narration with event timestamps
├── videos/<video_id>.mp4    # source videos (some releases also use videos_2/)
└── ...
```

Freeze causal 1 FPS arrivals once and reuse them for every system, so all arms
see identical frame evidence:

```bash
python -m evaluate.vllm_eval.prepare_qwen3vl_arrivals \
    --data-root "$LIVESTAR_OMNISTAR" --video-ids video_ids.txt \
    --fps 1 --playback-rate 1.0 --workers 16 \
    --out-dir inputs/omnistar_1fps
```

This writes `frames/<video_id>/`, a `frame_manifest.jsonl` per rate, and a
`summary.json` with source hashes. `ffprobe` and `opencv-python` are required.

## LiveSports-3K

```bash
python -m evaluate.livesports_cc.prepare_livesports_cc \
    --cc-json /path/to/livesports_cc/cc.json \
    --videos-root /path/to/livesports_cc/videos \
    --baseline /path/to/livesports_cc/baseline.jsonl \
    --fps 1 --out-dir inputs/livesports_cc --resume
```

`baseline.jsonl` holds the GPT-4o reference commentary that win rates are
judged against.

## LivingScreen

Check out the pinned LivingScreen commit, then build the task audit once:

```bash
python -m evaluate.livingscreen.prepare_data \
    --livingscreen /path/to/LivingScreen --out inputs/livingscreen_audit
```

## GameWorld

GameWorld is assembled into separate LiveDraft and Native workspaces from the
pinned upstream branch, plus three supplemental games (35 to 37):

```bash
python gameworld-release/prepare_gameworld.py --mode ours   --target /path/to/gw-ours
python gameworld-release/prepare_gameworld.py --mode native --target /path/to/gw-native
python gameworld-release/prepare_extra_games.py --games-root /path/to/GameWorld-Games
```

See [gameworld-release/README.md](../gameworld-release/README.md) for details,
and [REPRODUCTION.md](REPRODUCTION.md) for the full run and scoring commands of
every benchmark.
