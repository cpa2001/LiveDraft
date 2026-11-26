# Independent GameWorld runtime preparation

The public release pins upstream
[`gameworld-project/gameworld`](https://github.com/gameworld-project/gameworld)
on branch `fine-control-400-steps-202608` at commit
`d550661ee1eface31a023181d79d03f070a68084` instead of vendoring third-party
upstream source trees.

> **Important:** Do **not** use the upstream `main` branch. The `main` branch
> differs across ~50 files and does not match the 400-step Fine-Control
> protocol used in our evaluation.

## Modes and isolation

- `ours` (`gameworld-ours.patch`): patches 7 upstream files (adds fast memory
  round snapshots, optional `ResponseAdapter` injection in `GeneralAgent`,
  classmethod tool-call parsing helpers, local Qwen model presets,
  `png_encoding="speed"` / in-memory CDP capture, HTTP server readiness polling,
  and `game_base_dir` / `png_encoding` forwarding), overwrites the package
  config/lazy-loader files (`pyproject.toml`, `runtime/__init__.py`,
  `tools/__init__.py`, `README.md`, `.gitignore`), and overlays the LiveDraft
  real-time harness, profiles, tools, and tests.
- `native` (`gameworld-native.patch`): patches only
  `agents/mm_agents/qwen3_vl_general/models.yaml` to register the local native
  presets, overwrites `pyproject.toml`, and overlays the isolated Native worker
  (`__init__.py`, `setup.py`, `summary.py`, `worker.py`).

Always prepare `--mode ours` and `--mode native` into **separate** target
directories and install them into **separate** virtual environments.

## Usage

### Option A: User-cloned upstream repository

```sh
git clone --branch fine-control-400-steps-202608 \
  https://github.com/gameworld-project/gameworld.git /LOCAL_DISK/gameworld-upstream
git -C /LOCAL_DISK/gameworld-upstream checkout d550661ee1eface31a023181d79d03f070a68084

python prepare_gameworld.py --mode ours \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-ours
python prepare_gameworld.py --mode native \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-native
```

### Option B: Automatic clone via `prepare_gameworld.py`

```sh
python prepare_gameworld.py --mode ours --target /LOCAL_DISK/gameworld-ours
python prepare_gameworld.py --mode native --target /LOCAL_DISK/gameworld-native
```

## Extra catalog YAMLs and game assets

Both modes receive the 6 retained extra catalog YAML definitions under
`catalog/` (`35_columns`, `36_dr-mario`, `37_puyo-puyo`). Note that the public
[`gameworld-project/GameWorld-Games`](https://github.com/gameworld-project/GameWorld-Games)
asset repository (pinned commit `55322928fa8bd51cb1719bd3807a32634aa5d3cb`)
provides games `01`–`34`, covering 30 of the 33 evaluated single-player
real-time games (150 of 153 tasks). Assemble the 3 supplemental games
(`35`–`37`) into your `--games-root` using `../prepare_extra_games.py` (see
[extra_games/README.md](extra_games/README.md)):

```sh
python ../prepare_extra_games.py --games-root /LOCAL_DISK/gameworld-games
```
