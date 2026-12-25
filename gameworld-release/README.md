# GameWorld

Real-time game-agent harness for [GameWorld](https://github.com/gameworld-project/gameworld).
It needs Python 3.12 or newer. Upstream code and game assets are not included.

## Prepare

```sh
python prepare_gameworld.py --mode ours --target /path/to/gameworld-ours
python prepare_gameworld.py --mode native --target /path/to/gameworld-native
```

This checks out the upstream branch `fine-control-400-steps-202608` and applies the patches in
[`patches/`](patches). Pass `--upstream <dir>` to use your own clone.

The evaluation covers the real-time games, so 2048, Minesweeper, and Wordle are left out. Most
games come from [GameWorld-Games](https://github.com/gameworld-project/GameWorld-Games). Columns,
Dr. Mario, and Puyo Puyo are added from [their own repositories](patches/extra_games/README.md):

```sh
python prepare_extra_games.py --games-root /path/to/GameWorld-Games
```

## Install

Use separate environments for the two harnesses.

```sh
# LiveDraft harness
pip install -r ../requirements/livedraft.txt -r ../requirements/gameworld.txt
pip install --no-deps --no-build-isolation -e .. -e /path/to/gameworld-ours
playwright install chromium
```

```sh
# Native harness
pip install -r ../requirements/gameworld.txt
pip install --no-deps --no-build-isolation -e /path/to/gameworld-native
playwright install chromium
```

## Run

`benchmark/profiles/` contains example profiles. The commands below only validate the settings:

```sh
gameworld-profile benchmark/profiles/qwen35_9b_native_recent.json
gameworld-native --profile benchmark/profiles/qwen35_9b_native.json --validate-only
gameworld-rt --config 02_another-gentlemans-adventure+02_01+qwen3-vl-8b-instruct \
  --harness livestar-wait-gate --seed "$SEED" --out-dir /path/to/run --validate-only
```

For a real run, drop `--validate-only` and pass the server, model, and game paths (see `--help`).
