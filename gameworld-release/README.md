# GameWorld release

[GameWorld](https://github.com/gameworld-project/gameworld) is the real-time game-agent benchmark.
The release keeps the Ours harness, the Native baseline and
the task catalog separated without vendoring third-party upstream source trees.

The shipped application summary is in
[`reproduction/data/application_results.csv`](../reproduction/data/application_results.csv).
It contains no trajectories, game assets, checkpoints or service outputs.

## Upstream preparation

Upstream [`gameworld-project/gameworld`](https://github.com/gameworld-project/gameworld)
(branch `fine-control-400-steps-202608`, commit
`d550661ee1eface31a023181d79d03f070a68084`) is **not** bundled here. Prepare
separate Ours and Native workspaces with `prepare_gameworld.py` (see
[patches/README.md](patches/README.md) for patch and branch details):

```sh
# Optional: clone upstream yourself first (must include fine-control-400-steps-202608)
git clone --branch fine-control-400-steps-202608 \
  https://github.com/gameworld-project/gameworld.git /LOCAL_DISK/gameworld-upstream
git -C /LOCAL_DISK/gameworld-upstream checkout d550661ee1eface31a023181d79d03f070a68084

# Assemble separate Ours and Native workspaces
python prepare_gameworld.py --mode ours \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-ours
python prepare_gameworld.py --mode native \
  --upstream /LOCAL_DISK/gameworld-upstream --target /LOCAL_DISK/gameworld-native
```

Omit `--upstream` to let `prepare_gameworld.py` clone from GitHub directly.

The retained `catalog/` YAML additions (`35_columns`, `36_dr-mario`,
`37_puyo-puyo`) are applied to both modes. Note that the public
[`gameworld-project/GameWorld-Games`](https://github.com/gameworld-project/GameWorld-Games)
asset repository (`55322928fa8bd51cb1719bd3807a32634aa5d3cb`) provides games
`01`–`34` (30 of the 33 evaluated single-player real-time games / 150 of 153
tasks). Assemble the 3 supplemental games (`35`–`37`) into your `--games-root`
from their pinned upstream repos with `prepare_extra_games.py` (see
[patches/extra_games/README.md](patches/extra_games/README.md)):

```sh
python prepare_extra_games.py --games-root /LOCAL_DISK/gameworld-games
```

## Packages

| Distribution | Purpose |
| --- | --- |
| `gameworld` | Task catalog, Ours harness, profiles and result readers |
| `livedraft` | Shared LiveDraft client and scoring modules |
| `livestar-vllm-service` | Endpoint plugin for Ours service environments |
| `gameworld-native-baseline` | Isolated Native General and Coordinator source |

Build the wheels from your **prepared** directories in separate environments:

```sh
python -m pip wheel --no-deps --no-build-isolation \
  /LOCAL_DISK/gameworld-ours .. ../integrations/vllm_livestar \
  -w /LOCAL_DISK/gameworld-wheels
python -m pip wheel --no-deps --no-build-isolation \
  /LOCAL_DISK/gameworld-native -w /LOCAL_DISK/gameworld-native-wheels
```

Install `gameworld` and `livedraft` in the Ours client environment.
Run Native in its own process and environment. The endpoint plugin is not a
Native dependency. Models, game assets, service endpoints and output
directories are external inputs.

## Profiles and commands

`benchmark/profiles/` contains runnable Ours and Native profiles. Recent-two
history and recent-one plus one selected STM image use separate profiles.

```sh
gameworld-profile benchmark/profiles/qwen35_9b_native_recent_stm1.json
gameworld-native --profile benchmark/profiles/qwen35_9b_native.json --validate-only
gameworld-rt --config 02_another-gentlemans-adventure+02_01+qwen3-vl-8b-instruct \
  --harness livestar-wait-gate --seed 7 --out-dir /LOCAL_DISK/game-run \
  --validate-only
```

An explicit run also requires `--games-root` and `--model-path`. Use
`gameworld-native` for the Native baseline. A campaign plan can be validated
with `gameworld-campaign PLAN.json` before execution.

## Code boundaries

- `runtime.experiment_config` defines typed configuration and external paths.
- `runtime.history_policy` defines accepted action history.
- `runtime.native_recent_history` and `runtime.native_recent_stm1` define Native
  history policies.
- `runtime.decision_lifecycle` separates history acceptance from action
  submission.
- `tools.campaigns` and `tools.campaign_runner` manage task claims and workers.
- `tools.result_summary` computes paired populations and common-success timing.

## Validation

Run the package tests from a client environment with the LiveDraft inference
modules on the import path:

```sh
PYTHONPATH=.:..:../inference:../integrations/vllm_livestar:benchmark/scripts \
  python -m pytest -q tests
```

The tests cover request validation, history policies, action lifecycle,
packaging, task pairing and lease handling. They do not run a game or require a
model service.
