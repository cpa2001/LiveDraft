# Supplemental GameWorld games (35–37)

The public [`gameworld-project/GameWorld-Games`](https://github.com/gameworld-project/GameWorld-Games)
repository provides games `01`–`34`. The 3 supplemental single-player games
(`35_columns`, `36_dr-mario`, `37_puyo-puyo`) used in the 33-game / 153-task
evaluation are assembled from their pinned upstream repositories plus minimal
`game_api.js` instrumentation patches so third-party browser assets are not
redistributed directly.

## Upstream sources and licenses

| Game ID | Upstream repository | Pinned commit | Upstream license | Notes |
| --- | --- | --- | --- | --- |
| `35_columns` | `jcfieldsdev/columns` | `8c6f90c6e82362e9dc70ea1c20b534c1d1188316` | MIT | Promotes `www/` to game root; retains `LICENSE.md` and `README.md`; clears saved storage and exposes `window.__gameworldGame` |
| `36_dr-mario` | `kedholmmoch/Dr-Mario-JS` | `eee7bb5cb6f8be0abee5e03add9515cf7506d15b` | None (`license: null`) | Exposes `__gameworldReady` and `__gameworldGame`; removes external Google Fonts links; excludes `bundle.js.map` |
| `37_puyo-puyo` | `shjang1007/puyo-puyo` | `6814ab86f156e4a7bba46442b924e02c56288f9e` | None (`license: null`) | Exposes `__gameworldGame` and `__gameworldView`; removes external Google Fonts links; uses local `jquery.min.js` (jQuery 2.2.4, MIT) |

`game_api.js.in` is the shared lifecycle/state adapter template instantiated
for each game ID (`const gameId = "__GAME_ID__";`).

## Usage

Assemble all three games directly into your `--games-root` checkout (for
example, a clone of `GameWorld-Games`):

```sh
python ../../prepare_extra_games.py --games-root /LOCAL_DISK/gameworld-games
```

If you already cloned the three upstream repositories under a parent directory
(`<upstream-dir>/{35_columns,36_dr-mario,37_puyo-puyo}`), pass `--upstream-dir`
(and optionally `--jquery-path` for offline jQuery 2.2.4 verification):

```sh
python ../../prepare_extra_games.py \
  --games-root /LOCAL_DISK/gameworld-games \
  --upstream-dir /LOCAL_DISK/extra-games-upstream \
  --jquery-path /LOCAL_DISK/jquery-2.2.4.min.js
```

Use `--games 35_columns ...` to select a subset and `--force` to overwrite an
already prepared game directory under `<games-root>/benchmark/`.
