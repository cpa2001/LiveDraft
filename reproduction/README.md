# Benchmark Result Tables

`reproduction/data/` contains lightweight CSV and JSON summaries matching the
tables and figures reported in the paper and supplementary material. No model
weights, videos, raw judge logs, trajectories, or game assets are bundled.

Render all tables from the repository root (CPU-only, no extra dependencies):

```sh
python -m reproduction.rebuild_results --benchmark all
```

Render a single benchmark group or export an optional OmniStar-RNG SVG plot
(requires `matplotlib`):

```sh
python -m reproduction.rebuild_results --benchmark omnistar --plot /tmp/omnistar.svg
python -m reproduction.rebuild_results --benchmark livesports
python -m reproduction.rebuild_results --benchmark applications
```

See [`reproduction/data/README.md`](data/README.md) for the file-to-table index
and [`docs/REPRODUCTION.md`](../docs/REPRODUCTION.md) for full end-to-end GPU
reproduction commands.
