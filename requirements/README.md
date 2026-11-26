# Requirements

Dependencies are split into three files synchronized with
`pyproject.toml` and `gameworld-release/pyproject.toml`:

| File | Python | Scope |
| --- | --- | --- |
| `requirements/livedraft.txt` | >= 3.10 | LiveDraft client, evaluators, judge, and HF loader |
| `requirements/dev.txt` | >= 3.10 | `livedraft.txt` plus tests, linters, and packaging tools (same as the `dev` extra) |
| `requirements/gameworld.txt` | >= 3.12 | GameWorld harness and tests |

Install with either standard editable packaging or `pip install -r`:

```sh
python -m pip install .
# or:
python -m pip install -r requirements/livedraft.txt
python -m pip install --no-deps -e .
```

Runtime dependencies for vLLM serving come from the pinned vLLM checkout;
endpoint and model plugins under `integrations/` retain their own packages.
