# vLLM patch

`livedraft-vllm.patch` adds self-speculative regeneration to upstream vLLM. The base commit is
recorded in `manifest.json`.

```sh
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --target /path/to/livedraft-vllm
pip wheel --no-build-isolation /path/to/livedraft-vllm -w /path/to/wheels
pip install /path/to/wheels/vllm-*.whl
pip install --no-deps --no-build-isolation -e integrations/vllm_livestar
```

`--runtime native` prepares the same commit without the patch. Install it in a separate environment.

To try a newer vLLM release:

```sh
python tools/vllm_compat.py check --vllm-dir /path/to/newer-vllm --profile runtime
python integrations/vllm_livestar/prepare_temporal_runtime.py \
  --runtime livedraft --revision <tag-or-commit> --profile runtime --three-way \
  --target /path/to/livedraft-vllm-next
```
