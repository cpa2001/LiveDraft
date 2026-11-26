#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "usage: $0 serve <model> [vllm serve args]"
  echo "       $0 status [--vllm-base-url URL]"
  echo "       $0 cache.clear [--vllm-base-url URL]"
  echo "       $0 run [--vllm-base-url URL] evaluate.<package>.<module> [args]"
  exit 0
fi

: "${VLLM_ENV_PREFIX:?Set VLLM_ENV_PREFIX to your server-local runtime environment}"
COT_VLLM_ENV="$VLLM_ENV_PREFIX"
export CUDA_PATH="$COT_VLLM_ENV/cuda"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$COT_VLLM_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$CUDA_PATH/bin:$COT_VLLM_ENV/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

if [[ "${1:-}" == "serve" ]]; then
  shift
  for arg in "$@"; do
    if [[ "$arg" == "--state-dir" || "$arg" == --state-dir=* ]]; then
      echo "error: --state-dir is not a model lifecycle entry; pass official vllm serve arguments" >&2
      exit 2
    fi
  done
  if [[ -z "${VLLM_PLUGINS:-}" ]]; then
    export VLLM_PLUGINS=livestar_api
  elif [[ ",${VLLM_PLUGINS}," != *",livestar_api,"* ]]; then
    export VLLM_PLUGINS="${VLLM_PLUGINS},livestar_api"
  fi
  exec "$COT_VLLM_ENV/bin/vllm" serve "$@"
fi

if [[ "${1:-}" == "status" || "${1:-}" == "cache.clear" || "${1:-}" == "run" ]]; then
  export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
  exec "$COT_VLLM_ENV/bin/python" -m evaluate.vllm_eval.qwen3vl_vllm_service "$@"
fi

echo "usage: $0 serve <model> [vllm serve args] | status | cache.clear | run <evaluate.package.module> [args]" >&2
exit 2
