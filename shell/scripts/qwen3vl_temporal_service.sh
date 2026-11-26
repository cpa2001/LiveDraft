#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
temporal_runtime="${VLLM_TEMPORAL_ROOT:-$repo_root/../livedraft-vllm}"
if [[ "${1:-}" == "--help" || "$#" -eq 0 ]]; then
  echo "usage: [TEMPORAL_K=8] $0 serve <model> [official vllm serve args]"
  echo "Set TEMPORAL_K=0 for the ordinary baseline in the same isolated runtime."
  echo "Set TEMPORAL_LOOKUP=min,max (e.g. 2,4) for n-gram lookup in the request's own tokens."
  echo "Prepare VLLM_TEMPORAL_ROOT with integrations/vllm_livestar/prepare_temporal_runtime.py."
  exit 0
fi
if [[ "$1" != "serve" || "$#" -lt 2 || ! -f "$temporal_runtime/vllm/config/speculative.py" ]]; then
  echo "error: requires serve <model> and a prepared isolated temporal runtime" >&2
  exit 2
fi
# vllm_livestar_model: the LiveStar-8B (ToMe) model class, used only when VLLM_PLUGINS names livestar_model.
export PYTHONPATH="$temporal_runtime:$repo_root/integrations/vllm_livestar:$repo_root/integrations/vllm_livestar_model${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=0
temporal_k="${TEMPORAL_K:-8}"
shift
temporal_model="$1"
shift
extra_args=()
if [[ "$temporal_k" != "0" ]]; then
  if [[ ! "$temporal_k" =~ ^[0-9]+$ ]] || (( temporal_k < 1 || temporal_k > 128 )); then
    echo "error: TEMPORAL_K must be 0 (baseline) or 1..128" >&2
    exit 2
  fi
  lookup=""
  if [[ -n "${TEMPORAL_LOOKUP:-}" ]]; then
    # TEMPORAL_LOOKUP=min,max: n-gram lookup in the request's own tokens, fixed K slots.
    if [[ ! "$TEMPORAL_LOOKUP" =~ ^([0-9]+),([0-9]+)$ ]]; then
      echo "error: TEMPORAL_LOOKUP must be min,max (e.g. 2,4)" >&2
      exit 2
    fi
    lookup=",\"temporal_lookup\":true,\"prompt_lookup_min\":${BASH_REMATCH[1]},\"prompt_lookup_max\":${BASH_REMATCH[2]}"
  fi
  extra_args=(--speculative-config "{\"method\":\"temporal_gpu\",\"num_speculative_tokens\":$temporal_k$lookup}"
              --per-request-spec-decode-metrics detailed)
fi
exec bash "$repo_root/shell/scripts/qwen3vl_vllm_service.sh" serve "$temporal_model" \
  --max-num-seqs 1 "${extra_args[@]}" "$@"
