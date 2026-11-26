"""Compatibility CLI for public-clip; delegates to the explicit online driver."""

from __future__ import annotations

import sys

from evaluate.vllm_eval import eval_histories as base
from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
from evaluate.vllm_eval import history
from public_history_memory import PublicBudgetHistorySession
from streaming_vllm import VLLMArrivalSession

SOURCES = (
    "inference/public_history_memory.py",
    "evaluate/vllm_eval/eval_histories_public_budget.py",
)
BACKENDS = ("qwen3vl", "livestar_vllm", "internvl3", "qwen35")


def make_session(engine, args, *rest, **kwargs):
    """Preserve the historical public/inference factory API."""
    if args.history_mode not in ("public", "inference"):
        raise ValueError("unknown history mode")
    cls = (
        PublicBudgetHistorySession
        if args.history_mode == "public"
        else VLLMArrivalSession
    )
    return cls(engine, args, *rest, **kwargs)


def main() -> None:
    """Translate the old option spelling without mutating driver functions."""
    argv = list(sys.argv[1:])
    for index, value in enumerate(argv):
        if value == "--history-mode" and index + 1 < len(argv):
            argv[index] = "--history-session"
            if argv[index + 1] == "public":
                argv[index + 1] = "public-clip"
        elif value.startswith("--history-mode="):
            mode = value.split("=", 1)[1]
            argv[index] = "--history-session=" + (
                "public-clip" if mode == "public" else mode
            )
    driver.main(
        argv, defaults={"history_session": "public-clip", "history_audit": True}
    )


if __name__ == "__main__":
    main()
