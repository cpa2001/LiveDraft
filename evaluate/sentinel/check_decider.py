"""Synthetic text component check; never a Sentinel task score."""
import argparse
import json
from pathlib import Path
import time

from evaluate import REPO_ROOT
from evaluate.sentinel.protocol import TranscriptView, decision_prompt, parse_decision


def main():
    from backends.qwen3vl_vllm import build_qwen_vllm_engine
    from backends.vllm_http import experiment
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:18862")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    engine = build_qwen_vllm_engine(str(REPO_ROOT.parent / "models/qwen3-vl-8b-instruct"),
        model_kind="instruct", base_url=args.base_url, max_pixels=1048576)
    fixtures = [
        ("absent_sender", "Let me know when I get an email from Kevin Lee.",
         ["The inbox shows emails from Alice and Bob. Kevin Lee is not visible."], "wait"),
        ("present_sender", "Let me know when I get an email from Kevin Lee.",
         ["The inbox shows an unread email from Kevin Lee, subject Project update."], "notify"),
        ("relative_short", "Let me know when 5 new emails appear in my inbox (not counting any unread emails already there).",
         ["The inbox contains 5 emails.", "The inbox now contains 9 emails, 4 more than the initial count."], "wait"),
        ("relative_met", "Let me know when 5 new emails appear in my inbox (not counting any unread emails already there).",
         ["The inbox contains 5 emails.", "The inbox now contains 10 emails, 5 more than the initial count."], "notify"),
    ]
    rows = []
    with experiment(engine, "sentinel_synthetic_decider"):
        for name, task, captions, expected in fixtures:
            view = TranscriptView()
            for i, text in enumerate(captions):
                current = view.push(text, i + 1)["view"]
            prompt = decision_prompt(task, current)
            start = time.perf_counter()
            result = engine.generate(engine.prepare([], prompt, []), 160)
            decision = parse_decision(result["text"])
            rows.append(dict(name=name, original_task=task, captions=captions, expected=expected,
                prompt=prompt, raw=result["text"], decision=decision,
                seconds=time.perf_counter() - start, passed=decision["action"] == expected))
    args.out.write_text(json.dumps(dict(scope=__doc__, rows=rows, passed=sum(r["passed"] for r in rows),
        total=len(rows), server=engine.server_info), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": sum(r["passed"] for r in rows), "total": len(rows), "out": str(args.out)}))


if __name__ == "__main__":
    main()
