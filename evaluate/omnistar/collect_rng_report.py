"""Collect every OmniStar-RNG run under a results root into one table.

    python -m evaluate.omnistar.collect_rng_report --root eval_result
"""

import argparse
import json
import os
import re

PAPER = {
    "LiveStar": {
        "PPL": 5.14, "TokAcc": 0.62, "off_SemCor": 4.62, "off_SumFluen": 4.55,
        "TimDiff": 1.91, "TimRedun": 0.95, "TimCover": 0.71,
        "on_SemCor": 3.19, "on_SumFluen": 4.25,
    },
    "LiveStarPro": {
        "PPL": 5.21, "TokAcc": 0.65, "off_SemCor": 4.76, "off_SumFluen": 4.64,
        "TimDiff": 1.89, "TimRedun": 1.01, "TimCover": 0.78,
        "on_SemCor": 3.27, "on_SumFluen": 4.41,
    },
}

ONLINE_ROWS = [
    ("TimDiff (released)", "TimDiff_released"),
    ("TimDiff (paper eq)", "TimDiff_paper"),
    ("TimRedun", "TimRedun"),
    ("TimCover", "TimCover"),
    ("SemCor", "SemCor"),
    ("SumFluen", "SumFluen"),
    ("resp/video", "avg_responses_per_video"),
    ("videos", "n_videos"),
]


def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--json-out", default=None)
    p.add_argument("--judge", default="gpt54nano",
                   help="judge tag: reads semcor_sumfluen_<tag>.json (use 'default' for semcor_sumfluen.json)")
    p.add_argument("--min-videos", type=int, default=200,
                   help="skip runs with fewer predictions (drops the 20-video determinism probes)")
    args = p.parse_args()
    jfile = "semcor_sumfluen.json" if args.judge == "default" else f"semcor_sumfluen_{args.judge}.json"

    report = {"root": os.path.abspath(args.root), "paper": PAPER, "offline": {}, "online": {}}

    # ---- offline (fixed decoding) ----
    ppl_txt = os.path.join(args.root, "ppl", "ppl_and_acc_result.txt")
    if os.path.exists(ppl_txt):
        txt = open(ppl_txt, encoding="utf-8").read()
        m1 = re.search(r"lm_ppl:\s*([\d.]+)", txt)
        m2 = re.search(r"lm_correctness:\s*([\d.]+)", txt)
        if m1:
            report["offline"]["PPL"] = float(m1.group(1))
        if m2:
            report["offline"]["TokAcc"] = float(m2.group(1))
    off_judge = load_json(os.path.join(args.root, "offline", jfile)).get("summary", {})
    report["offline"]["SemCor"] = off_judge.get("SemCor")
    report["offline"]["SumFluen"] = off_judge.get("SumFluen")
    report["offline"]["judge"] = off_judge.get("judge_model")
    report["offline"]["n_videos"] = len(read_jsonl(os.path.join(args.root, "offline", "offline_eval_result.jsonl")))

    # ---- online runs ----
    for d in sorted(os.listdir(args.root)):
        run = os.path.join(args.root, d)
        preds = os.path.join(run, "online_eval_result.jsonl")
        if not os.path.isdir(run) or not os.path.exists(preds):
            continue
        if len(read_jsonl(preds)) < args.min_videos:
            continue
        entry = dict(load_json(os.path.join(run, "timing_metrics.json")).get("summary", {}))
        entry.pop("pred", None)
        judge = load_json(os.path.join(run, jfile)).get("summary", {})
        entry["SemCor"] = judge.get("SemCor")
        entry["SumFluen"] = judge.get("SumFluen")
        entry["judge"] = judge.get("judge_model")
        stats = read_jsonl(os.path.join(run, "session_stats.jsonl"))
        if stats:
            k = len(stats)
            entry["fps"] = sum(s["fps"] for s in stats) / k
            entry["retrieval_events"] = sum(s.get("retrieval", 0) for s in stats) / k
            entry["tree_nodes"] = sum(s.get("tree", {}).get("size", 0) for s in stats) / k
        report["online"][d] = entry

    print("=" * 78)
    print("OmniStar-RNG offline evaluation (fixed decoding)")
    print("=" * 78)
    print(f"{'metric':<12}{'LiveStar':>11}{'LiveStarPro':>13}{'reproduced':>13}")
    for label, pk, rk in [("PPL", "PPL", "PPL"), ("TokAcc", "TokAcc", "TokAcc"),
                          ("SemCor", "off_SemCor", "SemCor"), ("SumFluen", "off_SumFluen", "SumFluen")]:
        print(f"{label:<12}{PAPER['LiveStar'][pk]:>11}{PAPER['LiveStarPro'][pk]:>13}"
              f"{fmt(report['offline'].get(rk)):>13}")
    print(f"\njudge = {report['offline'].get('judge')} (paper: gpt-4o) | "
          f"videos = {report['offline'].get('n_videos')}")
    print("LiveStarPro is inference-time only, so it shares this offline row with LiveStar.")

    print()
    print("=" * 78)
    print("OmniStar-RNG online evaluation (response-silence decoding)")
    print("=" * 78)
    runs = list(report["online"].keys())
    W = 13
    print(f"{'metric':<20}{'LS':>7}{'LSPro':>8}" + "".join(f"{r[:W-1]:>{W}}" for r in runs))
    for label, key in ONLINE_ROWS:
        pk = {"TimDiff (released)": "TimDiff", "TimDiff (paper eq)": "TimDiff",
              "TimRedun": "TimRedun", "TimCover": "TimCover",
              "SemCor": "on_SemCor", "SumFluen": "on_SumFluen"}.get(label)
        ls = f"{PAPER['LiveStar'][pk]:>7}" if pk else f"{'-':>7}"
        lsp = f"{PAPER['LiveStarPro'][pk]:>8}" if pk else f"{'-':>8}"
        line = f"{label:<20}{ls}{lsp}"
        for r in runs:
            line += f"{fmt(report['online'][r].get(key)):>{W}}"
        print(line)
    if any("fps" in report["online"][r] for r in runs):
        for label, key in [("fps (harness)", "fps"), ("retrievals/vid", "retrieval_events"),
                           ("tree nodes/vid", "tree_nodes")]:
            line = f"{label:<20}{'-':>7}{'-':>8}"
            for r in runs:
                line += f"{fmt(report['online'][r].get(key), 2):>{W}}"
            print(line)

    out = args.json_out or os.path.join(args.root, "rng_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
