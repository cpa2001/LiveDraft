"""Analyze prefix reuse and stage timings from Pro ``session_stats.jsonl`` logs.

Usage:
    python -m evaluate.common.analyze_pro_reuse <run_dirs...>

Prints absolute timings alongside relative ratios (so reference drift is visible)
and reports per-decode caption token counts alongside wall-clock savings.
"""

import argparse
import collections
import json
import os
import re
import sys


_TOK = None


def _tok(model_path):
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return _TOK


RUNAWAY = 1000   # max_new_tokens is 1024; a caption at the cap did not stop


def caption_lengths(d, model_path):
    """Every caption's token count, so the tail can be looked at directly.

    The mean is not safe here. Measured across twelve runs, eleven have no
    caption over 200 tokens and one has ten AT the 1024-token generation cap --
    a degenerate repetition mode. That single run's mean caption length is 83%
    above its own rerun while its MEDIAN is within 7%. Any comparison built on
    means alone would read that failure as an 83% effect of whatever it was
    being compared against.
    """
    p = os.path.join(d, "online_eval_result.jsonl")
    if not os.path.exists(p):
        return []
    tk = _tok(model_path)
    out = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        out += [len(tk(c).input_ids) for _ts, c in o["result"]]
    return out


def caption_tokens_from_results(d, model_path):
    """Caption tokens per video, tokenised from the results file.

    The no-reuse reference arms were run before the token accounting existed, so
    their session_stats carry no caption_tokens. Rather than re-run them on GPU,
    count the captions they already wrote -- the same way the harness does,
    len(tok(text).input_ids), so the two sources agree token for token.
    """
    p = os.path.join(d, "online_eval_result.jsonl")
    if not os.path.exists(p):
        return {}
    tk = _tok(model_path)
    out = {}
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        out[o["video_id"]] = sum(len(tk(c).input_ids) for _ts, c in o["result"])
    return out


def read_stats(d):
    p = os.path.join(d, "session_stats.jsonl")
    if not os.path.exists(p):
        return None
    per = {}
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        vid = o.get("video_id")
        if vid:
            per[vid] = o
    return per or None


def agg(per, videos=None):
    keys = sorted(per) if videos is None else sorted(videos)
    n = len(keys)
    if not n:
        return None
    g = lambda k: sum(per[v].get(k, 0) or 0 for v in keys)
    dec = g("decode")
    cap = g("caption_tokens")
    wall = g("seconds")
    t_gen = g("t_gen")
    out = {
        "videos": n,
        "frames": g("frames") / n,
        "resp": dec / n,
        "wall": wall / n,
        "t_gen": t_gen / n,
        "t_ppl": g("t_ppl") / n,
        "t_vit": g("t_vit") / n,
        "cap_per_dec": cap / dec if dec else 0.0,
        "cap_tokens": cap / n,
        "applied": g("prefix_applied"),
        "applied_frac": g("prefix_applied") / dec if dec else 0.0,
        "spared": g("prefix_tokens") / cap if cap else 0.0,
        "decode_share": t_gen / wall if wall else 0.0,
        # Rate-normalised. Wall clock on this benchmark is mostly a restatement
        # of how often the arm speaks -- a silent frame is one gate call, a
        # speaking frame decodes a caption and re-arms, 13-23x as much -- so an
        # arm that fires less looks faster without being cheaper. Every
        # comparison on this branch has had to be rate-matched; these two
        # columns are the cheapest form of it.
        "wall_per_resp": wall / dec if dec else 0.0,
        "gen_per_resp": t_gen / dec if dec else 0.0,
    }
    out["ceiling"] = out["decode_share"] * out["spared"]
    return out


def label_of(d):
    b = os.path.basename(os.path.normpath(d))
    m = re.match(r"prognate40_(.+?)_a[\d.]+$", b)
    return m.group(1) if m else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="run dirs holding session_stats.jsonl")
    ap.add_argument("--model-path",
                    default=os.path.join(os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__))), "inference"),
                    help="tokenizer source, for arms whose stats predate the "
                         "caption-token accounting")
    ap.add_argument("--paired", action="store_true",
                    help="restrict every arm to the videos ALL of them completed")
    args = ap.parse_args()

    arms = []
    for d in args.dirs:
        per = read_stats(d)
        if per is None:
            print(f"  (skipping {d}: no session_stats.jsonl)", file=sys.stderr)
            continue
        if not any(v.get("caption_tokens") for v in per.values()):
            back = caption_tokens_from_results(d, args.model_path)
            for vid, n in back.items():
                if vid in per:
                    per[vid]["caption_tokens"] = n
        lens = caption_lengths(d, args.model_path)
        arms.append((label_of(d), per, lens))
    if not arms:
        sys.exit("no run dirs with session_stats.jsonl")

    common = None
    if args.paired:
        common = set.intersection(*[set(p) for _, p, _ in arms])

    rows = []
    for lab, per, lens in arms:
        a = agg(per, common)
        if not a:
            continue
        if lens:
            sl = sorted(lens)
            a["cap_median"] = sl[len(sl) // 2]
            a["cap_p90"] = sl[int(0.9 * len(sl))]
            a["runaway"] = sum(1 for x in lens if x >= RUNAWAY)
            a["over200"] = sum(1 for x in lens if x > 200)
        rows.append((lab, a))

    bad = [lab for lab, a in rows if a.get("runaway")]
    if bad:
        print("!! DEGENERATE RUNS -- captions at the generation cap, i.e. the")
        print("!! model never stopped. Their MEANS are meaningless; medians are")
        print("!! not. Do not use these as a reference without saying so.")
        for lab, a in rows:
            if a.get("runaway"):
                print(f"!!   {lab}: {a['runaway']} captions >= {RUNAWAY} tokens, "
                      f"{a['over200']} over 200 (mean {a['cap_per_dec']:.1f} vs "
                      f"median {a['cap_median']})")
        print()

    print("=== absolute, per video ===")
    print(f"  {'arm':22s} {'n':>3} {'resp':>6} {'wall/rsp':>9} {'gen/rsp':>8} "
          f"{'capMEAN':>8} {'capMED':>7} {'capP90':>7} {'run':>4} "
          f"{'appl%':>6} {'spared':>7} {'ceil':>6}")
    for lab, a in rows:
        flag = "*" if a.get("runaway") else " "
        print(f"  {lab:21s}{flag} {a['videos']:>3} {a['resp']:>6.2f} "
              f"{a['wall_per_resp']:>9.3f} {a['gen_per_resp']:>8.3f} "
              f"{a['cap_per_dec']:>8.1f} {a.get('cap_median', 0):>7.0f} "
              f"{a.get('cap_p90', 0):>7.0f} {a.get('runaway', 0):>4} "
              f"{100*a['applied_frac']:>5.0f}% {100*a['spared']:>6.1f}% "
              f"{100*a['ceiling']:>5.1f}%")

    # Each reuse arm against the no-reuse arm of the SAME configuration, which
    # is the run whose label is this one's prefix.
    by_label = dict(rows)
    print("\n=== reuse vs its own no-reuse arm ===")
    print("  (percentages, with the two absolutes they came from)")
    any_pair = False
    for lab, a in rows:
        m = re.match(r"(.+)_mf[\d.]+$", lab)
        if not m or m.group(1) not in by_label:
            continue
        any_pair = True
        ref = by_label[m.group(1)]
        print(f"\n  {lab}  vs  {m.group(1)}")
        for key, name, unit in (("wall", "wall s/video", ""),
                                ("t_gen", "gen s/video", ""),
                                ("resp", "responses/video", "  <- the confound"),
                                ("wall_per_resp", "wall s/RESPONSE", "  <- rate-matched"),
                                ("gen_per_resp", "gen s/RESPONSE", "  <- rate-matched"),
                                ("cap_per_dec", "caption tokens/decode (MEAN)", ""),
                                ("cap_median", "caption tokens (MEDIAN)", "")):
            if key not in ref or key not in a:
                continue
            r, v = ref[key], a[key]
            pc = 100 * (v - r) / r if r else float("nan")
            print(f"    {name:24s} {r:8.3f} -> {v:8.3f}   {pc:+6.1f}%{unit}")
        print(f"    tokens spared            {100*a['spared']:.1f}% of caption tokens, "
              f"applied on {100*a['applied_frac']:.0f}% of decodes")
        print(f"    ceiling                  {100*a['ceiling']:.1f}% "
              f"(decode {100*a['decode_share']:.0f}% x spared {100*a['spared']:.1f}%)")
        grew = a["cap_per_dec"] - ref["cap_per_dec"]
        if grew > 0:
            print(f"    NOTE caption grew {grew:+.1f} tokens/decode "
                  f"({100*grew/ref['cap_per_dec']:+.1f}%) -- the leak that has "
                  f"kept this from paying on the base harness")
    if not any_pair:
        print("  (no arm/reference pairs found: pass both the mf runs and their "
              "no-reuse arm)")

    print("\n=== the band any effect above has to clear ===")
    # A same-config rerun is the only honest band. Different no-reuse arms are
    # different configurations, and quoting their spread as noise would license
    # ignoring real effects.
    band = None
    for lab, a in rows:
        if not lab.endswith("_r2"):
            continue
        base = lab[:-3]
        if base not in by_label or by_label[base]["cap_per_dec"] <= 0:
            continue
        r, v = by_label[base], a
        band = {}
        print(f"  same-config rerun: {base} vs {lab}")
        for key, name in (("wall", "wall s/video"),
                          ("t_gen", "gen s/video"),
                          ("resp", "responses/video"),
                          ("wall_per_resp", "wall s/RESPONSE"),
                          ("gen_per_resp", "gen s/RESPONSE"),
                          ("cap_per_dec", "caption tokens/decode (MEAN)"),
                          ("cap_median", "caption tokens (MEDIAN)")):
            if key not in r or key not in v:
                continue
            pc = abs(100 * (v[key] - r[key]) / r[key]) if r[key] else float("nan")
            band[key] = pc
            print(f"    {name:24s} {r[key]:8.3f} vs {v[key]:8.3f}   "
                  f"band {pc:5.1f}%")
        print("  A reuse effect smaller than its row here is not established.")
    if band is None:
        refs = [(lab, a["cap_per_dec"]) for lab, a in rows
                if not re.search(r"_mf[\d.]+$", lab) and a["cap_per_dec"] > 0]
        if len(refs) >= 2:
            lo, hi = min(r[1] for r in refs), max(r[1] for r in refs)
            print(f"  no same-config rerun among these dirs. For scale only, the "
                  f"spread across the {len(refs)} DIFFERENT no-reuse "
                  f"configurations is {100*(hi-lo)/lo:.1f}% on caption "
                  f"tokens/decode. That is a configuration difference, not a "
                  f"noise band -- pass an _r2 run to get the real one.")


if __name__ == "__main__":
    main()
