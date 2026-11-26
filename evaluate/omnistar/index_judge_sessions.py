"""What every judging tag on disk actually is, derived from the artifacts.

The nano judging rule is: never compare SemCor / SumFluen scored in different
judging sessions, because nano's drift is a level shift shared by every arm in a
batch (0.88 across sessions hours apart, against 0.16 for an actual model rerun).
Mini does not carry that drift. Cross-session judging requires the caller to
supply the model, pass count and covered arms for each tag.  There are 37 tags on disk and most
appear in no document at all.

This derives the registry instead of remembering it, so it can be regenerated
after any judging run rather than rotting:

    python -m evaluate.omnistar.index_judge_sessions --out <judge-sessions.md>

WHAT A ROW CANNOT TELL YOU. Two nano tags sharing a model are still two sessions
and must not be subtracted. Two mini tags sharing `gpt-5.4-mini` and the same
protocol may be overlaid (2026-09-15). Mixed-model rows, and SemCor vs Content/Form,
are never one scale. A tag whose `models` column holds more than one entry is not
one session at all and its numbers should not be read as a set.

WHAT IS SCANNED. Artifact families, all keyed by tag:

    semcor_sumfluen_<tag>.json          SemCor + SumFluen   (score_semcor_sumfluen.py)
    semcor_slot_<tag>.json              SemCor-span         (score_semcor_slot_batch.py)
    semcor_span_allresp_<tag>.json      SemCor-span (all resp.)
    content_form_<tag>.json             Content + Form (all resp.)
    judge_cache_<tag>.jsonl             per-arm cache, carries the model
    <prefix>_judge_cache_<tag>.jsonl    the shared cross-arm cache, same

A `b` suffix is the second pass and is folded into its base tag.
"""

import argparse
import collections
import datetime
import json
import os
import re
from typing import Dict, List, NamedTuple, Sequence, Tuple

from evaluate import REPO_ROOT as _REPO_PATH
REPO_ROOT = str(_REPO_PATH)
DEFAULT_RESULTS = os.path.join(REPO_ROOT, "eval_result")

#: summary file stem -> {json field: display name of the metric it carries}
SUMMARY_FILES = {
    "semcor_sumfluen": {"SemCor": "SemCor", "SumFluen": "SumFluen"},
    "semcor_slot": {"SemCor_slot": "SemCor-span"},
    "semcor_span_allresp": {"SemCor_span_allresp": "SemCor-span (all resp.)"},
    "delivery_quality": {"Visual Grounding": "Delivery grounding", "Action Relevance": "Delivery relevance",
                         "Nonredundancy": "Delivery nonredundancy", "Language Completeness": "Delivery language"},
    "snapshot_answer_quality": {"Visual Grounding": "Snapshot grounding", "Action Relevance": "Snapshot relevance",
                                "Nonredundancy": "Snapshot nonredundancy", "Language Completeness": "Snapshot language"},
    "content_form": {"Content": "Content (all resp.)", "Form": "Form (all resp.)"},
}
METRIC_ORDER = ["SemCor", "SemCor (all resp.)", "SemCor-span",
                "SemCor-span (all resp.)", "SumFluen", "SumFluen (all resp.)"]
METRIC_ORDER += ["Delivery grounding", "Delivery relevance", "Delivery nonredundancy", "Delivery language"]
METRIC_ORDER += ["Snapshot grounding", "Snapshot relevance", "Snapshot nonredundancy", "Snapshot language"]
METRIC_ORDER += ["Content (all resp.)", "Form (all resp.)"]


class Session(NamedTuple):
    tag: str
    passes: int
    n_arms: int
    metrics: Tuple[str, ...]
    metric_passes: Dict[str, int]
    models: Tuple[str, ...]
    last_judged: str

    def sort_key(self):
        return (self.last_judged, self.tag)


def _split_tag(stem: str, name: str) -> str:
    """`semcor_slot_v2b.json` under stem `semcor_slot` -> base tag `v2`."""
    tag = name[len(stem) + 1:-len(".json")]
    return tag[:-1] if tag.endswith("b") else tag


def _cache_models(path: str, limit: int = 200) -> List[str]:
    """The models a cache file records, from its first `limit` parseable rows."""
    models = set()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= limit:
                    break
                try:
                    model = json.loads(line).get("model")
                except Exception:
                    continue
                if model:
                    models.add(str(model))
    except OSError:
        return []
    return sorted(models)


SKIP_WALK_DIRS = {
    "raw", "job_ids", "subsets", "inputs", "frames", "examples", "videos",
    "__pycache__",
}


def scan(*results_roots: str) -> List[Session]:
    """Every judging tag under the results roots, with what can be proven about it.

    Several roots are merged by tag. An arm is identified by its path relative to its
    root, so a summary copied into a worktree at the same path counts once."""
    arms = collections.defaultdict(set)  # type: Dict[str, set]
    passes = collections.defaultdict(set)  # type: Dict[str, set]
    metrics = collections.defaultdict(set)  # type: Dict[str, set]
    # (tag, metric) -> the pass suffixes that carry it. A tag can hold two passes
    # of one metric and one of another: appending `--only semcor` into an existing
    # SumFluen tag fills the base pass and leaves the `b` twin's SemCor null.
    metric_passes = collections.defaultdict(set)  # type: Dict[Tuple[str, str], set]
    models = collections.defaultdict(set)  # type: Dict[str, set]
    stamps = collections.defaultdict(float)  # type: Dict[str, float]

    def note_cache(tag: str, path: str) -> None:
        models[tag].update(_cache_models(path))
        stamps[tag] = max(stamps[tag], os.path.getmtime(path))

    def ingest_summary(name: str, path: str, arm_name: str) -> bool:
        for stem, fields in SUMMARY_FILES.items():
            if not (name.startswith(stem + "_") and name.endswith(".json")):
                continue
            tag = _split_tag(stem, name)
            if not tag:
                return True
            try:
                summary = json.load(open(path, encoding="utf-8"))["summary"]
            except Exception:
                return True
            arms[tag].add(arm_name)
            passes[tag].add(name[len(stem) + 1:-len(".json")])
            suffix = name[len(stem) + 1:-len(".json")]
            for field, label in fields.items():
                if summary.get(field) is not None:
                    # a summary written from the all-response pairs is a different reading
                    if (stem == "semcor_sumfluen" and os.path.basename(summary.get("pairs_file", ""))
                            == "sumfluen_allresp_pairs.jsonl"):
                        label += " (all resp.)"
                    metrics[tag].add(label)
                    metric_passes[(tag, label)].add(suffix)
            stamps[tag] = max(stamps[tag], os.path.getmtime(path))
            return True
        return False

    # Keep the path relative to the results root as the arm's identity: two
    # experiment groups can each contain a "baseline".
    walks = ((root, step) for root in results_roots for step in os.walk(root))
    for results_root, (dirpath, dirnames, filenames) in walks:
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_WALK_DIRS)
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            shared = re.match(r"^(.*)_judge_cache_([^/]+)\.jsonl$", name)
            if shared:
                tag = shared.group(2)
                note_cache(tag[:-1] if tag.endswith("b") else tag, path)
                continue
            if ingest_summary(name, path, os.path.relpath(dirpath, results_root)):
                continue
            match = re.match(r"^judge_cache_(.+)\.jsonl$", name)
            if match:
                tag = match.group(1)
                note_cache(tag[:-1] if tag.endswith("b") else tag, path)

    sessions = []
    for tag in sorted(arms):
        ordered = [m for m in METRIC_ORDER if m in metrics[tag]]
        stamp = stamps[tag]
        sessions.append(Session(
            tag=tag,
            passes=len(passes[tag]),
            n_arms=len(arms[tag]),
            metrics=tuple(ordered),
            metric_passes={m: len(metric_passes[(tag, m)]) for m in ordered},
            models=tuple(sorted(models[tag])),
            last_judged=(datetime.date.fromtimestamp(stamp).isoformat() if stamp else "?"),
        ))
    return sorted(sessions, key=Session.sort_key)


def render(sessions: Sequence[Session]) -> str:
    """The registry as a markdown table, newest session last."""
    lines = [
        "| tag | last judged | model(s) | passes | arms | metrics |",
        "|---|---|---|---|---|---|",
    ]
    for s in sessions:
        models = ", ".join("`%s`" % m for m in s.models) or "unrecorded"
        flag = " **(mixed)**" if len(s.models) > 1 else ""
        one_pass = " **(1)**" if s.passes == 1 else str(s.passes)
        # a metric with fewer passes than the tag is named, because it is the one
        # that has no noise estimate even though the tag looks like it has one
        shown = []
        for metric in s.metrics:
            n = s.metric_passes.get(metric, s.passes)
            shown.append("%s (1 pass)" % metric if n < s.passes else metric)
        lines.append("| `%s` | %s | %s%s | %s | %d | %s |" % (
            s.tag, s.last_judged, models, flag, one_pass, s.n_arms,
            ", ".join(shown) or "none non-null",
        ))
    return "\n".join(lines)


HEADER = """# Judging sessions on disk

Generated by `evaluate/omnistar/index_judge_sessions.py`; regenerate it after any judging run
rather than editing it by hand.

**Why this file exists.** The nano judging rule is that SemCor / SumFluen scored in
different judging sessions cannot be compared -- that drift is a level shift shared by every
arm submitted together, measured at 0.88 across sessions hours apart against 0.16 for an
actual model rerun. **`gpt-5.4-mini` does not carry this drift**
([`judge_mini_cross_session.md`](judge_mini_cross_session.md)). The registry still needs to
know which session a number came from, and until this file there were %d tags on disk with
no record of what most of them were.

**How to read a row.** Two **nano** tags sharing a model are still two sessions and must not
be subtracted. Two **mini** tags sharing `gpt-5.4-mini` and the same protocol may be overlaid
(2026-09-15). A row whose model column says **(mixed)** is not one session at all and its
numbers must not be read as a set. A row whose passes column says **(1)** has no noise
estimate: differences under it are a sign, not a band. Do not subtract Content / Form
from SemCor / SumFluen.

"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--additional-results", action="append", default=[],
                        help="also index a separate worktree/nested experiment results root")
    parser.add_argument("--out", help="default: print to stdout")
    args = parser.parse_args()
    sessions = scan(args.results, *args.additional_results)
    text = (HEADER % len(sessions)) + render(sessions) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
        print("wrote %s (%d sessions)" % (args.out, len(sessions)))
    else:
        print(text)


if __name__ == "__main__":
    main()
