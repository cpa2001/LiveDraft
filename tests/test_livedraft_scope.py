"""Request and session state regression tests against the frozen baseline fixture."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))

CASES = {
    "silent_then_fire": (["a b c", "new fact"], [None, 1, None], {}),
    "late_location_still_commits": (["a b c d e", "new fact", "fresh fact"], [4, 1], {}),
    "identical_caption_still_commits": (["a b c", "a b c"], [1], {}),
    "timeout_source_clock": (["a b c", "new fact", "fresh fact"], [None] * 4,
                             {"max_silence": 2., "frame_times": [0., .25, 1.5, 2., 7.]}),
    "natural_fire_resets_timeout": (["a b c", "new fact", "fresh fact"],
                                   [None, 1, None, None, None], {"max_silence": 3.}),
}
WORDS = ["<pad>", "a", "b", "c", "d", "e", "x", "y", "f", "g", "A", "B",
         "new", "fact", "fresh", "NO_UPDATE", "explanation"]
EOS = 99


class Tokenizer:
    word_start_ids = set(range(len(WORDS)))
    special_ids = set()

    def __call__(self, text):
        return SimpleNamespace(input_ids=[WORDS.index(w) for w in text.split()])

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(WORDS[i] for i in ids if i != EOS)


class Engine:
    def __init__(self, generations, gate_peaks):
        self.tokenizer = Tokenizer()
        self.generations, self.gate_peaks = list(generations), list(gate_peaks)
        self.requests, self.calls = [], []
        self.model_kind = "qwen35"

    def prepare(self, history, question, frames, caption=None, self_check=False, **kwargs):
        assert not kwargs  # plain B never acquires a thinking/draft prefix
        frames = tuple(frames) + ((frames[-1],) if self_check else ())
        kind = "generate" if caption is None else ("self_check" if self_check else "gate")
        self.requests.append(dict(kind=kind, history=list(history), question=question,
            frames=[f.key for f in frames], caption=caption, labels=(), self_check=self_check))
        return SimpleNamespace(expected_ids=tuple(range(10)), caption=caption, self_check=self_check)

    def score(self, prompt):
        ids = self.tokenizer(prompt.caption).input_ids
        nll = [.1] * len(ids)
        if not prompt.self_check:
            peak = self.gate_peaks.pop(0)
            if peak is not None:
                nll[peak] += 5.
        return dict(token_ids=ids, token_nll=nll, ppl=1.1, cache_fallback=False)

    def generate(self, prompt, max_tokens):
        text = self.generations.pop(0)
        ids = self.tokenizer(text).input_ids + [EOS]
        self.requests[-1]["max_tokens"] = max_tokens
        self.calls.append(dict(kind="answer", seconds=.2, prompt_tokens=10, output_tokens=len(ids)))
        return dict(text=text, token_ids=ids, finish_reason="stop")


def run_case(generations, peaks, options):
    from streaming_arrival import FrameArrival, ReleasedFrame, ServiceClock
    from streaming_config import (StreamingProfile, add_streaming_arguments,
        apply_pro_preset, streaming_config_from_args)
    from streaming_vllm import VLLMArrivalSession

    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    args = parser.parse_args(["--gate-k", "1", "--gate-theta", "1", "--kv",
                             "--max-new-tokens", "64", "--l-max", "1000000000"])
    apply_pro_preset(args)
    config = streaming_config_from_args(args)
    config = replace(config, gate=replace(config.gate, max_silence_seconds=options.get("max_silence", 0.)))
    engine = Engine(generations, peaks)
    session = VLLMArrivalSession(engine, args, config, ServiceClock("virtual"), task_prompt="TASK\n")
    session.video_id = "v"
    for i in range(len(peaks) + 1):
        times = options.get("frame_times")
        source = float(i) if times is None else times[i]
        playback = 1. if times is None else 2.
        arrival = FrameArrival("v", "f%d" % i, "/f%d.jpg" % i, "a" * 64,
            source, source, source/playback, 0., 20., 1., playback, i)
        session.current_trace = {}
        session.step_arrival(ReleasedFrame(arrival, float(i)),
                             SimpleNamespace(grid=(2, 2), key="k%d" % i), float(i))
    return session, engine


def snapshot(session, engine):
    return dict(requests=engine.requests, fires=[asdict(f) for f in session.fires],
                narration=[asdict(u) for u in session.narration], history=session._derive_history(),
                clips=[dict(caption=c.caption, frames=[f.t for f in c.frames]) for c in session.stm.clips],
                reference=asdict(session.gate.reference), decode=session.stats.decode,
                silent=session.stats.silent)


@pytest.mark.parametrize("name", list(CASES))
def test_plain_b_requests_and_state_match_source_snapshot(name):
    baseline = json.loads((ROOT / "tests/fixtures/livedraft_scope_baseline.json").read_text())
    session, engine = run_case(*CASES[name])
    actual = json.loads(json.dumps(snapshot(session, engine)))
    assert actual == baseline["cases"][name]


@pytest.mark.parametrize("flag", ["--wm-mode", "--wm-sentence-commit", "--wm-stale-fire-archive",
    "--revise-min-frac", "--token-revise-single-state", "--hidden-draft", "--commit-n-threshold",
    "--public-caption-sentence-commit", "--public-caption-stale-fire-archive"])
def test_retired_cli_fails_before_connecting_to_a_service(flag, monkeypatch, capsys):
    from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
    def forbidden(*args, **kwargs):
        pytest.fail("a retired option reached service construction")
    monkeypatch.setattr(driver, "build_engine", forbidden)
    monkeypatch.setattr(sys, "argv", ["eval", "--out-dir", "unused", flag])
    with pytest.raises(SystemExit):
        driver.main()
    assert "unrecognized arguments" in capsys.readouterr().err
