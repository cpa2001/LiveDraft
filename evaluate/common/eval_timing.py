"""Timing facilities shared by the active OmniStar evaluation drivers.

The classes are kept byte-for-byte equivalent to their original base-harness
implementation so moving ownership does not move CUDA synchronization boundaries,
stage definitions, aggregation formulas, filenames, or output keys.
"""

import json
import os
import time

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from evaluate.common.eval_io import _retry, append_jsonl


class SpeedMeter:
    """Throughput, in the definitions this repo has to report side by side.

    Always on, and it never calls torch.cuda.synchronize(). That is safe here
    because every frame ends in a model.chat() whose return value -- a string
    or a float -- is read back to the host, which synchronises the stream
    implicitly, so a frame's clock closes after its GPU work has actually
    landed. Costing two perf_counter() calls per frame is what lets this stay
    on for the quality arms, which FrameTimer deliberately cannot.

    Three aggregations, because the papers and this branch do not use the same
    one and the differences between them are the point:

      fps_paper        mean over videos of (frames / that video's loop seconds):
                       an unweighted mean of ratios. This is what
                       inference/streaming_infer.py:256 produces per video and
                       what collect_rng_report.py:104 then averages, so it is
                       the figure comparable to the papers' FPS column. It
                       weights a video that took 2.5 s the same as one that took
                       16.5 s, so videos that finish cheaply are over-
                       represented relative to their share of the work; measured
                       on ten videos that puts it 7.5% above the frame-weighted
                       figure. What makes a video cheap is mostly how often it
                       speaks, not how long it is -- per-video FPS correlates
                       -0.65 with the decode rate and only +0.38 with the frame
                       count -- so this is not a short-video effect and must not
                       be explained as one.

      fps_pooled       total frames / total loop seconds. Frame-weighted, so a
                       long video counts for what it actually costs.

      fps_sustainable  total frames / total per-frame seconds, i.e. 1/mean of
                       the per-frame latency pooled over every frame. This is
                       analyze_latency.py's definition and the one that decides
                       whether a backlog drains. It differs from fps_pooled only
                       by the host work between frames that no per-frame
                       interval covers -- under --timing that gap also holds the
                       explicit syncs, so the two have to be read together.

    Frame loading (disk decode, resize, normalize) is timed separately and
    excluded from all three FPS metrics.
    """

    def __init__(self, out_dir, timing_on):
        self.path = os.path.join(out_dir, "session_stats.jsonl")
        self.timing_on = bool(timing_on)
        self.rows = []
        self._load = 0.0
        self._loop_t0 = None
        self._frame_t0 = None
        self._frame_seconds = 0.0
        self._frames = 0

    def start_video(self, load_seconds):
        self._load = load_seconds
        self._frame_seconds = 0.0
        self._frames = 0
        self._loop_t0 = time.perf_counter()

    def frame_start(self):
        self._frame_t0 = time.perf_counter()

    def frame_stop(self):
        """Closed before FrameTimer's, so the span measured here is the frame's
        model work in both cases -- never --timing's syncs or the tokenizer
        call that annotates the record."""
        self._frame_seconds += time.perf_counter() - self._frame_t0
        self._frames += 1

    def end_video(self, video_id, n_responses):
        loop = time.perf_counter() - self._loop_t0
        row = {"video_id": video_id, "frames": self._frames,
               "seconds": round(loop, 4),
               "frame_seconds": round(self._frame_seconds, 4),
               "load_seconds": round(self._load, 4),
               "fps": round(self._frames / loop, 3) if loop > 0 else None,
               "decode": n_responses, "silent": self._frames - n_responses}
        self.rows.append(row)
        append_jsonl(self.path, row)

    def write_summary(self, out_dir):
        if not self.rows:
            return
        n = len(self.rows)
        frames = sum(r["frames"] for r in self.rows)
        loop = sum(r["seconds"] for r in self.rows)
        fsec = sum(r["frame_seconds"] for r in self.rows)
        load = sum(r["load_seconds"] for r in self.rows)
        dec = sum(r["decode"] for r in self.rows)
        s = {"videos": n, "frames": frames,
             "fps_paper": sum(r["fps"] for r in self.rows) / n,
             "fps_pooled": frames / loop if loop else None,
             "fps_sustainable": frames / fsec if fsec else None,
             "loop_seconds": round(loop, 3), "frame_seconds": round(fsec, 3),
             "load_seconds_excluded": round(load, 3),
             "responses_per_video": dec / n,
             "timing_flag": self.timing_on,
             "note": ("--timing was on: every model call is wrapped in "
                      "torch.cuda.synchronize(), so these figures are a floor. "
                      "Cross-arm differences still hold."
                      if self.timing_on else
                      "no synchronize() overhead; absolute figures are usable.")}
        p = os.path.join(out_dir, "speed_metrics.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"summary": s}, f, indent=2)
        print("  FPS (paper defn, per-video mean)    : %.3f" % s["fps_paper"])
        print("  FPS (frame-weighted, pooled)        : %.3f" % s["fps_pooled"])
        print("  FPS (1/mean per-frame, sustainable) : %.3f" % s["fps_sustainable"])
        print("  %d frames / %d videos | %.1fs frame loading excluded from all three"
              % (frames, n, load))
        print("speed saved to:", p)

class FrameTimer:
    """Per-frame wall clock, split by model call. Entirely inert unless --timing.

    Every torch.cuda.synchronize() is behind the flag. An unconditional sync
    would serialise the CUDA stream on runs that are not measuring anything,
    which changes the quality runs' throughput for no reason -- and the
    200-video sweep and this file's quality arms must stay on one code path.

    Wall clock is the right unit here: a streaming captioner's question is
    whether it keeps up with the frame rate, and that includes the Python,
    tokenizer, and host-side work a CUDA-event timer would miss.
    """

    def __init__(self, path):
        self.path = path
        self.enabled = bool(path)
        self.rows = []
        self._acc = {}
        self._t0 = None

    def start(self):
        if not self.enabled:
            return
        self._acc = {}
        STAGES.reset()
        torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def phase(self, name):
        return _Phase(self, name)

    def stop(self):
        """Close the frame's clock. Takes no arguments on purpose: Python
        evaluates call arguments before entering the call, so anything computed
        for the record -- a tokenizer count, say -- would land inside the very
        interval being measured. Annotate afterwards with note()."""
        if not self.enabled:
            return
        torch.cuda.synchronize()
        row = {"dt_total": time.perf_counter() - self._t0}
        row.update({"dt_" + k: v for k, v in self._acc.items()})
        row.update(STAGES.snapshot())
        self.rows.append(row)

    def note(self, **fields):
        if self.enabled and self.rows:
            self.rows[-1].update(fields)

    def flush(self):
        if not self.enabled or not self.rows:
            return
        def _w():
            with open(self.path, "a", encoding="utf-8") as f:
                for r in self.rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                os.fsync(f.fileno())
        _retry(_w, what="append %s" % self.path)
        self.rows = []


class _Phase:
    def __init__(self, timer, name):
        self.timer, self.name = timer, name

    def __enter__(self):
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.timer.enabled:
            torch.cuda.synchronize()
            self.timer._acc[self.name] = (self.timer._acc.get(self.name, 0.0)
                                          + time.perf_counter() - self.t)
        return False


class _TokenClock(LogitsProcessor):
    """Timestamps every decoding step from inside the sampling loop.

    A logits processor, not a stopping criterion, on purpose: StoppingCriteriaList
    is an any() over its members and short-circuits, so a probe appended there
    would miss the final token. LogitsProcessorList applies every member in turn
    and cannot skip one. The probe returns `scores` untouched, so generation is
    numerically identical with it installed.
    """

    def __init__(self, timer):
        self.timer = timer

    def __call__(self, input_ids, scores):
        torch.cuda.synchronize()
        t = time.perf_counter()
        if self.timer._first is None:
            self.timer._first = t
        self.timer._last = t
        self.timer._ntok += 1
        return scores


class StageTimer:
    """Split a frame by model STAGE, where FrameTimer splits it by model CALL.

    gate / gen / selfcheck are three calls to chat(), and each of them runs the
    ViT, an LLM forward, and host-side tokenisation. How much of a frame revise
    could possibly remove is a question about stages, not calls: prefix reuse
    can only ever delete autoregressive decode steps, and nothing tells you what
    those cost until decode is separated from everything wrapped around it.

    Installed by wrapping the loaded model, not by editing
    inference/modeling_livestar_chat.py. The model file stays byte-identical to
    the one the quality runs used, so a timed run and an untimed run are the same
    code with the same numerics -- only the wrappers differ.

    The stages, and why the boundaries fall where they do:

      vit       every extract_feature() call. Also counts frames encoded, since
                without the ViT cache this path re-encodes 0..i on every call
      score     streaming_infer() minus the ViT nested inside it -- the scoring
                forward the gate and the self-check each run, no decoding
      prefill   language_model.generate() entry to the first sampled token. The
                first forward processes the whole prompt AND produces the first
                token in one kernel sequence; they cannot be separated, and a
                forced prefix is absorbed here, which is the entire point of it
      decode    first sampled token to last: the autoregressive loop, and the
                ONLY stage prefix reuse can remove
      gen_tail  the last token to generate() returning
      host      remainder of the frame (dt_total minus the stages above)
    """

    def __init__(self):
        self.enabled = False
        self.acc = {}
        self.counts = {}
        self._first = None
        self._last = None
        self._ntok = 0

    def reset(self):
        if not self.enabled:
            return
        self.acc = {}
        self.counts = {}
        self._first = self._last = None
        self._ntok = 0

    def _add(self, name, dt):
        self.acc[name] = self.acc.get(name, 0.0) + dt

    def snapshot(self):
        if not self.enabled:
            return {}
        out = {"st_" + k: v for k, v in self.acc.items()}
        out.update({"st_" + k: v for k, v in self.counts.items()})
        return out

    def install(self, model):
        self.enabled = True

        vit_orig = model.extract_feature

        def extract_feature(pixel_values):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = vit_orig(pixel_values)
            torch.cuda.synchronize()
            self._add("vit", time.perf_counter() - t)
            self.counts["vit_frames"] = (self.counts.get("vit_frames", 0)
                                         + int(pixel_values.shape[0]))
            self.counts["vit_calls"] = self.counts.get("vit_calls", 0) + 1
            return out

        model.extract_feature = extract_feature

        si_orig = model.streaming_infer

        def streaming_infer(*a, **kw):
            # The ViT runs inside this call, and is already being accumulated by
            # the wrapper above. Subtract what it added, or the two stages
            # double-count and the breakdown will not sum to the frame.
            v0 = self.acc.get("vit", 0.0)
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = si_orig(*a, **kw)
            torch.cuda.synchronize()
            self._add("score", time.perf_counter() - t
                      - (self.acc.get("vit", 0.0) - v0))
            self.counts["score_calls"] = self.counts.get("score_calls", 0) + 1
            return out

        model.streaming_infer = streaming_infer

        gen_orig = model.language_model.generate

        def generate(*a, **kw):
            self._first = self._last = None
            n0 = self._ntok
            lp = kw.get("logits_processor") or LogitsProcessorList()
            lp.append(_TokenClock(self))
            kw["logits_processor"] = lp
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = gen_orig(*a, **kw)
            torch.cuda.synchronize()
            end = time.perf_counter()
            if self._first is None:
                # No token was ever sampled. Nothing to split; charge it all to
                # prefill rather than silently dropping the interval.
                self._add("prefill", end - t)
            else:
                self._add("prefill", self._first - t)
                self._add("decode", self._last - self._first)
                self._add("gen_tail", end - self._last)
            self.counts["gen_tokens"] = (self.counts.get("gen_tokens", 0)
                                         + self._ntok - n0)
            return out

        model.language_model.generate = generate


STAGES = StageTimer()


class ArrivalStageTimer:
    """Service-time stages for the explicit arrival path.

    Calibration synchronizes each stage; normal mode synchronizes only at the
    enclosing executor boundary. Its substage wall spans can overlap pending
    CUDA work and must not be summed as pure GPU kernel time.
    """

    def __init__(self, measurement=False):
        self.measurement = measurement
        self.seconds = {}

    def reset(self):
        self.seconds = {}

    def call(self, name, function):
        if self.measurement:
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            return function()
        finally:
            if self.measurement:
                torch.cuda.synchronize()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start
