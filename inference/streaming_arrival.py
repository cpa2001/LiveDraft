"""Causal frame manifests, arrival clocks, FIFO and charged idle work.

No model dependencies. Only the harness sees future arrival metadata; a session
receives one ReleasedFrame at a time. Virtual time advances by measured service
cost, including overruns, and never resets at a new frame boundary.
"""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time


@dataclass(frozen=True)
class FrameArrival:
    video_id: str
    frame_id: str
    path: str
    image_sha256: str
    sample_time: float
    evidence_source_time: float
    scheduled_arrival_offset: float
    source_start: float
    source_end: float
    input_fps: float
    playback_rate: float
    source_frame_index: int
    time_origin: str = "source_video_pts"

    def __post_init__(self):
        values = (self.sample_time, self.evidence_source_time, self.scheduled_arrival_offset,
                  self.source_start, self.source_end, self.input_fps, self.playback_rate)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("arrival times and rates must be finite")
        if self.input_fps <= 0 or self.playback_rate <= 0:
            raise ValueError("arrival rates must be positive")
        if not self.source_start <= self.sample_time < self.source_end:
            raise ValueError("sample outside the frozen source range")
        if self.evidence_source_time > self.sample_time:
            raise ValueError("future PTS cannot be released at an earlier sample time")
        if self.time_origin != "source_video_pts":
            raise ValueError("this manifest version requires source video PTS")
        if not math.isclose(self.scheduled_arrival_offset,
                            (self.sample_time - self.source_start) / self.playback_rate,
                            rel_tol=0, abs_tol=1e-8):
            raise ValueError("arrival offset does not match source time/playback rate")
        if not self.video_id or not isinstance(self.frame_id, str) or not self.frame_id:
            raise ValueError("manifest requires explicit video/frame IDs")
        if not Path(self.path).is_absolute() or len(self.image_sha256) != 64:
            raise ValueError("manifest requires an absolute image path and SHA256")


def select_causal_frames(pts, input_fps, source_start, source_end):
    """Yield (sample time, source frame index) with PTS <= target, never rounded up."""
    if not pts or not all(math.isfinite(p) for p in pts):
        raise ValueError("missing/non-finite PTS")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("source PTS must be strictly increasing")
    if not all(math.isfinite(x) for x in (input_fps, source_start, source_end)):
        raise ValueError("sample parameters must be finite")
    if input_fps <= 0 or source_end <= source_start:
        raise ValueError("invalid sampling rate or source range")
    i, previous = 0, None
    while True:
        target = source_start + i / input_fps
        if target >= source_end:
            break
        index = bisect_right(pts, target) - 1
        if index < 0:
            raise ValueError("no causal source frame exists at the target")
        if index == previous:
            raise ValueError("sampling would duplicate evidence; requested FPS exceeds source support")
        yield target, index
        previous, i = index, i + 1


def load_manifest(path):
    payload = Path(path).read_bytes()
    manifest_hash = hashlib.sha256(payload).hexdigest()
    videos = {}
    for line in payload.splitlines():
        if line.strip():
            arrival = FrameArrival(**json.loads(line))
            videos.setdefault(arrival.video_id, []).append(arrival)
    if not videos:
        raise ValueError("empty frame manifest")
    for video_id, frames in videos.items():
        first = frames[0]
        ids = set()
        for i, frame in enumerate(frames):
            if frame.frame_id in ids:
                raise ValueError("duplicate manifest frame ID: " + video_id)
            ids.add(frame.frame_id)
            if (frame.source_start, frame.source_end, frame.input_fps, frame.playback_rate) != (
                    first.source_start, first.source_end, first.input_fps, first.playback_rate):
                raise ValueError("a video's manifest changes its input protocol")
            if not math.isclose(frame.sample_time, first.source_start + i / first.input_fps,
                                rel_tol=0, abs_tol=1e-8):
                raise ValueError("manifest skips/reorders a scheduled frame")
            if i and (frame.evidence_source_time <= frames[i - 1].evidence_source_time
                      or frame.source_frame_index <= frames[i - 1].source_frame_index):
                raise ValueError("manifest reuses/reorders visual evidence")
        if first.source_start + len(frames) / first.input_fps < first.source_end - 1e-8:
            raise ValueError("manifest is truncated before the frozen source end")
    return videos, manifest_hash


class ServiceClock:
    def __init__(self, mode, synchronize=lambda: None, counter=time.perf_counter, sleeper=time.sleep,
                 account_overhead=False):
        if mode not in ("virtual", "paced", "unpaced"):
            raise ValueError("unknown arrival clock")
        self.mode, self.synchronize = mode, synchronize
        self.counter, self.sleeper = counter, sleeper
        self.origin = counter()
        self.virtual_time = 0.0
        self.service_seconds = 0.0
        self.busy = False
        self._service_start = None
        self.account_overhead = account_overhead
        self._anchor = self.origin

    def settle(self):
        """Bill executor Python work between units; waiting is excluded explicitly.

        Only the executor calls this method. The paced producer's now() reads
        wall time without touching the service ledger.
        """
        if self.account_overhead and not self.busy:
            current = self.counter()
            elapsed = current - self._anchor
            self.service_seconds += elapsed
            if self.mode == "virtual":
                self.virtual_time += elapsed
            self._anchor = current

    def now(self):
        if self.mode != "virtual":
            return self.counter() - self.origin
        self.settle()
        in_flight = 0.0 if self._service_start is None else self.counter() - self._service_start
        return self.virtual_time + in_flight

    def wait_until(self, target):
        if self.busy:
            raise RuntimeError("executor cannot wait during a charged work unit")
        self.settle()
        if self.mode == "virtual":
            self.virtual_time = max(self.virtual_time, target)
        elif self.mode == "paced":
            while target > self.now():
                self.sleeper(min(target - self.now(), 0.05))
        self._anchor = self.counter()

    def wait_for(self, call):
        if self.busy:
            raise RuntimeError("executor cannot wait during a charged work unit")
        self.settle()
        try:
            return call()
        finally:
            self._anchor = self.counter()

    def measure(self, call):
        if self.busy:
            raise RuntimeError("the single executor already owns a work unit")
        self.settle()
        self.busy = True
        self._service_start = self.counter()
        try:
            self.synchronize()
            value = call()
            self.synchronize()
        finally:
            self._anchor = self.counter()
            elapsed = self._anchor - self._service_start
            self._service_start = None
            self.busy = False
            self.service_seconds += elapsed
            if self.mode == "virtual":
                self.virtual_time += elapsed
        return value, elapsed


@dataclass(frozen=True)
class ReleasedFrame:
    arrival: FrameArrival
    actual_release: float


class ArrivalFIFO:
    """Virtual FIFO and a paced producer that releases METADATA only.

    The paced producer is independent of foreground model/reader work. It never
    decodes pixels or features. actual_release exposes producer lateness, while
    read/preprocess begin only after foreground_start on the one executor.
    """

    def __init__(self, arrivals, clock, release_delays=None):
        self.arrivals, self.clock = tuple(arrivals), clock
        delays = release_delays or [0.0] * len(arrivals)
        if len(delays) != len(arrivals) or any(d < 0 for d in delays):
            raise ValueError("invalid release delays")
        self.release_times = []
        for a, delay in zip(arrivals, delays):
            planned = 0.0 if clock.mode == "unpaced" else a.scheduled_arrival_offset
            # A serial reader cannot release a later frame ahead of a delayed one.
            self.release_times.append(max(planned + delay, self.release_times[-1] if self.release_times else 0))
        self.pending = deque()
        self.next_release = 0
        self.received = 0
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        if clock.mode == "paced":
            self._thread = threading.Thread(target=self._produce, daemon=True)
            self._thread.start()

    def _produce(self):
        for a, target in zip(self.arrivals, self.release_times):
            while target > self.clock.now():
                if self._stop.wait(min(0.05, target - self.clock.now())):
                    return
            if self._stop.is_set():
                return
            self._queue.put(ReleasedFrame(a, self.clock.now()))

    def _release_due(self):
        while self.next_release < len(self.arrivals) and self.release_times[self.next_release] <= self.clock.now():
            i = self.next_release
            self.pending.append(ReleasedFrame(self.arrivals[i], self.release_times[i]))
            self.next_release += 1

    def pop(self):
        if self.received >= len(self.arrivals):
            raise StopIteration
        if self.clock.mode == "paced":
            result = self.clock.wait_for(self._queue.get)
        else:
            self._release_due()
            if not self.pending:
                self.clock.wait_until(self.release_times[self.next_release])
                self._release_due()
            result = self.pending.popleft()
        self.received += 1
        return result

    def backlog(self):
        if self.clock.mode == "paced":
            return self._queue.qsize()
        self._release_due()
        return len(self.pending)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)


@dataclass
class TickBudget:
    clock: ServiceClock
    delta: float
    foreground_reserve: float
    guard: float
    deadline: float
    silent: bool
    last_frame: bool
    backlog: object
    spent: float = 0.0

    @property
    def nominal(self):
        return max(0.0, self.delta - self.foreground_reserve - self.guard)

    def remaining(self):
        if not self.silent or self.last_frame or self.backlog() > 0:
            return 0.0
        return max(0.0, min(self.nominal - self.spent, self.deadline - self.clock.now() - self.guard))

    def run_unit(self, estimate, call):
        if not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("work unit needs a positive measured cost estimate")
        if estimate > self.remaining():
            return None
        result, elapsed = self.clock.measure(call)
        self.spent += elapsed
        return result, elapsed


def load_fire_replay(path, videos, manifest_hash):
    """Exact frame-key replay; intentionally refuses legacy second schedules."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {}
    for row in rows:
        if row.get("manifest_hash") != manifest_hash:
            raise ValueError("replay manifest hash mismatch (legacy second schedules are unsupported)")
        vid = row["video_id"]
        if vid not in videos or vid in result:
            raise ValueError("unknown/duplicate replay video")
        keys = {a.frame_id: i for i, a in enumerate(videos[vid])}
        ids = [f["frame_id"] for f in row["fires"]]
        if len(ids) != len(set(ids)) or any(k not in keys for k in ids):
            raise ValueError("invalid replay frame IDs")
        indices = [keys[k] for k in ids]
        if not indices or indices != sorted(indices) or indices[0] != 0:
            raise ValueError("replay must contain the first frame and ordered fires")
        for fire in row["fires"]:
            a = videos[vid][keys[fire["frame_id"]]]
            if fire["source_seconds"] != a.sample_time:
                raise ValueError("replay source-time mapping disagrees with manifest")
        result[vid] = indices
    if set(result) != set(videos):
        raise ValueError("replay video coverage mismatch")
    return result
