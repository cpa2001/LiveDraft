"""Causal records and single-service priority scheduling for real-time evaluation."""
from __future__ import annotations

import asyncio
import itertools
import json
import queue
import threading
import time
import traceback
from pathlib import Path

PROTOCOL = "gameworld_harness_rt_stream_action_v3"


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    def encode(value):
        if isinstance(value, (set, frozenset)):
            return sorted(value)
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=encode) + "\n")
    temp.replace(path)


class Journal:
    def __init__(self, root, *, asynchronous=False):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.origin = time.perf_counter()
        self.pending = queue.Queue(maxsize=16384) if asynchronous else None
        self.closed = False
        self.error = None
        self.writer = None

    def now(self):
        return time.perf_counter() - self.origin

    def append(self, name, **record):
        line = json.dumps(record, ensure_ascii=False, default=str, allow_nan=False)
        with self.lock:
            if self.closed:
                raise RuntimeError('Journal is closed')
            if self.error is not None:
                raise RuntimeError('Journal writer failed') from self.error
            if self.pending is None:
                self._write_line(name, line)
            else:
                # Input callbacks must never wait for filesystem I/O or queue space.
                if self.writer is None:
                    self.writer = threading.Thread(target=self._write_pending, name='gameworld-journal', daemon=True)
                    self.writer.start()
                self.pending.put_nowait((name, line))

    def _write_line(self, name, line):
        with (self.root / (name + '.jsonl')).open('a') as stream:
            stream.write(line + '\n')

    def _write_pending(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                if self.error is None:
                    try:
                        self._write_line(*item)
                    except BaseException as exc:
                        self.error = exc
            finally:
                self.pending.task_done()

    def close(self, timeout=30):
        with self.lock:
            if not self.closed:
                self.closed = True
                if self.writer is not None:
                    self.pending.put(None, timeout=timeout)
        if self.writer is not None:
            self.writer.join(timeout)
            if self.writer.is_alive():
                raise TimeoutError('Journal did not finish flushing after gameplay ended')
        if self.error is not None:
            raise RuntimeError('Journal writer failed') from self.error


class ExpiredEvidence(Exception):
    pass


class ModelQueue:
    """One resident service, one request transaction at a time; actor before observer.

    Cancellation abandons the result, never the in-flight HTTP call. The worker
    retains service ownership until it finishes, including across episode reset.
    """
    def __init__(self, journal):
        self.journal = journal
        self.queue = asyncio.PriorityQueue()
        self.sequence = itertools.count()
        self.worker = None

    def start(self):
        self.worker = asyncio.create_task(self.run())

    async def submit(self, role, episode, frame, function, valid):
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((0 if role == "actor" else 1, next(self.sequence),
                              (role, episode, frame, function, valid, future, self.journal.now())))
        return await future

    async def run(self):
        while True:
            _, _, job = await self.queue.get()
            if job is None:
                return
            role, episode, frame, function, valid, future, queued = job
            if future.cancelled():
                continue
            start = self.journal.now()
            try:
                if not valid():
                    raise ExpiredEvidence("expired before model transaction")
                result = await asyncio.to_thread(function)
                if not future.done():
                    future.set_result(result)
            except Exception as exc:
                self.journal.append("errors", role=role, episode_id=episode,
                                    frame_index=frame, traceback=traceback.format_exc())
                if not future.done():
                    # Do not expose the live worker's traceback frame to
                    # consumers that clear exception tracebacks (e.g. unittest).
                    future.set_exception(exc.with_traceback(None))
            finally:
                self.journal.append("model_queue", role=role, episode_id=episode,
                                    frame_index=frame, queued=queued, start=start,
                                    ready=self.journal.now(), queue_seconds=start - queued,
                                    abandoned=future.cancelled())

    async def close(self):
        while not self.queue.empty():
            _, _, job = self.queue.get_nowait()
            if job is not None and not job[5].done():
                job[5].cancel()
        self.queue.put_nowait((99, next(self.sequence), None))
        await self.worker
