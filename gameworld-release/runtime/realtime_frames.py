"""Durable screenshot artifacts without filesystem work on the browser event loop."""
import asyncio
import hashlib
from io import BytesIO
import os
from pathlib import Path
import uuid

from PIL import Image


def write_png(data, target, size):
    """Match the native nearest-neighbor size normalization and atomic PNG write."""
    target=Path(target)
    with Image.open(BytesIO(data)) as image:
        if image.size != tuple(size):
            output=BytesIO()
            image.resize(tuple(size), resample=Image.Resampling.NEAREST).save(output, format='PNG')
            data=output.getvalue()
    digest=hashlib.sha256(data).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary=target.with_name(f'.{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        assert temporary.write_bytes(data)==len(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


class ScreenshotWriter:
    def __init__(self):
        self.pending=set()

    async def write(self, data, target, size):
        task=asyncio.create_task(asyncio.to_thread(write_png, data, target, size),
            name='gameworld-screenshot-write')
        self.pending.add(task)
        try:
            return await asyncio.shield(task)
        finally:
            # Retain cancelled-await writes and errors until mandatory final flush.
            if task.done() and not task.cancelled() and task.exception() is None:
                self.pending.discard(task)

    async def flush(self):
        tasks=list(self.pending)
        if not tasks:
            return
        results=await asyncio.gather(*(asyncio.shield(task) for task in tasks), return_exceptions=True)
        self.pending.difference_update(tasks)
        for result in results:
            if isinstance(result, BaseException):
                raise RuntimeError('Screenshot artifact write failed') from result
