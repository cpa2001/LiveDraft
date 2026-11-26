"""Bounded reuse of immutable decoded PNG frames; file replacement invalidates a cache entry."""
from collections import OrderedDict
from pathlib import Path


class NativeFrameCache:
    def __init__(self, loader, capacity=64):
        if capacity < 1:
            raise ValueError('Frame cache capacity must be positive')
        self.loader, self.capacity = loader, capacity
        self.frames = OrderedDict()
        self.hits = self.misses = 0

    def __call__(self, path, expected_sha256=None):
        path = Path(path)
        st = path.stat()
        key = (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        frame = self.frames.get(key)
        if frame is None:
            self.misses += 1
            frame = self.loader(path, expected_sha256)
            self.frames[key] = frame
            if len(self.frames) > self.capacity:
                self.frames.popitem(last=False)
        else:
            if expected_sha256 is not None and frame.key != expected_sha256:
                raise ValueError('Cached frame identity differs from expected screenshot')
            self.hits += 1
            self.frames.move_to_end(key)
        return frame

    def clear(self):
        self.frames.clear()


def append_native_labels(base, ids):
    """Reuse the exact native template, expanded visual tokens and pixels for suffix requests."""
    from dataclasses import replace
    ids = tuple(ids)
    if not ids:
        return base
    if base.answer_span is not None:
        raise ValueError('Only an unlabelled native prompt can receive a draft prefix')
    return replace(base, token_ids=base.token_ids+ids, expected_ids=base.expected_ids+ids,
        answer_span=(len(base.expected_ids),len(base.expected_ids)+len(ids)),
        raw_label_span=(len(base.token_ids),len(base.token_ids)+len(ids)))
