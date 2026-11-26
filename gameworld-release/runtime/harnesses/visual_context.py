"""Causal history selection, input-delay estimates, and screenshot transformations."""
from collections import OrderedDict
from pathlib import Path
import statistics

from .pillarbox import common_pillarbox, common_uniform_pillarbox


def frame_ids(available, capture_times, current, limit, span=0, stride=1):
    if limit < 1 or stride < 1 or span < 0:
        raise ValueError('Positive frame limit/stride and nonnegative span required')
    now = capture_times[current]
    causal = sorted({frame for frame in available if capture_times[frame] <= now},
        key=lambda frame: (capture_times[frame], frame))
    if current not in causal:
        raise ValueError('Current frame must be present')
    if not span:
        return list(reversed(causal[::-stride][:limit]))
    if limit == 1:
        return [current]
    selected = {current}
    for index in range(1, limit):
        target = now - span * index / (limit - 1)
        selected.add(min(causal, key=lambda frame: (abs(capture_times[frame] - target), capture_times[frame])))
    return sorted(selected, key=lambda frame: (capture_times[frame], frame))


def input_delay(capture_time, now, request_seconds, queue_seconds):
    request = statistics.median(request_seconds) if request_seconds else .15
    queue = statistics.median(queue_seconds) if queue_seconds else 0
    return max(0, now - capture_time) + max(0, request) + max(0, queue)


class PillarboxTransformer:
    def __init__(self, engine, out, mode='pillarbox'):
        self.engine, self.out, self.mode = engine, Path(out), mode
        self.cache = OrderedDict()

    def transform(self, frames):
        if self.mode == 'uniform':
            box, background = common_uniform_pillarbox([frame.image for frame in frames])
        else:
            box, background = common_pillarbox([frame.image for frame in frames]), (0, 0, 0)
        if box is None or box == (0, 0, *frames[0].image.size):
            return frames, []
        self.out.mkdir(parents=True, exist_ok=True)
        result, provenance = [], []
        for frame in frames:
            key = (frame.key, box)
            if key not in self.cache:
                path = self.out / f'{frame.key}_{box[0]}_{box[2]}.png'
                if not path.exists():
                    temporary = path.with_suffix('.tmp.png')
                    frame.image.crop(box).save(temporary, format='PNG')
                    temporary.replace(path)
                self.cache[key] = self.engine.load_frame(path)
            transformed = self.cache[key]
            self.cache.move_to_end(key)
            while len(self.cache) > 48:
                self.cache.popitem(last=False)
            result.append(transformed)
            provenance.append(dict(source_path=frame.path, source_sha256=frame.key,
                background_rgb=background, transform_mode=self.mode,
                crop_box=box, original_size=frame.image.size, transformed_size=transformed.image.size,
                transformed_path=transformed.path, transformed_sha256=transformed.key))
        return result, provenance
