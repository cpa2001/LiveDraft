"""Frame loading and the per-frame pixel budget for the Qwen3-VL backend.

The budget preserves each frame's native aspect ratio -- smart_resize rounds to
a multiple of patch*merge and scales to fit the cap, it does not squash. What
it fixes is the *cost*: at 262144 the 9:16 sources in OmniStar-RNG all land on
a 42x24 grid, so tokens/frame stops being a function of what shot the video.

`opener` is the same seam as inference/backends/livestar.py's: the two eval
drivers wrap their own Image.open(...).convert("RGB") in eval_io._retry so a
transient NFS OSError doesn't abort a 200-video arm. backends/ sits under
inference/ and cannot import evaluate/eval_io, so the retry wrapping is
injected by the caller instead of hardcoded here; the default keeps this
loader's own, retry-free behavior for anyone constructing a FrameLoader
directly (e.g. tests).
"""

import os

import torch
from PIL import Image
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

#: patch_size 16 * merge_size 2, from the model's preprocessor_config.json.
FACTOR = 32
MERGE_SIZE = 2
MIN_PIXELS = 65536
#: smart_resize rounds to a multiple of FACTOR (patch*merge) so the resized
#: frame tiles evenly into merge windows, but Qwen2VLImageProcessorFast's own
#: image_grid_thw is the *pre-merge* patch grid -- resized_h // patch_size,
#: not // FACTOR (see image_processing_qwen2_vl_fast.py _preprocess). Matching
#: that convention is what lets FrameLoader compare frame_grid(...) directly
#: against the grid_thw the real processor returns.
PATCH_SIZE = FACTOR // MERGE_SIZE


def frame_grid(height, width, max_pixels):
    resized_h, resized_w = smart_resize(
        height, width, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=max_pixels
    )
    return resized_h // PATCH_SIZE, resized_w // PATCH_SIZE


def tokens_for_grid(grid_h, grid_w):
    return grid_h * grid_w // (MERGE_SIZE ** 2)


class FrameLoader(object):
    """Loads a video's frames and pins the grid they all share.

    Every OmniStar-RNG video has a constant frame size (verified: 0 of 200
    vary), so one grid per video lets the scorer rebuild image_grid_thw from a
    row count. A video that violated it trips the check below rather than
    silently mis-shaping the prompt.
    """

    def __init__(self, processor, max_pixels, opener=Image.open):
        self.processor = processor
        self.max_pixels = max_pixels
        self.opener = opener
        self.grid = None

    @property
    def rows_per_frame(self):
        return None if self.grid is None else self.grid[0] * self.grid[1]

    @property
    def tokens_per_frame(self):
        return None if self.grid is None else tokens_for_grid(*self.grid)

    def _process(self, image):
        out = self.processor.image_processor(
            images=[image],
            size={"shortest_edge": MIN_PIXELS, "longest_edge": self.max_pixels},
            return_tensors="pt",
        )
        grid_thw = out["image_grid_thw"][0].tolist()
        expected = frame_grid(image.height, image.width, self.max_pixels)
        if (grid_thw[1], grid_thw[2]) != expected:
            raise ValueError(
                "processor returned grid %s for a %dx%d frame at max_pixels=%d; "
                "the budget predicts %s" % (tuple(grid_thw[1:]), image.height,
                                            image.width, self.max_pixels, expected))
        if grid_thw[0] != 1:
            raise ValueError("expected one temporal patch per image, got grid_t=%d"
                             % grid_thw[0])
        if self.grid is None:
            self.grid = expected
        elif self.grid != expected:
            raise ValueError(
                "frames of one video disagree on grid: %s then %s; the scorer "
                "rebuilds image_grid_thw from a row count and needs one grid"
                % (self.grid, expected))
        return out["pixel_values"]

    def load_list(self, image_paths, root_dir):
        self.begin_video()
        return [self.load_frame(p, root_dir) for p in image_paths]

    def begin_video(self):
        self.grid = None

    def load_frame(self, path, root_dir=""):
        """Causal single-frame entry; keeps the grid fixed until begin_video()."""
        return self._process(self.opener(os.path.join(root_dir, path)).convert("RGB"))

    def load_concat(self, image_paths, root_dir):
        """Concatenated patch rows plus the base driver's per-frame counts.

        The counts are all 1: a frame counter for the prompt builder, not
        InternVL tile counts.
        """
        frames = self.load_list(image_paths, root_dir)
        return torch.cat(frames), [1] * len(frames)
