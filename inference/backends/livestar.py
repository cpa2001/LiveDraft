"""LiveStar-8B behind the backend contract.

A passthrough. Every expression is lifted verbatim from the call site it
replaces, so --backend livestar reproduces the readings already committed
under eval_result/.

`opener` is the one seam this module needs: the two eval drivers used to wrap
their own Image.open(...).convert("RGB") in eval_io._retry so a transient NFS
OSError didn't abort a 200-video arm. backends/ sits under inference/ and
cannot import evaluate/eval_io, so the retry wrapping is injected by the
caller instead of hardcoded here; the default keeps this module's own,
retry-free behavior for anyone constructing a LiveStarBackend directly (e.g.
tests, or the throwaway instances the eval drivers' loaders build).
"""

import os

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from video_preprocess import build_transform, dynamic_preprocess

#: InternLM2 added/special ids that live outside the sentencepiece vocab and so
#: are in neither the word-start nor the no-prefix-space set. Treated as word
#: starts so the top-k gate's backtrack cannot run past them.
_INTERNLM2_ADDED_IDS = frozenset({92542, 92543, 92544, 92545})

#: ToMe merges each frame to InternVLChatModel.num_image_token tokens.
TOKENS_PER_FRAME = 16


class LiveStarBackend(object):
    name = "livestar"
    tokens_per_frame = TOKENS_PER_FRAME
    #: pixel_values row (dim-0) count each frame contributes, for the driver's
    #: streaming window (pixel_values[:n_frames * pixel_rows_per_frame]).
    #: dynamic_preprocess yields one tile per frame at the driver's fixed
    #: max_num=1, and each tile is one row of pixel_values, so this is 1 --
    #: matching the driver's existing "row index == frame count" slicing
    #: exactly, unchanged. A backend whose pixel_values are patch-granular
    #: rather than tile-granular (Qwen3-VL) overrides this.
    pixel_rows_per_frame = 1

    def __init__(self, model, tokenizer, opener=Image.open, tokens_per_frame=None):
        if tokens_per_frame is not None and tokens_per_frame != TOKENS_PER_FRAME:
            raise ValueError(
                "LiveStarBackend is fixed at %d tokens per frame (its ToMe "
                "target); got %r" % (TOKENS_PER_FRAME, tokens_per_frame))
        self.model = model
        self.tokenizer = tokenizer
        self.opener = opener

    @property
    def word_start_ids(self):
        return (set(range(self.tokenizer.vocab_size))
                - set(self.tokenizer.no_prefix_space_tokens))

    @property
    def special_ids(self):
        return set(self.tokenizer.all_special_ids) | set(_INTERNLM2_ADDED_IDS)

    def run_config(self):
        return {"backend": self.name, "tokens_per_frame": self.tokens_per_frame}

    def _tiles(self, image_paths, root_dir, input_size, max_num):
        transform = build_transform(input_size=input_size)
        for path in image_paths:
            image = self.opener(os.path.join(root_dir, path)).convert("RGB")
            tiles = dynamic_preprocess(
                image, image_size=input_size, use_thumbnail=True, max_num=max_num
            )
            yield torch.stack([transform(tile) for tile in tiles])

    def load_frames_concat(self, image_paths, root_dir, input_size=448, max_num=1):
        per_frame = list(self._tiles(image_paths, root_dir, input_size, max_num))
        return torch.cat(per_frame), [int(t.shape[0]) for t in per_frame]

    def load_frames_list(self, image_paths, root_dir, input_size=448, max_num=1):
        return list(self._tiles(image_paths, root_dir, input_size, max_num))


def build(model_path, device="cuda", **kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model = model.half().to(device).to(torch.bfloat16).eval()
    opener = kwargs.get("opener", Image.open)
    return LiveStarBackend(model=model, tokenizer=tokenizer, opener=opener,
                           tokens_per_frame=kwargs.get("tokens_per_frame"))
