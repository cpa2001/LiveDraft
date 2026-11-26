"""InternVL3-9B behind the backend contract.

No adapter. InternVL3-9B's parameter name space is identical to LiveStar-8B's
-- 573 and 685 tensors reduce to the same 30 normalised key shapes, both
difference sets empty -- so its weights load into LiveStar's own
InternVLChatModel and the method contract (chat / _score_chat / _generate_chat
/ extract_feature / ...) is already satisfied. This module supplies only what
is genuinely different: the tokenizer, the gate's two id sets, the per-frame
token count, and frame loading.

Two facts the id sets rest on, both measured under transformers 4.37.2:

  * InternLM3Tokenizer has no `no_prefix_space_tokens`, so word starts come
    from the sentencepiece U+2581 prefix (60,163 of 128,142 tokens).
  * vocab_size is 128133 but len(tokenizer) is 128142: <img>=128133,
    </img>=128134, <IMG_CONTEXT>=128135 and the rest of the added tokens live
    *outside* vocab_size. `set(range(vocab_size)) - ...` therefore misses them
    entirely, and `--gate-k > 0` would misalign silently.

`opener` is the same seam LiveStarBackend carries: the eval drivers wrap frame
reads in eval_io._retry so a transient NFS OSError does not abort a 200-video
arm, and backends/ cannot import evaluate/eval_io.
"""

import os

import torch
from PIL import Image
from transformers import AutoTokenizer

from streaming_config import MAX_TOKENS_PER_FRAME
from video_preprocess import build_transform, dynamic_preprocess

#: inference/, where LiveStar's remote-code snapshot lives.
_LIVESTAR_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: sentencepiece's word-start marker.
SPIECE_UNDERLINE = "▁"

#: What pixel_shuffle(0.5) leaves of a 448x448 tile: (448/14)^2 * 0.5^2.
NATIVE_TOKENS_PER_FRAME = 256


class InternVL3Backend(object):
    name = "internvl3"
    #: pixel_values row (dim-0) count each frame contributes, for the driver's
    #: streaming window. dynamic_preprocess yields one tile per frame at the
    #: driver's fixed max_num=1, and each tile is one row of pixel_values.
    pixel_rows_per_frame = 1

    def __init__(self, model, tokenizer,
                 tokens_per_frame=NATIVE_TOKENS_PER_FRAME, opener=Image.open):
        if not 1 <= tokens_per_frame <= MAX_TOKENS_PER_FRAME:
            raise ValueError(
                "tokens_per_frame must be in 1..%d (what pixel_shuffle(0.5) "
                "leaves of a 448x448 tile); got %r"
                % (MAX_TOKENS_PER_FRAME, tokens_per_frame))
        self.model = model
        self.tokenizer = tokenizer
        self.tokens_per_frame = tokens_per_frame
        self.opener = opener

    @property
    def word_start_ids(self):
        return {i for token, i in self.tokenizer.get_vocab().items()
                if token.startswith(SPIECE_UNDERLINE)}

    @property
    def special_ids(self):
        # No InternLM2 patch here: this tokenizer's all_special_ids already
        # covers its added tokens, and 92542..92545 are not in this vocabulary.
        return set(self.tokenizer.all_special_ids)

    def run_config(self):
        return {
            "backend": self.name,
            "tokens_per_frame": self.tokens_per_frame,
            "tome_applied": self.tokens_per_frame < NATIVE_TOKENS_PER_FRAME,
        }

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


def _livestar_classes():
    """LiveStar's config and model classes, loaded the way remote code is.

    Not a module-level import: modeling_livestar_chat.py and its siblings use
    relative imports (`from .configuration_livestar_vit import ...`) because
    they are an HF remote-code snapshot, so they only resolve when loaded as a
    package via ``get_class_from_dynamic_module``.

    Deferred to call time for a second reason: LiveStar's remote code does not
    survive transformers 4.57 (InternVLChatConfig() with no arguments leaves
    llm_config unset, and 4.57's to_diff_dict instantiates the class), and the
    pytest suite runs under that version. Importing this module must stay free.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_cls = get_class_from_dynamic_module(
        "configuration_livestar_chat.InternVLChatConfig", _LIVESTAR_CODE_DIR)
    model_cls = get_class_from_dynamic_module(
        "modeling_livestar_chat.InternVLChatModel", _LIVESTAR_CODE_DIR)
    return config_cls, model_cls


def build(model_path, device="cuda", **kwargs):
    tokens_per_frame = kwargs.get("tokens_per_frame")
    if tokens_per_frame is None:
        tokens_per_frame = NATIVE_TOKENS_PER_FRAME
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False)
    config_cls, model_cls = _livestar_classes()
    config = config_cls.from_pretrained(model_path)
    # These three are inert on the model side -- modeling_livestar_chat.py never
    # reads them; what decides tiling is the loader's
    # dynamic_preprocess(max_num=1) and pixel_rows_per_frame above. They are
    # overridden so run_config.json does not record a config claiming
    # max_dynamic_patch=12 next to a loader that tiles at 1, which is a lie a
    # future reader would act on.
    config.dynamic_image_size = False
    config.max_dynamic_patch = 1
    config.use_thumbnail = False
    model = model_cls.from_pretrained(
        model_path, config=config, trust_remote_code=True)
    model = model.to(device).to(torch.bfloat16).eval()
    # num_tome_tokens and num_image_token are hardcoded to 16 in __init__; they
    # are not config-driven. Set both: the first drives extract_feature's merge,
    # the second drives how many <IMG_CONTEXT> tokens the prompt expands to, and
    # a mismatch surfaces as a patch/token count error deep in the forward.
    model.num_tome_tokens = tokens_per_frame
    model.num_image_token = tokens_per_frame
    opener = kwargs.get("opener", Image.open)
    return InternVL3Backend(model=model, tokenizer=tokenizer,
                            tokens_per_frame=tokens_per_frame, opener=opener)
