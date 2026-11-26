"""LiveStar-8B on vLLM: stock InternVL with ToMe in ``extract_feature``.

LiveStar is InternVideo2.5 (InternViT-300M + InternLM2.5-7B) SFT'd with every frame
merged from 256 to 16 tokens by ToMe (``num_tome_tokens``). vLLM's InternVL assumes
256 tokens per tile in exactly two places -- the processor's ``image_seq_length``
and the model's ``num_image_token`` -- and has no merge step. This subclass changes
those two numbers and inserts the merge between pixel_shuffle and ``mlp1``, where
``inference/modeling_livestar_chat.py`` has it. Nothing else differs: the LLM, the
tile preprocessing and the prompt expansion are vLLM's own.
"""

from vllm.model_executor.models.internvl import (
    InternVLChatModel,
    InternVLDummyInputsBuilder,
    InternVLMultiModalProcessor,
    InternVLProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.transformers_utils.processors.internvl import InternVLProcessor

from .tome import merge_tokens

#: What LiveStar was SFT'd with; the checkpoint's own config does not record it
#: (the HF remote code hardcodes it), so the serving directory adds it.
DEFAULT_TOME_TOKENS = 16


def tome_tokens(config):
    return int(getattr(config, "num_tome_tokens", DEFAULT_TOME_TOKENS))


class LiveStarProcessingInfo(InternVLProcessingInfo):
    def get_hf_processor(self, **kwargs):
        processor = super().get_hf_processor(**kwargs)
        # Rebuilt rather than patched: image_seq_length is a constructor argument
        # the processor derives its placeholder string from.
        return InternVLProcessor(
            tokenizer=processor.tokenizer,
            image_processor=processor.image_processor,
            video_processor=processor.video_processor,
            image_seq_length=tome_tokens(self.get_hf_config()),
            ctx_video_token=self.ctx_video_token,
        )


@MULTIMODAL_REGISTRY.register_processor(
    InternVLMultiModalProcessor,
    info=LiveStarProcessingInfo,
    dummy_inputs=InternVLDummyInputsBuilder,
)
class LiveStarChatModel(InternVLChatModel):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.num_tome_tokens = tome_tokens(self.config)
        self.num_image_token = self.num_tome_tokens
        self.tome_heads = int(self.config.text_config.num_attention_heads)

    def extract_feature(self, pixel_values):
        vit_embeds = self.vision_model(pixel_values=pixel_values)
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        # LiveStar's local_num_frames is 1, so each tile merges on its own and a
        # frame's tokens never depend on its neighbours -- which is what lets the
        # prefix cache reuse a frame across requests.
        if vit_embeds.shape[1] > self.num_tome_tokens:
            vit_embeds = merge_tokens(vit_embeds, self.num_tome_tokens, self.tome_heads)
        return self.mlp1(vit_embeds)
