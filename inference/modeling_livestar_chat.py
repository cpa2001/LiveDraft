# ===================================================================
# LiveStar - Live Streaming Assistant 
# for Real-World Online Video Understanding
# ===================================================================
# Modified from: InternVL (Original Copyright (c) 2024 OpenGVLab)
# Licensed under The MIT License [see LICENSE for details]
# ===================================================================

import re
import warnings
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple, Union, Callable

import torch
import torch.utils.checkpoint
import transformers
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import (AutoModel, GenerationConfig, LlamaForCausalLM,
                          LlamaTokenizer)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput, logging

from .configuration_livestar_chat import InternVLChatConfig
from .conversation import get_conv_template
from .modeling_livestar_vit import InternVisionModel, has_flash_attn
from .modeling_livestar_llm import InternLM2ForCausalLM

import time

logger = logging.get_logger(__name__)


@dataclass
class ChatRequest:
    tokenizer: Any
    pixel_values: Any
    question: str
    generation_config: Any
    history: Any = None
    return_history: bool = False
    num_patches_list: Any = None
    past_key_values: Any = None
    img_start_token: str = '<img>'
    img_end_token: str = '</img>'
    img_context_token: str = '<IMG_CONTEXT>'
    verbose: bool = False
    check_answer: Optional[str] = None
    self_check: bool = False
    eval_mode: bool = False
    conversations: Any = None
    use_kvcache: bool = False
    visual_features: Any = None
    past_input_ids: Any = None
    return_token_nll: bool = False
    return_candidate_evidence: bool = False
    capture_generation_policy: bool = False


@dataclass
class PreparedChatContext:
    request: ChatRequest
    pixel_values: Any
    visual_features: Any
    question: str
    history: Any
    num_patches_list: List[int]
    template: Any
    query: str
    query_prefix: str
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    answer_len: Optional[int] = None
    legacy_answer_start: Optional[int] = None
    answer_start_abs: Optional[int] = None
    answer_end_abs: Optional[int] = None


@dataclass
class PreparedChatGeneration:
    """One prompt construction consumed by exactly one decode implementation."""

    request: ChatRequest
    prepared: PreparedChatContext
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    consumed: bool = False


@dataclass
class CandidateEvidence:
    """Short-lived rows already materialised by the gate score forward."""

    candidate_ids: torch.Tensor
    candidate_logits: torch.Tensor
    bonus_logits: Optional[torch.Tensor]
    context_len: int
    scored_input_offset: int


@dataclass
class ChatScoreResult:
    ppl: float
    token_ids: Optional[List[int]]
    token_nll: Optional[List[float]]
    kv: Any
    prepared: PreparedChatContext
    labels: torch.Tensor
    candidate_evidence: Optional[CandidateEvidence] = None


@dataclass
class GenerationPolicyCapture:
    """The exact processors and effective policy used by vanilla generation.

    ``shadow_routing`` declares how the backend invokes ``generate()``:
    ``"inputs_embeds"`` (trivial BOS/empty shadow) or ``"input_ids"`` (full
    prompt shadow). ``speculative_core.decode_policy_matches`` validates the
    observed shadow against this declared routing.
    """

    generation_config: Any
    logits_processor: Any
    stopping_criteria: Any
    input_ids_seq_length: int
    generation_shadow_ids: torch.Tensor
    shadow_routing: Optional[str] = None


@dataclass
class ChatGenerationResult:
    response: str
    history: Any
    past_key_values: Any
    prepared: PreparedChatContext
    generation_policy: Optional[GenerationPolicyCapture] = None
    temporal_decode: Any = None
    temporal_verification: Any = None
    output_ids: Optional[torch.Tensor] = None


@dataclass
class ChatEvaluationResult:
    lm_ppl: Any
    lm_correctness: Any
    prepared: PreparedChatContext



def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int, 
) -> Tuple[Callable, Callable]:
    """
    Applies ToMe with a balanced matching set (50%, 50%).

    Input size is [batch, tokens, channels].
    r indicates the number of tokens to remove (max 50% of tokens).
    """
    protected = 0

    t = metric.shape[1]
    r = min(r, (t - protected) // 2)

    assert r > 0, r

    with torch.no_grad():
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        scores = a @ b.transpose(-1, -2)

        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
        src_idx = edge_idx[..., :r, :]  # Merged Tokens
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_add(-2, dst_idx.expand(n, r, c), src) # , reduce=mode)

        return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape

        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))

        out = torch.zeros(n, metric.shape[1], c, device=x.device, dtype=x.dtype)

        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)

        return out

    return merge, unmerge


def merge_wavg(
    merge: Callable, x: torch.Tensor, size: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies the merge function by taking a weighted average based on token size.
    Returns the merged tensor and the new token sizes.
    """
    if size is None:
        size = torch.ones_like(x[..., 0, None])

    x = merge(x * size, mode="sum")
    size = merge(size, mode="sum")

    x = x / size
    return x, size


def version_cmp(v1, v2, op='eq'):
    import operator

    from packaging import version
    op_func = getattr(operator, op)
    return op_func(version.parse(v1), version.parse(v2))


class InternVLChatModel(PreTrainedModel):
    config_class = InternVLChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _supports_flash_attn_2 = True
    _no_split_modules = ['InternVisionModel', 'LlamaDecoderLayer', 'InternLM2DecoderLayer']

    def __init__(self, config: InternVLChatConfig, vision_model=None, language_model=None, use_flash_attn=True):
        super().__init__(config)

        assert version_cmp(transformers.__version__, '4.36.2', 'ge')
        image_size = config.force_image_size or config.vision_config.image_size
        patch_size = config.vision_config.patch_size
        self.local_num_frames = 1
        self.num_tome_tokens = 16
        self.config = config
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        # self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio ** 2)) //
        self.num_image_token = self.num_tome_tokens // self.local_num_frames
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False
        config.llm_config.attn_implementation = 'flash_attention_2' if use_flash_attn else 'eager'

        logger.info(f'num_image_token: {self.num_image_token}')
        logger.info(f'ps_version: {self.ps_version}')
        if vision_model is not None:
            self.vision_model = vision_model
        else:
            self.vision_model = InternVisionModel(config.vision_config)
        if language_model is not None:
            self.language_model = language_model
        else:
            if config.llm_config.architectures[0] == 'LlamaForCausalLM':
                self.language_model = LlamaForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'InternLM2ForCausalLM':
                self.language_model = InternLM2ForCausalLM(config.llm_config)
            else:
                raise NotImplementedError(f'{config.llm_config.architectures[0]} is not implemented.')

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size

        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size)
        )

        self.img_context_token_id = None
        self.conv_template = get_conv_template(self.template)
        self.system_message = self.conv_template.system_message

    def merge_tokens(self, x, target_num_token):
        r"""
        x = torch.randn(10, 2560, c)
        x = merge_tokens(x, r_merge_list=[1280])
        """
        size = None
        b, p, c = x.shape
        tmp_p = p
        r_merge_list = []
        assert tmp_p > target_num_token, f"{tmp_p} should greater than {target_num_token}"
        while tmp_p != target_num_token:
            if tmp_p - target_num_token <= (tmp_p // 2):
                r_merge_list.append(tmp_p - target_num_token)
                break
            else:
                r_merge_list.append(tmp_p // 2)
                tmp_p = tmp_p - (tmp_p // 2)
                
        
        head = self.config.llm_config.num_attention_heads

        dim = c // head
        for r in r_merge_list:
            metric = x.reshape(b, p, head, dim).mean(2) # [b, p, c//head]
            merge, _ = bipartite_soft_matching(
                metric, 
                r
            )
            x, size = merge_wavg(merge, x, size)
            _, p, _ = x.shape
        # x = x.reshape(-1, c)  # 300, 1024
        return x
    
    def forward(
            self,
            pixel_values: torch.FloatTensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            image_flags: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        vit_embeds = self.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)

        if torch.distributed.get_rank() == 0:
            print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.img_context_token_id)
        try:
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
        except Exception as e:
            vit_embeds = vit_embeds.reshape(-1, C)
            print(f'warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, '
                  f'vit_embeds.shape={vit_embeds.shape}')
            n_token = selected.sum()
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = outputs.logits

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    def streaming_evaluate(
            self,
            pixel_values: torch.FloatTensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            image_flags: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    
        mask = labels != -100
        padded_mask = torch.cat([torch.full((1, 1), False, device=mask.device), mask], dim=1)
        start_indices = (padded_mask[:, 1:] & ~padded_mask[:, :-1]).nonzero()[:, 1]
        padded_mask_end = torch.cat([mask, torch.full((1, 1), False, device=mask.device)], dim=1)
        end_indices = (padded_mask_end[:, :-1] & ~padded_mask_end[:, 1:]).nonzero()[:, 1]         
        
        position_ids = attention_mask.long().cumsum(-1) - 1
        mask_zero = attention_mask == 0
        batch_size, seq_len = mask_zero.shape
        offset = torch.zeros((batch_size, seq_len), dtype=torch.long, device=position_ids.device)
        current = torch.zeros(batch_size, dtype=torch.long, device=position_ids.device)
        for i in range(1, seq_len):
            current = torch.where(mask_zero[:, i], current + 1, 0)
            offset[:, i] = current
        position_ids += offset * mask_zero.long()
        
        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        vit_embeds = self.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)

        # if torch.distributed.get_rank() == 0:
        #     print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.img_context_token_id)
        try:
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
        except Exception as e:
            vit_embeds = vit_embeds.reshape(-1, C)
            print(f'warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, '
                  f'vit_embeds.shape={vit_embeds.shape}')
            n_token = selected.sum()
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds.reshape(B, N, C)

        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = outputs.logits
        
        lm_ppl_list, lm_correctness_list = [], []

        assert len(start_indices) == len(start_indices)
        for i, (start, end) in enumerate(zip(start_indices, end_indices)):
            current_logits = logits[:, start-1:end+1, :]
            current_labels = labels[:, start-1:end+1]
            shift_logits = current_logits[:, :-1, :].contiguous()
            shift_labels = current_labels[:, 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)

            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
            ppl = torch.exp(loss)
            lm_ppl_list.append(ppl)
                           
            max_indices = torch.argmax(shift_logits, dim=-1)
            num_correct = (max_indices == shift_labels).sum()
            lm_correctness_list.append(num_correct / shift_labels.numel())
                
            max_indices = torch.argmax(shift_logits, dim=-1)
            num_correct = (max_indices == shift_labels).sum()
            accuracy = num_correct.float() / shift_labels.numel()
            lm_correctness_list.append(accuracy)

        lm_ppl = torch.stack(lm_ppl_list).mean() if lm_ppl_list else None
        lm_correctness = torch.stack(lm_correctness_list).float().mean() if lm_correctness_list else None
        return lm_ppl, lm_correctness


    def streaming_infer(
            self,
            pixel_values: torch.FloatTensor,
            visual_features: Optional[torch.FloatTensor] = None,
            use_kvcache: bool = False,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            image_flags: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.squeeze(-1)
        input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()

        vit_embeds = visual_features if visual_features is not None else self.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)

        # if torch.distributed.get_rank() == 0:
        #     print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

        input_ids = input_ids.reshape(B * N)
        selected = (input_ids == self.img_context_token_id)
        try:
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
        except Exception as e:
            vit_embeds = vit_embeds.reshape(-1, C)
            print(f'warning: {e}, input_embeds[selected].shape={input_embeds[selected].shape}, '
                  f'vit_embeds.shape={vit_embeds.shape}')
            n_token = selected.sum()
            input_embeds[selected] = input_embeds[selected] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds.reshape(B, N, C)

        if past_key_values is not None and use_kvcache:
            past_len = past_key_values[0][0].shape[2]
            input_embeds = input_embeds[:, past_len:, :]
            if labels is not None:
                labels = labels[:, past_len:]
            if attention_mask is not None:
                attention_mask = attention_mask[:, past_len:]

        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=(use_cache or use_kvcache),
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = outputs.logits

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss(ignore_index=-100)
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        # N, W, H, C --> N, W, H * scale, C // scale
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
        x = x.permute(0, 2, 1, 3).contiguous()
        # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
        x = x.view(n, int(h * scale_factor), int(w * scale_factor),
                   int(c / (scale_factor * scale_factor)))
        if self.ps_version == 'v1':
            warnings.warn("In ps_version 'v1', the height and width have not been swapped back, "
                          'which results in a transposed image.')
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0] // self.local_num_frames, -1, vit_embeds.shape[-1])
        # ToMe is off when the target is already the whole sequence:
        # merge_tokens opens with `assert tmp_p > target_num_token`, so
        # 256 -> 256 would raise rather than merge nothing. LiveStar is
        # 256 -> 16 and still takes this branch, so its behaviour is unchanged.
        #
        # Guard against inputs already at or below num_tome_tokens during inference.
        if vit_embeds.shape[1] > self.num_tome_tokens:
            vit_embeds = self.merge_tokens(vit_embeds, self.num_tome_tokens)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0] * self.local_num_frames, -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    def batch_chat(self, tokenizer, pixel_values, questions, generation_config, num_patches_list=None,
                   history=None, return_history=False, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
                   IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, image_counts=None):
        if history is not None or return_history:
            print('Now multi-turn chat is not supported in batch_chat.')
            raise NotImplementedError

        if image_counts is not None:
            num_patches_list = image_counts
            print('Warning: `image_counts` is deprecated. Please use `num_patches_list` instead.')

        img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        if verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f'dynamic ViT batch size: {image_bs}')

        queries = []
        for idx, num_patches in enumerate(num_patches_list):
            question = questions[idx]
            if pixel_values is not None and '<image>' not in question:
                question = '<image>\n' + question
            template = get_conv_template(self.template)
            template.system_message = self.system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
            queries.append(query)

        tokenizer.padding_side = 'left'
        model_inputs = tokenizer(queries, return_tensors='pt', padding=True)
        input_ids = model_inputs['input_ids'].to(self.device)
        attention_mask = model_inputs['attention_mask'].to(self.device)
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())
        generation_config['eos_token_id'] = eos_token_id
        generation_output = self.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **generation_config
        )
        responses = tokenizer.batch_decode(generation_output, skip_special_tokens=True)
        responses = [response.split(template.sep.strip())[0].strip() for response in responses]
        return responses

    def _prepare_chat_context(self, request: ChatRequest) -> PreparedChatContext:
        tokenizer = request.tokenizer
        pixel_values = request.pixel_values
        visual_features = request.visual_features
        question = request.question
        history = request.history
        num_patches_list = request.num_patches_list

        if history is None and pixel_values is not None and '<image>' not in question:
            question = '<image>\n' + question

        if request.self_check == True:
            last_pixel_frame = pixel_values[-1:]
            pixel_values = torch.cat((pixel_values, last_pixel_frame), dim=0)
            last_patch_frame = num_patches_list[-1]
            num_patches_list.append(last_patch_frame)
            if visual_features is not None:
                visual_features = torch.cat(
                    (visual_features, visual_features[-1:]), dim=0
                )

        if num_patches_list is None:
            num_patches_list = (
                [pixel_values.shape[0]] if pixel_values is not None else []
            )
        assert pixel_values is None or len(pixel_values) == sum(num_patches_list)

        img_context_token_id = tokenizer.convert_tokens_to_ids(
            request.img_context_token
        )
        self.img_context_token_id = img_context_token_id

        template = get_conv_template(self.template)
        template.system_message = self.system_message
        eos_token_id = tokenizer.convert_tokens_to_ids(template.sep.strip())

        if request.eval_mode:
            for human, gpt in zip(
                request.conversations[::2], request.conversations[1::2]
            ):
                template.append_message(template.roles[0], human['value'])
                template.append_message(template.roles[1], gpt['value'])
                query = template.get_prompt()
                query_prefix = template.get_prompt()
        else:
            history = [] if history is None else history
            for old_question, old_answer in history:
                template.append_message(template.roles[0], old_question)
                template.append_message(template.roles[1], old_answer)
            template.append_message(template.roles[0], question)
            query_prefix = template.get_prompt()
            template.append_message(template.roles[1], request.check_answer)
            query = template.get_prompt()

        if request.verbose and pixel_values is not None:
            image_bs = pixel_values.shape[0]
            print(f'dynamic ViT batch size: {image_bs}')

        for num_patches in num_patches_list:
            image_tokens = (
                request.img_start_token
                + request.img_context_token * self.num_image_token * num_patches
                + request.img_end_token
            )
            img_index = query.rfind('<image>')
            query = (
                query[:img_index]
                + image_tokens
                + query[img_index + len('<image>'):]
            )
            img_index = query_prefix.rfind('<image>')
            query_prefix = (
                query_prefix[:img_index]
                + image_tokens
                + query_prefix[img_index + len('<image>'):]
            )

        model_inputs = tokenizer(query, return_tensors='pt')
        input_ids = model_inputs['input_ids'].to(self.device)
        attention_mask = model_inputs['attention_mask'].to(self.device)
        request.generation_config['eos_token_id'] = eos_token_id

        answer_len = None
        legacy_answer_start = None
        answer_start_abs = None
        answer_end_abs = None
        if not request.eval_mode and request.check_answer is not None:
            input_ids_prefix = tokenizer(query_prefix)['input_ids']
            answer_len = input_ids.shape[1] - len(input_ids_prefix)
            legacy_answer_start = -answer_len + 4
            answer_start_abs = len(input_ids_prefix) + 4
            answer_end_abs = input_ids.shape[1] - 1

        return PreparedChatContext(
            request=request,
            pixel_values=pixel_values,
            visual_features=visual_features,
            question=question,
            history=history,
            num_patches_list=num_patches_list,
            template=template,
            query=query,
            query_prefix=query_prefix,
            input_ids=input_ids,
            attention_mask=attention_mask,
            answer_len=answer_len,
            legacy_answer_start=legacy_answer_start,
            answer_start_abs=answer_start_abs,
            answer_end_abs=answer_end_abs,
        )

    def _evaluate_conversations(
            self, request: ChatRequest) -> ChatEvaluationResult:
        prepared = self._prepare_chat_context(request)
        input_ids = prepared.input_ids
        labels = torch.full_like(input_ids, -100)
        for i, seq in enumerate(input_ids):
            start_indices, end_indices, stack = [], [], []
            for idx, token in enumerate(seq):
                if token == 92544 and stack:
                    start_indices.append(idx)
                    end_indices.append(stack.pop())
                elif token == 92545 and idx + 2 < len(seq) and seq[idx + 2] == 92542:
                    stack.append(idx + 1)

            last_end_idx = stack.pop() if stack else len(seq)
            last_start_idx = len(seq)

            for s, e in zip(start_indices, end_indices):
                labels[i][e+7:min(s-9, len(seq))] = seq[e+7:min(s-9, len(seq))]

            labels[i][last_end_idx+7:min(last_start_idx-1, len(seq))] = (
                seq[last_end_idx+7:min(last_start_idx-1, len(seq))]
            )

        lm_ppl, lm_correctness = self.streaming_evaluate(
            pixel_values=prepared.pixel_values,
            input_ids=input_ids,
            attention_mask=prepared.attention_mask,
            image_flags=torch.tensor(prepared.num_patches_list),
            labels=labels,
        )
        return ChatEvaluationResult(
            lm_ppl=lm_ppl,
            lm_correctness=lm_correctness,
            prepared=prepared,
        )

    def _score_answer(self, request: ChatRequest) -> ChatScoreResult:
        prepared = self._prepare_chat_context(request)
        input_ids = prepared.input_ids
        width = input_ids.shape[1]
        legacy_start, legacy_end, _ = slice(
            prepared.legacy_answer_start, -1
        ).indices(width)
        explicit_start, explicit_end, _ = slice(
            prepared.answer_start_abs, prepared.answer_end_abs
        ).indices(width)
        assert (legacy_start, legacy_end) == (explicit_start, explicit_end), (
            'legacy and explicit answer spans disagree: %s vs %s'
            % ((legacy_start, legacy_end), (explicit_start, explicit_end))
        )
        legacy_answer_ids = input_ids[:, prepared.legacy_answer_start:-1]
        explicit_answer_ids = input_ids[:, explicit_start:explicit_end]
        # Same storage, offset, shape and stride proves token-for-token identity
        # without launching a CUDA comparison or adding a device sync.
        assert legacy_answer_ids.shape == explicit_answer_ids.shape
        assert legacy_answer_ids.stride() == explicit_answer_ids.stride()
        assert legacy_answer_ids.data_ptr() == explicit_answer_ids.data_ptr()

        labels = torch.full_like(input_ids, -100)
        labels[:, explicit_start:explicit_end] = explicit_answer_ids
        kv_in = None
        if (
            request.use_kvcache
            and request.past_key_values is not None
            and request.past_input_ids is not None
        ):
            a, b = request.past_input_ids[0], input_ids[0]
            mn = min(
                a.shape[0], b.shape[0], request.past_key_values[0][0].shape[2]
            )
            # Vectorised on purpose: unlike a Python token loop, this keeps the
            # existing two-sync prefix match regardless of shared-prefix length.
            P = 0
            if mn > 0:
                diff = (a[:mn] != b[:mn]).nonzero()
                P = int(diff[0]) if diff.numel() else int(mn)
            P = min(P, input_ids.shape[1] - 1)
            if request.return_candidate_evidence:
                # The local suffix must retain the final prompt row: its
                # logits predict the first candidate token.  Ordinary scoring
                # keeps its historical LCP bound unchanged.
                P = min(P, prepared.answer_start_abs - 1)
            if P > 0:
                kv_in = tuple(
                    (k[:, :, :P, :], v[:, :, :P, :])
                    for k, v in request.past_key_values
                )
        check_output = self.streaming_infer(
            pixel_values=prepared.pixel_values,
            visual_features=prepared.visual_features,
            input_ids=input_ids,
            attention_mask=prepared.attention_mask,
            image_flags=torch.tensor(prepared.num_patches_list),
            labels=labels,
            past_key_values=kv_in,
            use_kvcache=request.use_kvcache,
        )
        ppl = torch.exp(check_output.loss).item()
        kv_out = (
            (check_output.past_key_values, input_ids)
            if request.use_kvcache
            else None
        )

        answer_token_ids = None
        token_nll = None
        candidate_evidence = None
        if request.return_candidate_evidence and not request.return_token_nll:
            raise ValueError(
                "candidate evidence requires the existing token-NLL score path"
            )
        if request.return_token_nll:
            # Same forward, second view: mirror streaming_infer's one-token
            # shift over exactly the labels used for its scalar loss.
            logits = check_output.logits
            lab = (
                labels[:, -logits.shape[1]:]
                if labels.shape[1] != logits.shape[1]
                else labels
            )
            shift_logits = logits[:, :-1, :].float()
            shift_labels = lab[:, 1:]
            keep = shift_labels[0] != -100
            sel_logits = shift_logits[0][keep]
            sel_labels = shift_labels[0][keep]
            nll = torch.nn.functional.cross_entropy(
                sel_logits, sel_labels, reduction='none'
            )
            answer_token_ids = sel_labels.tolist()
            token_nll = [float(x) for x in nll]

            if request.return_candidate_evidence:
                if sel_labels.numel() != explicit_answer_ids.numel():
                    raise RuntimeError(
                        "verification suffix lost candidate rows: got %d of %d"
                        % (sel_labels.numel(), explicit_answer_ids.numel())
                    )
                # shift_labels position q is predicted by logits position q-1.
                # The logits at the final candidate input position therefore
                # predict the optional speculative bonus token.
                label_positions = keep.nonzero(as_tuple=False).flatten() + 1
                bonus_logits = (
                    # ``logits`` is already fp32, so ``.float()`` alone would
                    # leave a one-row view retaining the complete local suffix
                    # allocation.  The bonus row is only one vocab vector and
                    # must own its storage while the full logits are released.
                    logits[0, int(label_positions[-1])].float().clone()
                    if label_positions.numel()
                    else None
                )
                candidate_evidence = CandidateEvidence(
                    candidate_ids=sel_labels.detach(),
                    candidate_logits=sel_logits.detach(),
                    bonus_logits=(
                        None if bonus_logits is None else bonus_logits.detach()
                    ),
                    context_len=int(prepared.answer_start_abs),
                    scored_input_offset=int(input_ids.shape[1] - logits.shape[1]),
                )

            span_text = request.tokenizer.decode(
                answer_token_ids, skip_special_tokens=True
            ).strip()
            assert span_text == request.check_answer.strip(), (
                'answer span does not decode back to check_answer; the hardcoded '
                'template offsets (+4/-1) no longer hold.\n  span: %r\n  want: %r'
                % (span_text, request.check_answer.strip())
            )

        return ChatScoreResult(
            ppl=ppl,
            token_ids=answer_token_ids,
            token_nll=token_nll,
            kv=kv_out,
            prepared=prepared,
            labels=labels,
            candidate_evidence=candidate_evidence,
        )

    def _prepare_generation(
            self, request: ChatRequest) -> PreparedChatGeneration:
        prepared = self._prepare_chat_context(request)
        return PreparedChatGeneration(
            request=request,
            prepared=prepared,
            input_ids=prepared.input_ids,
            attention_mask=prepared.attention_mask,
        )

    @staticmethod
    def _claim_prepared_generation(generation: PreparedChatGeneration) -> None:
        if generation.consumed:
            raise RuntimeError("prepared chat generation was already consumed")
        generation.consumed = True

    def _verify_prepared_candidate(
            self, generation: PreparedChatGeneration,
            candidate_ids: torch.Tensor,
    ) -> Tuple[CandidateEvidence, Any]:
        """Teacher-force ``candidate_ids`` on the prepared speak prompt.

        One forward over ``[prompt + candidate]`` yields the target logits for
        every candidate position, the next-token (bonus) row, and a KV cache
        the temporal consumer can crop to ``prompt + accepted``.  The prompt
        tensors are the prepared generation's own, so the verification
        context is the vanilla generation context by construction; unlike the
        gate's evidence this forward is paid, not reused.  The prepared
        generation is not consumed here -- exactly one decode implementation
        still claims it afterwards.
        """
        if generation.consumed:
            raise RuntimeError("prepared chat generation was already consumed")
        prepared = generation.prepared
        candidate = torch.as_tensor(
            candidate_ids,
            dtype=generation.input_ids.dtype,
            device=generation.input_ids.device,
        ).flatten()
        if candidate.numel() == 0:
            raise ValueError(
                "candidate verification needs a non-empty candidate"
            )
        prompt_len = int(generation.input_ids.shape[1])
        input_ids = torch.cat(
            [generation.input_ids, candidate.reshape(1, -1)], dim=1
        )
        attention_mask = torch.cat(
            [
                generation.attention_mask,
                torch.ones(
                    (1, int(candidate.numel())),
                    dtype=generation.attention_mask.dtype,
                    device=generation.attention_mask.device,
                ),
            ],
            dim=1,
        )
        labels = torch.full_like(input_ids, -100)
        labels[0, prompt_len:] = candidate
        output = self.streaming_infer(
            pixel_values=prepared.pixel_values,
            visual_features=prepared.visual_features,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_flags=torch.tensor(prepared.num_patches_list),
            labels=labels,
            past_key_values=None,
            use_kvcache=True,
        )
        logits = output.logits
        if logits.shape[1] != input_ids.shape[1]:
            raise RuntimeError(
                "candidate verification expected logits over the full "
                "sequence, got %d of %d positions"
                % (int(logits.shape[1]), int(input_ids.shape[1]))
            )
        # Position p-1 predicts token p: candidate token i (absolute position
        # prompt_len + i) is predicted by row prompt_len - 1 + i, and the row
        # at the final candidate position predicts the optional bonus token.
        # Both slices are cloned so the full-sequence logits storage is
        # released instead of surviving behind a view.
        end = prompt_len - 1 + int(candidate.numel())
        candidate_logits = (
            logits[0, prompt_len - 1:end].float().detach().clone()
        )
        bonus_logits = logits[0, end].float().detach().clone()
        evidence = CandidateEvidence(
            candidate_ids=candidate.detach().clone(),
            candidate_logits=candidate_logits,
            bonus_logits=bonus_logits,
            context_len=prompt_len,
            scored_input_offset=0,
        )
        return evidence, output.past_key_values

    def _capture_prepared_generation_policy(
            self, generation: PreparedChatGeneration) -> GenerationPolicyCapture:
        """Construct the exact vanilla policy without running a model forward."""
        if generation.consumed:
            raise RuntimeError("cannot inspect a consumed prepared generation")
        captures = []

        def capture_policy(**values):
            # InternVLChatModel always invokes language_model.generate via inputs_embeds.
            captures.append(
                GenerationPolicyCapture(shadow_routing="inputs_embeds", **values)
            )

        # With ``inputs_embeds`` Transformers 4.37.2 creates the same BOS-only
        # generation shadow regardless of multimodal prompt width.  A one-row
        # embedding view is therefore sufficient to run the shared policy
        # construction path; ``prepare_only`` returns before target prefill.
        dummy_embeds = self.language_model.get_input_embeddings().weight[:1]
        dummy_embeds = dummy_embeds.unsqueeze(0)
        self.language_model.generate(
            inputs_embeds=dummy_embeds,
            return_dict_in_generate=True,
            use_cache=True,
            use_kvcache=False,
            generation_observer=capture_policy,
            prepare_only=True,
            **generation.request.generation_config,
        )
        if len(captures) != 1:
            raise RuntimeError(
                "generation policy preparation did not expose exactly one policy"
            )
        return captures[0]

    def _finalize_prepared_generation(
            self, generation: PreparedChatGeneration, generation_output,
            new_past_key_values, generation_policy=None,
            temporal_decode=None) -> ChatGenerationResult:
        request = generation.request
        prepared = generation.prepared
        response = request.tokenizer.batch_decode(
            generation_output, skip_special_tokens=True
        )[0]
        response = response.split(prepared.template.sep.strip())[0].strip()
        prepared.history.append((prepared.question, response))
        if not request.return_history and request.verbose:
            query_to_print = prepared.query.replace(request.img_context_token, '')
            query_to_print = query_to_print.replace(
                f'{request.img_start_token}{request.img_end_token}', '<image>'
            )
            print(query_to_print, response)
        return ChatGenerationResult(
            response=response,
            history=prepared.history,
            past_key_values=new_past_key_values,
            prepared=prepared,
            generation_policy=generation_policy,
            temporal_decode=temporal_decode,
            output_ids=generation_output.detach(),
        )

    def _generate_prepared_answer(
            self, generation: PreparedChatGeneration,
            capture_generation_policy: bool = False) -> ChatGenerationResult:
        self._claim_prepared_generation(generation)
        request = generation.request
        prepared = generation.prepared

        policy_captures = []

        def capture_policy(**values):
            # Same fact as _capture_prepared_generation_policy's own
            # capture_policy: self.generate() a few lines below always
            # routes through InternVLChatModel.generate's inputs_embeds
            # path (both its pixel_values and no-pixel_values branches
            # build input_embeds and call
            # self.language_model.generate(inputs_embeds=...)), never
            # input_ids directly.
            policy_captures.append(
                GenerationPolicyCapture(shadow_routing="inputs_embeds", **values)
            )

        observer_kwargs = {}
        if capture_generation_policy:
            observer_kwargs["generation_observer"] = capture_policy

        generation_output, new_past_key_values = self.generate(
            pixel_values=prepared.pixel_values,
            input_ids=generation.input_ids,
            attention_mask=generation.attention_mask,
            past_key_values=request.past_key_values,
            use_kvcache=request.use_kvcache,
            visual_features=prepared.visual_features,
            **observer_kwargs,
            **request.generation_config,
        )
        if capture_generation_policy and len(policy_captures) != 1:
            raise RuntimeError(
                "vanilla generation did not expose exactly one decode policy"
            )
        return self._finalize_prepared_generation(
            generation,
            generation_output,
            new_past_key_values,
            generation_policy=(policy_captures[0] if policy_captures else None),
        )

    def _generate_temporal_prepared_answer(
            self, generation: PreparedChatGeneration, *,
            verification_past_key_values, candidate_ids,
            accepted_len: int, correction_id: Optional[int],
            bonus_id: Optional[int], accepted_eos: bool,
            context_len: int,
            generation_policy: GenerationPolicyCapture) -> ChatGenerationResult:
        if generation_policy is None:
            raise ValueError("temporal decode needs the prepared vanilla policy")
        if generation.input_ids.shape[1] != int(context_len):
            raise ValueError(
                "temporal speak context length %d does not match verification %d"
                % (generation.input_ids.shape[1], context_len)
            )
        config = generation_policy.generation_config
        max_new_tokens = getattr(config, "max_new_tokens", None)
        if max_new_tokens is None:
            raise ValueError("temporal decode needs an explicit max_new_tokens")
        eos_token_id = getattr(config, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_ids = ()
        elif isinstance(eos_token_id, int):
            eos_token_ids = (int(eos_token_id),)
        else:
            eos_token_ids = tuple(int(value) for value in eos_token_id)

        self._claim_prepared_generation(generation)
        temporal = self.language_model.temporal_greedy_search(
            verification_past_key_values=verification_past_key_values,
            context_attention_mask=generation.attention_mask,
            context_len=int(context_len),
            candidate_ids=candidate_ids,
            accepted_len=int(accepted_len),
            correction_id=correction_id,
            bonus_id=bonus_id,
            accepted_eos=bool(accepted_eos),
            generation_shadow_ids=generation_policy.generation_shadow_ids,
            logits_processor=generation_policy.logits_processor,
            stopping_criteria=generation_policy.stopping_criteria,
            eos_token_ids=eos_token_ids,
            max_new_tokens=int(max_new_tokens),
        )
        return self._finalize_prepared_generation(
            generation,
            temporal.sequences,
            temporal.past_key_values,
            generation_policy=generation_policy,
            temporal_decode=temporal,
        )

    def _generate_answer(self, request: ChatRequest) -> ChatGenerationResult:
        generation = self._prepare_generation(request)
        return self._generate_prepared_answer(
            generation,
            capture_generation_policy=request.capture_generation_policy,
        )

    def _score_chat(
            self, tokenizer, pixel_values, question, generation_config,
            check_answer, history=None, return_history=False,
            num_patches_list=None, past_key_values=None,
            IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
            IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, self_check=False,
            use_kvcache=False, visual_features=None, past_input_ids=None,
            return_token_nll=False, return_candidate_evidence=False):
        request = ChatRequest(
            tokenizer=tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=generation_config,
            history=history,
            return_history=return_history,
            num_patches_list=num_patches_list,
            past_key_values=past_key_values,
            img_start_token=IMG_START_TOKEN,
            img_end_token=IMG_END_TOKEN,
            img_context_token=IMG_CONTEXT_TOKEN,
            verbose=verbose,
            check_answer=check_answer,
            self_check=self_check,
            use_kvcache=use_kvcache,
            visual_features=visual_features,
            past_input_ids=past_input_ids,
            return_token_nll=return_token_nll,
            return_candidate_evidence=return_candidate_evidence,
        )
        return self._score_answer(request)

    def _prepare_generation_chat(
            self, tokenizer, pixel_values, question, generation_config,
            history=None, return_history=True, num_patches_list=None,
            past_key_values=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
            IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, self_check=False,
            use_kvcache=False, visual_features=None,
            capture_generation_policy=False):
        request = ChatRequest(
            tokenizer=tokenizer,
            pixel_values=pixel_values,
            question=question,
            generation_config=generation_config,
            history=history,
            return_history=return_history,
            num_patches_list=num_patches_list,
            past_key_values=past_key_values,
            img_start_token=IMG_START_TOKEN,
            img_end_token=IMG_END_TOKEN,
            img_context_token=IMG_CONTEXT_TOKEN,
            verbose=verbose,
            self_check=self_check,
            use_kvcache=use_kvcache,
            visual_features=visual_features,
            capture_generation_policy=capture_generation_policy,
        )
        return self._prepare_generation(request)

    def _generate_prepared_chat(
            self, generation: PreparedChatGeneration,
            capture_generation_policy=False):
        return self._generate_prepared_answer(
            generation,
            capture_generation_policy=capture_generation_policy,
        )

    def _generate_temporal_prepared_chat(self, generation, **kwargs):
        return self._generate_temporal_prepared_answer(generation, **kwargs)

    def _generate_chat(
            self, tokenizer, pixel_values, question, generation_config,
            history=None, return_history=True, num_patches_list=None,
            past_key_values=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
            IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, self_check=False,
            use_kvcache=False, visual_features=None,
            capture_generation_policy=False):
        generation = self._prepare_generation_chat(
            tokenizer, pixel_values, question, generation_config,
            history=history,
            return_history=return_history,
            num_patches_list=num_patches_list,
            past_key_values=past_key_values,
            IMG_START_TOKEN=IMG_START_TOKEN,
            IMG_END_TOKEN=IMG_END_TOKEN,
            IMG_CONTEXT_TOKEN=IMG_CONTEXT_TOKEN,
            verbose=verbose,
            self_check=self_check,
            use_kvcache=use_kvcache,
            visual_features=visual_features,
            capture_generation_policy=capture_generation_policy,
        )
        return self._generate_prepared_chat(
            generation,
            capture_generation_policy=capture_generation_policy,
        )

    def chat(self, tokenizer, pixel_values, question, generation_config, history=None, return_history=False,
             num_patches_list=None, past_key_values=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
             verbose=False, check_answer=None, self_check=False, eval=False, conversations=None, use_kvcache=False, visual_features=None, past_input_ids=None,
             return_token_nll=False):
        request = ChatRequest(
            tokenizer, pixel_values, question, generation_config, history,
            return_history, num_patches_list, past_key_values, IMG_START_TOKEN,
            IMG_END_TOKEN, IMG_CONTEXT_TOKEN, verbose, check_answer, self_check,
            eval, conversations, use_kvcache, visual_features, past_input_ids,
            return_token_nll,
        )
        if eval:
            result = self._evaluate_conversations(request)
            return result.lm_ppl, result.lm_correctness
        if check_answer is not None:
            result = self._score_answer(request)
            if return_token_nll:
                return result.ppl, result.token_ids, result.token_nll, result.kv
            return result.ppl, result.kv
        result = self._generate_answer(request)
        if return_history:
            return result.response, result.history, result.past_key_values
        return result.response

    @torch.no_grad()
    def generate(
            self,
            pixel_values: Optional[torch.FloatTensor] = None,
            input_ids: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.LongTensor] = None,
            visual_features: Optional[torch.FloatTensor] = None,
            generation_config: Optional[GenerationConfig] = None,
            output_hidden_states: Optional[bool] = None,
            past_key_values=None,
            use_kvcache=False,
            use_cache=True,
            generation_observer=None,
            **generate_kwargs,
    ) -> torch.LongTensor:

        assert self.img_context_token_id is not None
        if pixel_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(pixel_values)
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            input_ids = input_ids.reshape(B * N)
            selected = (input_ids == self.img_context_token_id)
            assert selected.sum() != 0
            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)

            input_embeds = input_embeds.reshape(B, N, C)
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)
            
        if past_key_values is not None and use_kvcache:
            past_key_len = past_key_values[0][0].shape[2]  # [B, num_heads, past_len, head_dim]
            input_embeds = input_embeds[:, past_key_len:, :]
            attention_mask = attention_mask[:, past_key_len:] if attention_mask is not None else None
        
        outputs, new_past_key_values = self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=use_cache,
            use_kvcache=use_kvcache,
            return_dict_in_generate=True,
            generation_observer=generation_observer,
            **generate_kwargs,
        )
        if use_kvcache:
            return outputs, new_past_key_values
        else:
            return outputs, None
