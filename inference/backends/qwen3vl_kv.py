"""ViT feature cache packing and KV-cache bridge for the Qwen3-VL HF backend.

- ``cached_vision`` intercepts ``Qwen3VLModel.get_image_features`` to return
  cached visual embeddings during full-sequence scoring or generation while
  saving and restoring ``core.rope_deltas``.
- ``visual_glue_forward`` handles KV-reused suffix forwards by recomputing
  3-D mRoPE ``position_ids`` over the full sequence via ``get_rope_index`` and
  bridging legacy KV tuples to ``DynamicCache``.

Pinned against ``transformers==4.57.6``.
"""

import contextlib
from dataclasses import dataclass
import warnings

import torch
import transformers
from transformers import DynamicCache

#: Transformers version verified for visual_glue_forward and GenerationMixin policy capture.
PINNED_TRANSFORMERS_VERSION = "4.57.6"
if transformers.__version__ != PINNED_TRANSFORMERS_VERSION:
    warnings.warn(
        "The qwen3vl HF KV/policy helpers were verified against transformers=="
        + PINNED_TRANSFORMERS_VERSION
        + "; found transformers=="
        + transformers.__version__
        + ". Validate KV caching and policy capture before relying on HF runs.",
        RuntimeWarning, stacklevel=2)

#: Qwen3VLModel.get_image_features's own per-frame output before its caller
#: torch.cat's it: this module's cache instead carries all of it -- main
#: embeds plus every deepstack layer -- as one tensor per frame so
#: StreamingSession._vis(gids) can torch.cat frames together without knowing
#: any of this exists. See pack_visual_features's docstring for the shape.


def pack_visual_features(image_embeds, deepstack_embeds):
    """Pack one frame's (image_embeds, deepstack_embeds) into one tensor.

    ``image_embeds``: (tokens_per_frame, hidden) -- the frame's merged patch
    tokens, i.e. one entry of the tuple ``Qwen3VLModel.get_image_features``
    returns (its ``torch.split`` by per-image token count already applied).
    ``deepstack_embeds``: the matching slice of each of
    ``deepstack_visual_indexes`` layers' tensors ([8, 16, 24] in this
    checkpoint, but read from the tensors' own count rather than hardcoded).

    Returns shape (1, tokens_per_frame, 1 + len(deepstack_embeds), hidden).
    The frame axis (dim 0) is 1 so StreamingSession._vis's
    ``torch.cat([cache[g] for g in gids])`` (default dim=0) stacks whole
    frames back together -- the same shape convention
    inference/modeling_livestar_chat.py's own ``extract_feature`` uses
    ((num_frames, tokens_per_frame, hidden) there), with one extra axis
    carrying the main embedding and every deepstack layer side by side
    instead of a second cache or a second dict entry.
    """
    variants = torch.stack([image_embeds] + list(deepstack_embeds), dim=1)
    return variants.unsqueeze(0)


def unpack_visual_features(packed):
    """Inverse of pack_visual_features, after _vis has concatenated frames.

    ``packed``: (n_frames, tokens_per_frame, 1 + n_deepstack, hidden).
    Returns (image_embeds, deepstack_list) shaped exactly like
    ``Qwen3VLModel.get_image_features``'s own return value once the caller's
    ``torch.cat(image_embeds, dim=0)`` has run: image_embeds is
    (n_frames*tokens_per_frame, hidden), and each deepstack tensor is the
    same shape, in ``deepstack_visual_indexes`` order.
    """
    hidden = packed.shape[-1]
    n_variants = packed.shape[2]
    image_embeds = packed[:, :, 0, :].reshape(-1, hidden)
    deepstack = [packed[:, :, i, :].reshape(-1, hidden) for i in range(1, n_variants)]
    return image_embeds, deepstack


@contextlib.contextmanager
def cached_vision(lm, packed_features):
    """While active, ``lm.model.get_image_features`` returns the cached
    features instead of recomputing them. With or without vision caching,
    restore the shared core's RoPE state when the call exits.

    ``lm`` is the top-level ``Qwen3VLForConditionalGeneration``; the method
    actually called from inside ``Qwen3VLModel.forward`` lives on
    ``lm.model`` (the ``Qwen3VLModel`` instance) -- ``.model`` is looked up
    lazily, after the no-cache check, so this stays safe to call with
    ``packed_features=None`` against a test double that has no ``.model``
    attribute at all.

    ``Qwen3VLModel.forward`` does ``image_embeds, deepstack_image_embeds =
    self.get_image_features(...)`` and then immediately
    ``torch.cat(image_embeds, dim=0)`` -- so returning the whole
    already-concatenated tensor wrapped in a 1-tuple reproduces exactly what
    that cat would have produced from the real per-image tuple, without this
    needing to know per-frame split sizes.

    Used only around a scoring call with no KV reuse, or around
    ``.generate()``: this codebase's streaming loop never gives ``.generate``
    a KV prefix (see this module's docstring), so there is no cache-position
    bookkeeping to reproduce here -- that is what makes monkeypatching safe
    for these two call sites but not for the KV-reuse one
    (``visual_glue_forward`` below).
    """
    core = getattr(lm, "model", None)
    if core is None:
        if packed_features is not None:
            raise ValueError("cached vision requires a Qwen model core")
        yield
        return
    # Stock forward/generate stores rope_deltas on the shared core. Save and
    # restore even when vision caching is off; the paused planner never reads
    # this global, but foreground calls must not leak it to another request.
    had_rope = hasattr(core, "rope_deltas")
    rope = getattr(core, "rope_deltas", None)
    saved_rope = None if rope is None else rope.clone()
    original = None
    if packed_features is not None:
        image_embeds, deepstack = unpack_visual_features(packed_features)

        def fake_get_image_features(pixel_values, image_grid_thw=None):
            return (image_embeds,), deepstack

        original = core.get_image_features
        core.get_image_features = fake_get_image_features
    try:
        yield
    finally:
        if original is not None:
            core.get_image_features = original
        if had_rope:
            core.rope_deltas = saved_rope
        elif hasattr(core, "rope_deltas"):
            del core.rope_deltas


def visual_glue_forward(chat_model, prepared, visual_features, legacy_kv, labels):
    """The KV-cache path: score a suffix against a reused legacy-tuple prefix.

    Pinned against transformers==4.57.6
    (transformers/models/qwen3_vl/modeling_qwen3_vl.py); this module warns
    at import time if that version does not match what is installed (see
    PINNED_TRANSFORMERS_VERSION above).

    Reimplements the visual-injection block of ``Qwen3VLModel.forward`` (scatter
    image/deepstack embeddings into ``inputs_embeds``, compute 3-D mRoPE
    ``position_ids`` for the *full* sequence via ``get_rope_index``) and then
    calls ``Qwen3VLTextModel.forward`` (``core.language_model``) directly,
    bypassing ``Qwen3VLModel.forward`` itself -- which is what avoids its
    unsafe non-prefill position shortcut (see module docstring).

    ``legacy_kv``: ``None`` (start a fresh cache) or a legacy tuple of
    ``(k, v)`` pairs already truncated to the reused prefix length by the
    caller (mirrors ``inference/modeling_livestar_chat.py``'s
    ``_score_answer``, which computes that prefix length via a longest-
    common-prefix match against ``past_input_ids`` before calling in).

    Returns ``(logits, new_legacy_kv, sliced_labels)``. ``logits`` and
    ``sliced_labels`` cover only the tokens actually scored by this call
    (the full sequence when ``legacy_kv`` is None, the suffix after
    ``past_len`` otherwise) -- the caller aligns them positionally, the same
    way inference/modeling_livestar_chat.py's own kv path does, rather than
    by absolute index into the untruncated sequence.
    """
    lm = chat_model.model
    core = lm.model
    input_ids = prepared.input_ids
    attention_mask = prepared.attention_mask
    image_grid_thw = prepared.image_grid_thw

    inputs_embeds = core.get_input_embeddings()(input_ids)

    if visual_features is not None:
        image_embeds, deepstack = unpack_visual_features(visual_features)
    else:
        pv = prepared.pixel_values.to(chat_model.device).type(core.visual.dtype)
        embeds_tuple, deepstack = core.get_image_features(pv, image_grid_thw)
        image_embeds = torch.cat(embeds_tuple, dim=0)
    image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
    deepstack = [d.to(inputs_embeds.device, inputs_embeds.dtype) for d in deepstack]

    image_mask = (input_ids == lm.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    if inputs_embeds[image_mask].numel() != image_embeds.numel():
        raise ValueError(
            "image features and image tokens do not match: %d image-token "
            "slots but %d feature rows"
            % (int(image_mask[..., 0].sum()), image_embeds.shape[0]))
    inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
    visual_pos_masks = image_mask[..., 0]

    # Full sequence, every call -- never the suffix alone (spec's mRoPE note).
    position_ids, _ = core.get_rope_index(
        input_ids, image_grid_thw, None, attention_mask=attention_mask)

    dyn_cache = None
    past_len = 0
    if legacy_kv is not None:
        past_len = legacy_kv[0][0].shape[2]
        dyn_cache = DynamicCache.from_legacy_cache(legacy_kv)

    if past_len:
        # deepstack_visual_embeds is one row per visual token, not one row
        # per sequence position -- it has to be sliced by how many visual
        # tokens fall in the dropped prefix, not by past_len itself.
        n_visual_before = int(visual_pos_masks[:, :past_len].sum())
        deepstack = [d[n_visual_before:] for d in deepstack]
        inputs_embeds = inputs_embeds[:, past_len:, :]
        position_ids = position_ids[:, :, past_len:]
        visual_pos_masks = visual_pos_masks[:, past_len:]
        if labels is not None:
            labels = labels[:, past_len:]

    outputs = core.language_model(
        input_ids=None, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
        position_ids=position_ids, past_key_values=dyn_cache, use_cache=True,
        visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack)

    logits = lm.lm_head(outputs.last_hidden_state)
    new_legacy_kv = outputs.past_key_values.to_legacy_cache()
    return logits, new_legacy_kv, labels


# -- temporal-recall speculative decoding: the q_len=1 continuation loop -- #
#
# These three functions are qwen3vl.py's Qwen-specific counterpart to
# modeling_livestar_llm.py's InternLM2ForCausalLM.crop_past_key_values /
# ._advance_temporal_token -- same job (crop a verification cache, advance
# one committed token at a time), different mechanics, because Qwen3VL's
# forward wants a `Cache` object and 3-axis mRoPE position_ids where
# InternLM2's wants a legacy tuple and a plain scalar position. The control
# flow (accept/correct/bonus bookkeeping, stopping-criteria checks) stays in
# qwen3vl.py's _generate_temporal_prepared_chat, matching where the rest of
# this module draws its own line between "cache/vision mechanics live here"
# and "decode control flow lives in qwen3vl.py".


def crop_legacy_kv(past_key_values, keep_len):
    """Return a non-mutating legacy-KV view cropped on sequence length."""
    if past_key_values is None or not past_key_values:
        raise ValueError("temporal decode needs verification past_key_values")
    full_len = int(past_key_values[0][0].shape[2])
    if keep_len < 0 or keep_len > full_len:
        raise ValueError(
            "invalid temporal KV crop %d from cache length %d"
            % (keep_len, full_len))
    return tuple(
        (key[:, :, :keep_len, :], value[:, :, :keep_len, :])
        for key, value in past_key_values)


def prompt_tail_position(chat_model, prepared, context_input_ids, context_attention_mask):
    """The 3-axis mRoPE position of ``context_input_ids``'s last token.

    Every token the temporal loop commits after this point (the accepted
    candidate suffix already scored by _verify_prepared_candidate, the
    correction/bonus seed, and greedy continuation) is pure text -- a
    caption never reintroduces an image token -- so each one's position is
    this tail position plus a plain running offset (see
    qwen3vl.py's _position_for). Computed once via the real
    ``get_rope_index`` (the same call visual_glue_forward makes, never the
    unsafe ``self.rope_deltas`` continuation shortcut Qwen3VLModel.forward
    takes on non-prefill steps -- see this module's docstring) rather than
    once per continuation step, since nothing past ``context_len`` can move
    where the images are.
    """
    core = chat_model.model.model
    position_ids, _ = core.get_rope_index(
        context_input_ids, prepared.image_grid_thw, None,
        attention_mask=context_attention_mask)
    return position_ids[:, :, -1:]


def temporal_advance(chat_model, token, legacy_past, attention_mask, position_ids):
    """One q_len=1 continuation step: pure text, no new visual content.

    ``token``: (1, 1) LongTensor, the single committed token to advance past.
    ``legacy_past``: legacy-tuple KV covering every position up to but not
    including ``token``. ``attention_mask``: (1, past_len + 1), covering the
    full running sequence including ``token`` (HF's convention: attention_mask
    spans past+current, unlike input_ids/position_ids which are windowed to
    the new suffix). ``position_ids``: (3, 1, 1) mRoPE position for ``token``.
    Returns ``(next_logits, new_legacy_kv)``, mirroring
    InternLM2ForCausalLM._advance_temporal_token's (outputs.logits[:, -1, :],
    outputs.past_key_values) contract.
    """
    if token.shape != (1, 1):
        raise ValueError("temporal q_len=1 advance needs token shape [1, 1]")
    lm = chat_model.model
    core = lm.model
    dyn_cache = DynamicCache.from_legacy_cache(legacy_past)
    outputs = core.language_model(
        input_ids=token, attention_mask=attention_mask, position_ids=position_ids,
        cache_position=torch.tensor([legacy_past[0][0].shape[2]], device=token.device),
        past_key_values=dyn_cache, use_cache=True,
        visual_pos_masks=None, deepstack_visual_embeds=None)
    logits = lm.lm_head(outputs.last_hidden_state[:, -1:, :])
    new_legacy_kv = outputs.past_key_values.to_legacy_cache()
    return logits[:, -1, :], new_legacy_kv


@dataclass(frozen=True)
class TextDecodeState:
    """One request's pure-text continuation after multimodal prefill.

    Positions are explicit three-axis mRoPE, independent of core.rope_deltas.
    Legacy tuples are immutable by convention: no in-place crop/append. Each
    advance bridges to a fresh DynamicCache whose update concatenates fresh
    tensors. Prefill owns new KV and cloned metadata; it borrows vision only
    for that call and retains no mutable DeepStack/monkeypatch afterwards.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    next_position: torch.Tensor
    past_key_values: tuple
    next_logits: torch.Tensor
    prompt_len: int

    @property
    def cache_position(self):
        return int(self.past_key_values[0][0].shape[2])


def start_text_decode(chat_model, generation):
    """One indivisible prefill. The scheduler must admit its full cost."""
    if generation.consumed:
        raise RuntimeError("prepared chat generation was already consumed")
    logits, past, _ = visual_glue_forward(
        chat_model, generation.prepared, generation.prepared.visual_features, None, None)
    position = prompt_tail_position(
        chat_model, generation.prepared, generation.input_ids, generation.attention_mask)
    generation.consumed = True
    return TextDecodeState(
        generation.input_ids.detach().clone(), generation.attention_mask.detach().clone(),
        position.detach().clone() + 1, past, logits[:, -1, :].detach().clone(),
        int(generation.input_ids.shape[1]))


def advance_text_decode(chat_model, state, token_id):
    """One charged text-token step, returning a new independently resumable state."""
    token = torch.tensor([[int(token_id)]], dtype=state.input_ids.dtype,
                         device=state.input_ids.device)
    mask = torch.cat([state.attention_mask, torch.ones_like(token)], dim=1)
    logits, past = temporal_advance(
        chat_model, token, state.past_key_values, mask, state.next_position)
    return TextDecodeState(
        torch.cat([state.input_ids, token], dim=1), mask, state.next_position + 1,
        past, logits.detach().clone(), state.prompt_len)


def clone_text_decode_state(state):
    """Explicit paid fork, primarily for pause/resume audits; never a shared KV."""
    return TextDecodeState(
        state.input_ids.clone(), state.attention_mask.clone(), state.next_position.clone(),
        tuple((k.clone(), v.clone()) for k, v in state.past_key_values),
        state.next_logits.clone(), state.prompt_len)
