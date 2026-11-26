"""Qwen3-VL Instruct/Thinking adapter implementing the InternVLChatModel contract.

Encapsulates Qwen3-VL prompt formatting, ViT/KV caching (delegated to
``qwen3vl_kv.py``), and policy capture so ``StreamingSession``, ``gate_core``,
and ``tshm`` remain backbone-agnostic.
"""

import copy
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (AutoProcessor, LogitsProcessorList,
                          Qwen3VLForConditionalGeneration,
                          StoppingCriteriaList)

from . import qwen3vl_kv
from .qwen3vl_frames import MERGE_SIZE, FrameLoader
from .qwen3vl_prompt import (TokenizerShim, build_texts, expand_image_pads,
                             locate_answer_span)

_STAGE1 = ("%s is not supported on --backend qwen3vl: %s.")

_KV_GENERATE_REFUSAL = (
    "--kv-cache and --kv are not supported by generation on --backend qwen3vl: "
    "no driver that can select this backend ever reuses a KV prefix for "
    "generation (only scoring does), so this path was never built or "
    "validated. Drop use_kvcache/past_key_values.")


def _load_livestar_chat_module():
    """Load ``inference/modeling_livestar_chat.py`` under a synthetic package so
    its relative imports resolve when ``inference/`` is on ``sys.path``.
    """
    package_name = "_livestar_chat_for_qwen3vl_backend"
    module_name = package_name + ".modeling_livestar_chat"
    if module_name in sys.modules:
        return sys.modules[module_name]
    inference_dir = Path(__file__).resolve().parent.parent
    package = types.ModuleType(package_name)
    package.__path__ = [str(inference_dir)]
    sys.modules.setdefault(package_name, package)
    spec = importlib.util.spec_from_file_location(
        module_name, inference_dir / "modeling_livestar_chat.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_chat_module = _load_livestar_chat_module()
ChatGenerationResult = _chat_module.ChatGenerationResult
ChatRequest = _chat_module.ChatRequest
ChatScoreResult = _chat_module.ChatScoreResult
PreparedChatContext = _chat_module.PreparedChatContext
PreparedChatGeneration = _chat_module.PreparedChatGeneration
CandidateEvidence = _chat_module.CandidateEvidence
GenerationPolicyCapture = _chat_module.GenerationPolicyCapture
# Reuse the shared TemporalDecodeResult dataclass loaded transitively above.
TemporalDecodeResult = sys.modules[
    _chat_module.__package__ + ".modeling_livestar_llm"
].TemporalDecodeResult


#: Kwargs _generate_answer/_generate_prepared_chat/_capture_prepared_generation_policy
#: must strip before handing a request's generation_config to
#: Qwen3VLForConditionalGeneration.generate() (or to the private
#: GenerationMixin methods that build its policy): do_sample is forced False
#: explicitly instead, so temperature/top_p are inert and transformers warns
#: if they are passed; num_beams is dropped for the same reason (greedy,
#: num_beams=1, is the only decode mode this backend runs); eos_token_id is
#: dropped so the model's own generation_config.json default governs Instruct
#: EOS (Thinking's AnswerPolicy explicitly freezes it after this helper),
#: matching every caller's gen_cfg dict (inference/streaming_infer.py,
#: evaluate/omnistar/eval_omnistar_rng_pro.py), which never sets it explicitly.
_GENERATE_KWARGS_DROP = ("eos_token_id", "temperature", "top_p", "num_beams")


def _effective_generate_kwargs(config):
    """The exact kwargs a vanilla generate() call receives for this backend.

    Both the real generate() call (_generate_answer, _generate_prepared_chat)
    and the policy capture that must describe it
    (_capture_prepared_generation_policy) need the identical kwargs -- any
    divergence between them would make the captured "vanilla policy" not
    actually the policy the real call uses.
    """
    cfg = dict(config or {})
    for key in _GENERATE_KWARGS_DROP:
        cfg.pop(key, None)
    cfg["do_sample"] = False
    return cfg


class Qwen3VLChatModel(object):
    def __init__(self, model, shim, loader):
        self.model = model
        self.tokenizer = shim
        self.loader = loader
        self.answer_policy = shim.answer_policy

    @property
    def device(self):
        return self.model.device

    @property
    def language_model(self):
        return self.model.language_model

    def extract_feature(self, pixel_values):
        """Encode one or more whole frames and pack them for the ViT cache.

        ``pixel_values`` is a whole number of ``rows_per_frame``-row frames
        (the same granularity ``_prepare_chat_context`` checks below), most
        often exactly one -- ``StreamingSession._precompute_visual`` and the
        base driver's --vit-cache loop both call this per frame, causally
        (batch=1), so a frame embedding never leaks a future one and stays
        fixed once cached (the prerequisite for a valid LLM KV cache).
        """
        if self.loader.grid is None:
            raise ValueError(
                "extract_feature needs a video's frames loaded first: "
                "FrameLoader.grid is None")
        rows = self.loader.rows_per_frame
        if pixel_values.shape[0] % rows:
            raise ValueError("pixel rows %d are not a whole number of %d-row frames"
                             % (pixel_values.shape[0], rows))
        n_frames = pixel_values.shape[0] // rows
        core = self.model.model
        grid_thw = torch.tensor([[1, self.loader.grid[0], self.loader.grid[1]]] * n_frames,
                                device=self.device)
        pv = pixel_values.to(self.device).type(core.visual.dtype)
        embeds_tuple, deepstack = core.get_image_features(pv, grid_thw)
        tpf = self.loader.tokens_per_frame
        packed = [
            qwen3vl_kv.pack_visual_features(
                embeds_tuple[i], [d[i * tpf:(i + 1) * tpf] for d in deepstack])
            for i in range(n_frames)
        ]
        return torch.cat(packed, dim=0)

    # -- prompt ---------------------------------------------------------- #

    def _prepare_chat_context(self, request, purpose="answer"):
        num_patches_list = request.num_patches_list
        pixel_values = request.pixel_values
        visual_features = request.visual_features
        rows = self.loader.rows_per_frame
        if request.self_check:
            pixel_values = torch.cat((pixel_values, pixel_values[-rows:]), dim=0)
            num_patches_list.append(num_patches_list[-1])
            if visual_features is not None:
                visual_features = torch.cat(
                    (visual_features, visual_features[-1:]), dim=0)
        if pixel_values.shape[0] % rows:
            raise ValueError("pixel rows %d are not a whole number of %d-row frames"
                             % (pixel_values.shape[0], rows))
        n_frames = pixel_values.shape[0] // rows
        if n_frames != len(num_patches_list):
            raise ValueError("%d frames of pixels but num_patches_list has %d entries"
                             % (n_frames, len(num_patches_list)))
        if visual_features is not None and visual_features.shape[0] != n_frames:
            raise ValueError("%d frames of pixels but visual_features has %d entries"
                             % (n_frames, visual_features.shape[0]))

        prefix, full = build_texts(self.tokenizer.processor, request.history,
                                   request.question, request.check_answer,
                                   policy=self.answer_policy, purpose=purpose)
        # Both texts carry the same image markers -- the assistant turn adds no
        # frames -- so a marker/frame disagreement raises on the prefix rather
        # than surviving into scoring.
        grids = [self.loader.grid] * n_frames
        same_text = prefix == full
        prefix = expand_image_pads(prefix, grids, MERGE_SIZE)
        full = prefix if same_text else expand_image_pads(full, grids, MERGE_SIZE)

        prefix_ids = self.tokenizer(prefix).input_ids
        full_ids = prefix_ids if same_text else self.tokenizer(full).input_ids
        input_ids = torch.tensor([full_ids], device=self.device)

        start = end = None
        if request.check_answer is not None:
            start, end = locate_answer_span(self.tokenizer, prefix_ids, full_ids,
                                            request.check_answer,
                                            include_turn_end=self.answer_policy.include_turn_end)

        prepared = PreparedChatContext(
            request=request, pixel_values=pixel_values, visual_features=visual_features,
            question=request.question,
            # Normalised to a list, and never copied, exactly as
            # modeling_livestar_chat.py:739 does it -- the finalizers below
            # append to THIS object in place, so a consumer holding the
            # prepared context sees the completed turn. Gate D depends on it.
            history=([] if request.history is None else request.history),
            num_patches_list=num_patches_list, template=None, query=full,
            query_prefix=prefix, input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            answer_len=(None if start is None else end - start),
            legacy_answer_start=None, answer_start_abs=start, answer_end_abs=end)
        # Carried alongside rather than in the dataclass: image_grid_thw is a
        # Qwen concept and PreparedChatContext is shared with the InternVL path.
        prepared.image_grid_thw = torch.tensor(
            [[1, g[0], g[1]] for g in grids], device=self.device)
        prepared.answer_policy = self.answer_policy
        prepared.request_purpose = purpose
        return prepared

    # -- scoring --------------------------------------------------------- #

    def _score_answer(self, request):
        prepared = self._prepare_chat_context(request)
        start, end = prepared.answer_start_abs, prepared.answer_end_abs
        labels = torch.full_like(prepared.input_ids, -100)
        labels[:, start:end] = prepared.input_ids[:, start:end]

        if request.use_kvcache:
            legacy_kv = None
            if request.past_key_values is not None and request.past_input_ids is not None:
                a, b = request.past_input_ids[0], prepared.input_ids[0]
                mn = min(a.shape[0], b.shape[0], request.past_key_values[0][0].shape[2])
                # Vectorised on purpose, mirroring modeling_livestar_chat.py's
                # own longest-common-prefix match: one comparison regardless
                # of shared-prefix length, not a Python token loop.
                p = 0
                if mn > 0:
                    diff = (a[:mn] != b[:mn]).nonzero()
                    p = int(diff[0]) if diff.numel() else int(mn)
                p = min(p, prepared.input_ids.shape[1] - 1)
                if request.return_candidate_evidence:
                    # Ensure the reused prefix stops before the scored answer span.
                    p = min(p, prepared.answer_start_abs - 1)
                if p > 0:
                    legacy_kv = tuple((k[:, :, :p, :], v[:, :, :p, :])
                                      for k, v in request.past_key_values)
            logits, new_legacy_kv, sliced_labels = qwen3vl_kv.visual_glue_forward(
                self, prepared, prepared.visual_features, legacy_kv, labels)
            kv_out = (new_legacy_kv, prepared.input_ids)
        else:
            with qwen3vl_kv.cached_vision(self.model, prepared.visual_features):
                out = self.model(
                    input_ids=prepared.input_ids, attention_mask=prepared.attention_mask,
                    pixel_values=prepared.pixel_values.to(self.device),
                    image_grid_thw=prepared.image_grid_thw, use_cache=False)
            logits = out.logits
            sliced_labels = labels
            kv_out = None

        # Gather active answer logits before casting bf16 -> fp32 to avoid a
        # full-sequence fp32 allocation.
        shift_logits = logits[:, :-1, :]
        shift_labels = sliced_labels[:, 1:]
        keep = shift_labels[0] != -100
        sel_logits = shift_logits[0][keep].float()
        sel_labels = shift_labels[0][keep]
        if request.use_kvcache:
            if sel_labels.numel() != end - start:
                raise RuntimeError(
                    "KV prefix reached into the answer span: got %d answer "
                    "rows, expected %d (start=%d end=%d) -- the reused "
                    "prefix must stop before the scored caption"
                    % (sel_labels.numel(), end - start, start, end))
        nll = F.cross_entropy(sel_logits, sel_labels, reduction="none")

        if request.return_candidate_evidence and not request.return_token_nll:
            raise ValueError(
                "candidate evidence requires the existing token-NLL score path")
        candidate_evidence = None
        if request.return_candidate_evidence:
            # StreamingSession._score_call already guards this at the caller
            # (raises before reaching here), and the clamp above keeps the
            # reused prefix from ever reaching into the answer span, so this
            # is a defence-in-depth restatement of both invariants rather
            # than a path expected to fire -- mirrors
            # modeling_livestar_chat.py's identical guard at :928-932.
            if sel_labels.numel() != end - start:
                raise RuntimeError(
                    "verification suffix lost candidate rows: got %d of %d"
                    % (sel_labels.numel(), end - start))
            # shift_labels position q is predicted by logits position q-1.
            # keep's nonzero positions are q-indices into shift_labels/
            # shift_logits; +1 lands on the *un-shifted* logits/labels
            # position, i.e. the row that predicts the token one past it --
            # the row at the final candidate position therefore predicts the
            # optional speculative bonus token.
            label_positions = keep.nonzero(as_tuple=False).flatten() + 1
            bonus_logits = (
                logits[0, int(label_positions[-1])].float().clone()
                if label_positions.numel() else None
            )
            candidate_evidence = CandidateEvidence(
                candidate_ids=sel_labels.detach(),
                candidate_logits=sel_logits.detach(),
                bonus_logits=(
                    None if bonus_logits is None else bonus_logits.detach()),
                context_len=int(start),
                scored_input_offset=int(prepared.input_ids.shape[1] - logits.shape[1]))

        return ChatScoreResult(
            ppl=float(torch.exp(nll.mean())),
            token_ids=(sel_labels.tolist() if request.return_token_nll else None),
            token_nll=([float(x) for x in nll] if request.return_token_nll else None),
            kv=kv_out, prepared=prepared, labels=sliced_labels,
            candidate_evidence=candidate_evidence)

    def _score_chat(self, tokenizer, pixel_values, question, generation_config,
                    check_answer, history=None, return_history=False,
                    num_patches_list=None, past_key_values=None,
                    IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
                    IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False,
                    self_check=False, use_kvcache=False, visual_features=None,
                    past_input_ids=None, return_token_nll=False,
                    return_candidate_evidence=False):
        return self._score_answer(ChatRequest(
            tokenizer=tokenizer, pixel_values=pixel_values, question=question,
            generation_config=generation_config, history=history,
            return_history=return_history, num_patches_list=num_patches_list,
            check_answer=check_answer, self_check=self_check,
            visual_features=visual_features, return_token_nll=return_token_nll,
            use_kvcache=use_kvcache, past_key_values=past_key_values,
            past_input_ids=past_input_ids,
            return_candidate_evidence=return_candidate_evidence))

    # -- generation ------------------------------------------------------ #

    def _prepare_generation(self, request, purpose="answer"):
        prepared = self._prepare_chat_context(request, purpose=purpose)
        return PreparedChatGeneration(
            request=request, prepared=prepared, input_ids=prepared.input_ids,
            attention_mask=prepared.attention_mask)

    def _generation_kwargs(self, generation):
        return self.answer_policy.generation_kwargs(
            _effective_generate_kwargs(generation.request.generation_config),
            purpose=getattr(generation.prepared, "request_purpose", "answer"))

    def _prepare_planner_generation_chat(self, pixel_values, question, generation_config,
                                         history=None, num_patches_list=None,
                                         visual_features=None):
        """Native, open-thinking request; never finalized into caption history.

        The single executor must prefill/advance it via qwen3vl_kv's explicit
        request state. No model.generate() call can run across a frame yield.
        """
        request = ChatRequest(
            tokenizer=self.tokenizer, pixel_values=pixel_values, question=question,
            generation_config=dict(generation_config),
            history=copy.deepcopy(history or []), return_history=False,
            num_patches_list=list(num_patches_list), visual_features=visual_features)
        return self._prepare_generation(request, purpose="planner")

    def _generate_prepared_answer(self, generation, capture_generation_policy=False):
        if getattr(generation.prepared, "request_purpose", "answer") != "answer":
            raise ValueError("native planner generation cannot be delivered as a caption")
        if generation.consumed:
            raise RuntimeError("prepared chat generation was already consumed")
        prepared = generation.prepared
        request = generation.request
        # Capture before consuming: _capture_prepared_generation_policy needs
        # the prepared generation intact, and the two operations below --
        # capturing the policy and running the real generate() call -- use
        # the *same* _generation_kwargs(generation),
        # so the captured policy genuinely describes the call that follows
        # rather than a separately-parameterised approximation of it.
        generation_policy = None
        if capture_generation_policy:
            generation_policy = self._capture_prepared_generation_policy(generation)
        generation.consumed = True
        config = self._generation_kwargs(generation)
        with qwen3vl_kv.cached_vision(self.model, prepared.visual_features):
            output_ids = self.model.generate(
                input_ids=generation.input_ids, attention_mask=generation.attention_mask,
                pixel_values=prepared.pixel_values.to(self.device),
                image_grid_thw=prepared.image_grid_thw, **config)
        new_ids = output_ids[0][generation.input_ids.shape[1]:]
        response = self.answer_policy.decode_answer(self.tokenizer, new_ids)
        # Append in place so consumers holding ``prepared`` see the updated turn.
        prepared.history.append((prepared.question, response))
        return ChatGenerationResult(
            response=response, history=prepared.history, past_key_values=None,
            prepared=prepared, generation_policy=generation_policy,
            temporal_decode=None, temporal_verification=None,
            output_ids=new_ids.detach().unsqueeze(0))

    def _generate_answer(self, request):
        generation = self._prepare_generation(request)
        return self._generate_prepared_answer(
            generation, capture_generation_policy=request.capture_generation_policy)

    def _prepare_generation_chat(self, tokenizer, pixel_values, question,
                                 generation_config, history=None, return_history=True,
                                 num_patches_list=None, past_key_values=None,
                                 IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
                                 IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False,
                                 self_check=False, use_kvcache=False,
                                 visual_features=None, capture_generation_policy=False):
        if use_kvcache or past_key_values is not None:
            raise SystemExit(_KV_GENERATE_REFUSAL)
        request = ChatRequest(
            tokenizer=tokenizer, pixel_values=pixel_values, question=question,
            generation_config=generation_config, history=history,
            return_history=return_history, num_patches_list=num_patches_list,
            self_check=self_check, visual_features=visual_features,
            capture_generation_policy=capture_generation_policy)
        return self._prepare_generation(request)

    def _generate_prepared_chat(self, generation, capture_generation_policy=False):
        return self._generate_prepared_answer(
            generation, capture_generation_policy=capture_generation_policy)

    def _condition_generation_on_thought(self, generation, thought_ids):
        """Fresh current-evidence prefill with an explicit closed CoT prefix.

        Only the text tokens move from the earlier request. No old KV is
        attached. Finalization still commits solely newly generated caption
        tokens, and subsequent gate/re-arm use the usual empty-think policy.
        """
        if generation.consumed or generation.request.check_answer is not None:
            raise ValueError("CoT context needs an unconsumed answer generation")
        if self.answer_policy.mode != "closed_think_prefix":
            raise ValueError("CoT context requires the Thinking checkpoint")
        ids = [int(i) for i in thought_ids]
        if not ids:
            return generation
        forbidden = set(self.answer_policy.suppressed_token_ids) | set(self.answer_policy.eos_token_ids)
        if any(i in forbidden for i in ids):
            raise ValueError("structural token inside the transferred CoT body")
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        if any(i in forbidden for i in self.tokenizer(text).input_ids):
            raise ValueError("structural control spelling inside transferred CoT")
        # Reuse the already prepared current-evidence prefix. Anchor at the
        # atomic <think> token: the closed prefix's two newlines may be one
        # BPE token, so simply removing </think> would change native-open IDs.
        closed_tail = "<think>\n\n</think>\n\n"
        source = generation.prepared
        if getattr(source, "request_purpose", None) != "answer" or not source.query.endswith(closed_tail):
            raise ValueError("CoT context needs the original empty-thinking answer prefix")
        tail_ids = self.tokenizer(closed_tail).input_ids
        expected_tail = torch.tensor([tail_ids], dtype=generation.input_ids.dtype,
                                     device=generation.input_ids.device)
        if not torch.equal(generation.input_ids[:, -len(tail_ids):], expected_tail):
            raise ValueError("empty-thinking prefix token boundary changed")
        suffix_ids = (self.tokenizer("<think>\n").input_ids + ids +
                      self.tokenizer("\n</think>\n\n").input_ids)
        suffix = torch.tensor([suffix_ids], dtype=generation.input_ids.dtype,
                              device=generation.input_ids.device)
        input_ids = torch.cat([generation.input_ids[:, :-len(tail_ids)], suffix], dim=1)
        # A shallow copy retains Qwen's image grids/features and history
        # ownership, without modifying the superseded prepared context.
        prepared = copy.copy(source)
        prepared.input_ids, prepared.attention_mask = input_ids, torch.ones_like(input_ids)
        prepared.query = source.query[:-len(closed_tail)] + "<think>\n" + text + "\n</think>\n\n"
        prepared.query_prefix = prepared.query
        prepared.request_purpose = "answer"
        prepared.transferred_thought_tokens = len(ids)
        # The original prepared request is superseded, not reusable.
        generation.consumed = True
        return PreparedChatGeneration(request=generation.request, prepared=prepared,
                                      input_ids=prepared.input_ids, attention_mask=prepared.attention_mask)

    def _generate_temporal_prepared_chat(
            self, generation, *, verification_past_key_values, candidate_ids,
            accepted_len, correction_id, bonus_id, accepted_eos, context_len,
            generation_policy):
        """Continue target-exact greedy decode from a paid gate verification.

        Mirrors modeling_livestar_llm.py's InternLM2ForCausalLM.temporal_greedy_search
        (the reference this backend must reproduce the *behaviour* of, not the
        code of -- InternLM2's version calls itself directly with a legacy
        tuple past_key_values and hand-computed 1-D position_ids; Qwen3VL
        needs a DynamicCache bridge and 3-axis mRoPE position_ids instead, so
        the mechanics live in qwen3vl_kv.py). The verification cache is
        cropped to ``context + accepted``; a target correction (mismatch) or
        target bonus (all accepted) is committed, advanced with one
        absolute-position q_len=1 forward, and ordinary greedy continuation
        resumes from there. Rejected draft KV is never reused.
        """
        if generation_policy is None:
            raise ValueError("temporal decode needs the prepared vanilla policy")
        if generation.input_ids.shape[1] != int(context_len):
            raise ValueError(
                "temporal speak context length %d does not match verification %d"
                % (generation.input_ids.shape[1], context_len))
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

        if generation.consumed:
            raise RuntimeError("prepared chat generation was already consumed")
        generation.consumed = True
        prepared = generation.prepared
        context_attention_mask = generation.attention_mask
        if context_attention_mask.shape != (1, int(context_len)):
            raise ValueError(
                "context attention mask shape %s does not match context_len %d"
                % (tuple(context_attention_mask.shape), context_len))
        device = context_attention_mask.device

        candidates = torch.as_tensor(
            candidate_ids, dtype=torch.long, device=device).flatten()
        accepted = int(accepted_len)
        if accepted < 0 or accepted > int(candidates.numel()):
            raise ValueError(
                "accepted_len %d is outside candidate length %d"
                % (accepted, int(candidates.numel())))
        shadow = torch.as_tensor(
            generation_policy.generation_shadow_ids, dtype=torch.long,
            device=device).reshape(1, -1)
        shadow_len = int(shadow.shape[1])
        accepted_ids = candidates[:accepted].reshape(1, -1)
        sequences = torch.cat([shadow, accepted_ids], dim=1)
        keep_len = int(context_len) + accepted
        past = qwen3vl_kv.crop_legacy_kv(verification_past_key_values, keep_len)
        eos = {int(value) for value in eos_token_ids}
        max_tokens = int(max_new_tokens)
        logits_processor = generation_policy.logits_processor
        stopping_criteria = generation_policy.stopping_criteria

        def _finish(*, correction_tokens=0, bonus_tokens=0, continuation_tokens=0,
                    target_forward_steps=0, stopped_by_eos, stopped_by_max,
                    past_key_values, continuation_margins=(),
                    min_continuation_margin=None, min_continuation_margin_pos=None):
            temporal = TemporalDecodeResult(
                sequences=sequences, past_key_values=past_key_values,
                accepted_tokens=accepted, correction_tokens=correction_tokens,
                bonus_tokens=bonus_tokens, continuation_tokens=continuation_tokens,
                target_forward_steps=target_forward_steps,
                stopped_by_eos=stopped_by_eos, stopped_by_max_length=stopped_by_max,
                continuation_margins=tuple(continuation_margins),
                min_continuation_margin=min_continuation_margin,
                min_continuation_margin_pos=min_continuation_margin_pos)
            response_ids = temporal.sequences[0, shadow_len:]
            response = self.answer_policy.decode_answer(self.tokenizer, response_ids)
            prepared.history.append((prepared.question, response))
            return ChatGenerationResult(
                response=response, history=prepared.history,
                past_key_values=temporal.past_key_values, prepared=prepared,
                generation_policy=generation_policy, temporal_decode=temporal,
                temporal_verification=None,
                output_ids=response_ids.detach().unsqueeze(0))

        stopped_by_eos = bool(accepted_eos)
        stopped_by_max = accepted >= max_tokens
        if stopped_by_eos or stopped_by_max:
            return _finish(stopped_by_eos=stopped_by_eos,
                           stopped_by_max=stopped_by_max, past_key_values=past)

        mismatch = accepted < int(candidates.numel())
        seed_id = correction_id if mismatch else bonus_id
        if seed_id is None:
            raise ValueError(
                "temporal verification needs a correction or bonus target token")
        correction_tokens = int(mismatch)
        bonus_tokens = int(not mismatch)
        seed = torch.tensor([[int(seed_id)]], dtype=torch.long, device=device)
        sequences = torch.cat([sequences, seed], dim=1)
        committed = accepted + 1
        criteria_stop = bool(stopping_criteria(sequences, None))
        stopped_by_eos = int(seed_id) in eos
        stopped_by_max = committed >= max_tokens or criteria_stop
        if stopped_by_eos or stopped_by_max:
            return _finish(correction_tokens=correction_tokens,
                           bonus_tokens=bonus_tokens, stopped_by_eos=stopped_by_eos,
                           stopped_by_max=stopped_by_max, past_key_values=past)

        mask_suffix = torch.ones(
            (1, committed), dtype=context_attention_mask.dtype, device=device)
        attention_mask = torch.cat([context_attention_mask, mask_suffix], dim=1)
        base_position = qwen3vl_kv.prompt_tail_position(
            self, prepared, generation.input_ids, context_attention_mask)

        def _position_for(step_index):
            return base_position + (1 + step_index)

        logits, past = qwen3vl_kv.temporal_advance(
            self, seed, past, attention_mask, _position_for(accepted))
        forward_steps = 1

        continuation_tokens = 0
        continuation_margins = []
        step_index = accepted + 1
        while True:
            scores = logits_processor(sequences, logits.clone())
            next_token = torch.argmax(scores, dim=-1).reshape(1, 1)
            top_values = torch.topk(scores, k=2, dim=-1).values
            continuation_margins.append(float(top_values[0, 0] - top_values[0, 1]))
            next_id = int(next_token[0, 0])
            sequences = torch.cat([sequences, next_token], dim=1)
            committed += 1
            continuation_tokens += 1

            criteria_stop = bool(stopping_criteria(sequences, None))
            stopped_by_eos = next_id in eos
            stopped_by_max = committed >= max_tokens or criteria_stop
            if stopped_by_eos or stopped_by_max:
                break

            mask_suffix = torch.ones(
                (1, committed), dtype=context_attention_mask.dtype, device=device)
            attention_mask = torch.cat([context_attention_mask, mask_suffix], dim=1)
            logits, past = qwen3vl_kv.temporal_advance(
                self, next_token, past, attention_mask, _position_for(step_index))
            forward_steps += 1
            step_index += 1

        min_continuation_margin = (
            min(continuation_margins) if continuation_margins else None)
        min_continuation_margin_pos = (
            continuation_margins.index(min_continuation_margin)
            if min_continuation_margin is not None else None)
        return _finish(
            correction_tokens=correction_tokens, bonus_tokens=bonus_tokens,
            continuation_tokens=continuation_tokens,
            target_forward_steps=forward_steps, stopped_by_eos=stopped_by_eos,
            stopped_by_max=stopped_by_max, past_key_values=past,
            continuation_margins=continuation_margins,
            min_continuation_margin=min_continuation_margin,
            min_continuation_margin_pos=min_continuation_margin_pos)

    def _capture_prepared_generation_policy(self, generation):
        """Construct the exact vanilla greedy policy without running a model forward.

        Composes ``GenerationMixin``'s preparation steps directly (pinned to
        ``transformers==4.57.6``) using the real ``generation.input_ids`` so
        context-dependent processors such as ``RepetitionPenaltyLogitsProcessor``
        observe the exact prompt tokens seen by ``self.model.generate()``.
        """
        if generation.consumed:
            raise RuntimeError("cannot inspect a consumed prepared generation")
        model = self.model
        kwargs = self._generation_kwargs(generation)

        generation_config, model_kwargs = model._prepare_generation_config(
            None, None, input_ids=generation.input_ids,
            attention_mask=generation.attention_mask, **kwargs)
        logits_processor = LogitsProcessorList()
        stopping_criteria = StoppingCriteriaList()

        inputs_tensor, model_input_name, model_kwargs = model._prepare_model_inputs(
            None, generation_config.bos_token_id, model_kwargs)
        device = inputs_tensor.device

        kwargs_has_attention_mask = model_kwargs.get("attention_mask", None) is not None
        model._prepare_special_tokens(
            generation_config, kwargs_has_attention_mask, device=device)

        if not model.config.is_encoder_decoder and model_input_name == "inputs_embeds":
            generation_config.use_cache = True

        accepts_attention_mask = "attention_mask" in set(
            inspect.signature(model.forward).parameters.keys())
        requires_attention_mask = "encoder_outputs" not in model_kwargs
        if not kwargs_has_attention_mask and requires_attention_mask and accepts_attention_mask:
            model_kwargs["attention_mask"] = model._prepare_attention_mask_for_generation(
                inputs_tensor, generation_config, model_kwargs)

        input_ids = (
            inputs_tensor if model_input_name == "input_ids"
            else model_kwargs.pop("input_ids"))
        input_ids, model_kwargs = model._expand_inputs_for_generation(
            input_ids=input_ids, expand_size=1, is_encoder_decoder=False,
            **model_kwargs)
        input_ids_length = input_ids.shape[1]

        has_default_max_length = (
            kwargs.get("max_length") is None and generation_config.max_length is not None)
        has_default_min_length = (
            kwargs.get("min_length") is None and generation_config.min_length is not None)
        generation_config = model._prepare_generated_length(
            generation_config=generation_config,
            has_default_max_length=has_default_max_length,
            has_default_min_length=has_default_min_length,
            model_input_name=model_input_name, inputs_tensor=inputs_tensor,
            input_ids_length=input_ids_length)
        model._validate_generated_length(
            generation_config, input_ids_length, has_default_max_length)

        prepared_logits_processor = model._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_length, encoder_input_ids=inputs_tensor,
            prefix_allowed_tokens_fn=None, logits_processor=logits_processor,
            device=inputs_tensor.device, model_kwargs=model_kwargs,
            negative_prompt_ids=None, negative_prompt_attention_mask=None)
        prepared_stopping_criteria = model._get_stopping_criteria(
            generation_config=generation_config,
            stopping_criteria=stopping_criteria, tokenizer=None)

        return GenerationPolicyCapture(
            generation_config=generation_config,
            logits_processor=prepared_logits_processor,
            stopping_criteria=prepared_stopping_criteria,
            input_ids_seq_length=input_ids_length,
            generation_shadow_ids=input_ids.detach().clone(),
            shadow_routing="input_ids")

    def _verify_prepared_candidate(self, generation, candidate_ids):
        """Teacher-force ``candidate_ids`` on the prepared prompt via ``visual_glue_forward``.

        Returns ``(CandidateEvidence, legacy_kv)`` over ``[prompt + candidate]``
        without consuming ``generation``.
        """
        if generation.consumed:
            raise RuntimeError("prepared chat generation was already consumed")
        prepared = generation.prepared
        candidate = torch.as_tensor(
            candidate_ids, dtype=generation.input_ids.dtype,
            device=generation.input_ids.device).flatten()
        if candidate.numel() == 0:
            raise ValueError("candidate verification needs a non-empty candidate")
        prompt_len = int(generation.input_ids.shape[1])
        input_ids = torch.cat(
            [generation.input_ids, candidate.reshape(1, -1)], dim=1)
        attention_mask = torch.cat(
            [
                generation.attention_mask,
                torch.ones(
                    (1, int(candidate.numel())),
                    dtype=generation.attention_mask.dtype,
                    device=generation.attention_mask.device),
            ], dim=1)
        labels = torch.full_like(input_ids, -100)
        labels[0, prompt_len:] = candidate

        # A shallow copy: visual_glue_forward only reads input_ids/
        # attention_mask/image_grid_thw (and pixel_values as a visual_features
        # fallback) off ``prepared`` -- copy.copy preserves image_grid_thw,
        # which _prepare_chat_context attaches dynamically rather than as a
        # PreparedChatContext dataclass field.
        verify_prepared = copy.copy(prepared)
        verify_prepared.input_ids = input_ids
        verify_prepared.attention_mask = attention_mask

        logits, new_legacy_kv, _sliced_labels = qwen3vl_kv.visual_glue_forward(
            self, verify_prepared, prepared.visual_features, None, labels)
        if logits.shape[1] != input_ids.shape[1]:
            raise RuntimeError(
                "candidate verification expected logits over the full "
                "sequence, got %d of %d positions"
                % (int(logits.shape[1]), int(input_ids.shape[1])))
        # Position p-1 predicts token p: candidate token i (absolute position
        # prompt_len + i) is predicted by row prompt_len - 1 + i, and the row
        # at the final candidate position predicts the optional bonus token.
        end = prompt_len - 1 + int(candidate.numel())
        candidate_logits = logits[0, prompt_len - 1:end].float().detach().clone()
        bonus_logits = logits[0, end].float().detach().clone()
        evidence = CandidateEvidence(
            candidate_ids=candidate.detach().clone(),
            candidate_logits=candidate_logits, bonus_logits=bonus_logits,
            context_len=prompt_len, scored_input_offset=0)
        return evidence, new_legacy_kv

    def _generate_chat(self, tokenizer, pixel_values, question, generation_config,
                       history=None, return_history=True, num_patches_list=None,
                       past_key_values=None, IMG_START_TOKEN='<img>',
                       IMG_END_TOKEN='</img>', IMG_CONTEXT_TOKEN='<IMG_CONTEXT>',
                       verbose=False, self_check=False, use_kvcache=False,
                       visual_features=None, capture_generation_policy=False):
        if use_kvcache or past_key_values is not None:
            raise SystemExit(_KV_GENERATE_REFUSAL)
        generation = self._prepare_generation_chat(
            tokenizer, pixel_values, question, generation_config, history=history,
            return_history=return_history, num_patches_list=num_patches_list,
            past_key_values=past_key_values, IMG_START_TOKEN=IMG_START_TOKEN,
            IMG_END_TOKEN=IMG_END_TOKEN, IMG_CONTEXT_TOKEN=IMG_CONTEXT_TOKEN,
            verbose=verbose, self_check=self_check, use_kvcache=use_kvcache,
            visual_features=visual_features,
            capture_generation_policy=capture_generation_policy)
        return self._generate_prepared_chat(
            generation, capture_generation_policy=capture_generation_policy)

    # -- the public dispatcher ------------------------------------------- #

    def chat(self, tokenizer, pixel_values, question, generation_config,
             history=None, return_history=False, num_patches_list=None,
             past_key_values=None, IMG_START_TOKEN='<img>', IMG_END_TOKEN='</img>',
             IMG_CONTEXT_TOKEN='<IMG_CONTEXT>', verbose=False, check_answer=None,
             self_check=False, eval=False, conversations=None, use_kvcache=False,
             visual_features=None, past_input_ids=None, return_token_nll=False):
        if eval:
            raise SystemExit(_STAGE1 % ("--stage ppl", "the eval_mode branch "
                                        "scores whole conversations"))
        if check_answer is not None:
            result = self._score_chat(
                tokenizer, pixel_values, question, generation_config, check_answer,
                history=history, num_patches_list=num_patches_list,
                past_key_values=past_key_values, self_check=self_check,
                use_kvcache=use_kvcache, visual_features=visual_features,
                past_input_ids=past_input_ids, return_token_nll=return_token_nll)
            if return_token_nll:
                return result.ppl, result.token_ids, result.token_nll, result.kv
            return result.ppl, result.kv
        result = self._generate_chat(
            tokenizer, pixel_values, question, generation_config, history=history,
            return_history=return_history, num_patches_list=num_patches_list,
            past_key_values=past_key_values, self_check=self_check,
            use_kvcache=use_kvcache, visual_features=visual_features)
        if return_history:
            return result.response, result.history, result.past_key_values
        return result.response


class Qwen3VLBackend(object):
    name = "qwen3vl"

    def __init__(self, chat, shim, loader, max_pixels):
        self.model = chat
        self.tokenizer = shim
        self.loader = loader
        self.max_pixels = max_pixels

    @property
    def word_start_ids(self):
        return self.tokenizer.word_start_ids

    @property
    def special_ids(self):
        return self.tokenizer.special_ids

    @property
    def tokens_per_frame(self):
        return self.loader.tokens_per_frame

    @property
    def pixel_rows_per_frame(self):
        # load_frames_concat's pixel_values are patch-granular (one row per
        # pre-merge patch, not per frame or per tile): a video at this
        # backend's max_pixels puts grid_h*grid_w rows on every frame, not 1.
        # The driver's streaming loop windows pixel_values by frame count and
        # needs this to convert; see backends/livestar.py's counterpart,
        # which is 1 because InternVL's pixel_values really is tile-granular.
        return self.loader.rows_per_frame

    def load_frames_concat(self, image_paths, root_dir, **kwargs):
        return self.loader.load_concat(image_paths, root_dir)

    def load_frames_list(self, image_paths, root_dir, **kwargs):
        return self.loader.load_list(image_paths, root_dir)

    def begin_video(self):
        self.loader.begin_video()

    def load_frame(self, path):
        return self.loader.load_frame(path)

    def run_config(self):
        return {"backend": self.name, "max_pixels": self.max_pixels,
                "tokens_per_frame": self.tokens_per_frame,
                "answer_mode": self.model.answer_policy.mode,
                "score_includes_turn_end": self.model.answer_policy.include_turn_end}


def build(model_path, device="cuda", max_pixels=262144, **kwargs):
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16).to(device).eval()
    shim = TokenizerShim(processor)
    # Same seam as backends/livestar.py's: both eval drivers pass
    # opener=_retry_open so a transient NFS OSError doesn't abort a 200-video
    # arm. Left out of the FrameLoader() call, it silently falls into
    # **kwargs and this backend loses the retry the livestar arm has.
    opener = kwargs.get("opener", Image.open)
    loader = FrameLoader(processor, max_pixels=max_pixels, opener=opener)
    return Qwen3VLBackend(Qwen3VLChatModel(model, shim, loader), shim, loader,
                          max_pixels)
