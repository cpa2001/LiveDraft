"""Pure helpers for the observational speculative-decoding oracle.

Phase 0 never commits a candidate token and never mutates target KV state.  It
only asks how much of the previous caption the target would have accepted under
the *actual* greedy generation processors captured from vanilla generation.

The handwritten repetition-penalty path remains intentionally small and is
only a synthetic-test helper.  Runtime observations use
:func:`processed_greedy_prefix_oracle` with the real ``LogitsProcessorList``.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

import torch


@dataclass(frozen=True)
class PromptKey:
    """Stable trace key plus the exact fields used for prompt matching."""

    session_uid: str
    prompt_ids_digest: str
    attention_mask_digest: str
    frame_ids: Tuple[int, ...]
    num_patches: Tuple[int, ...]
    visual_feature_keys: Optional[Tuple[str, ...]]
    template_name: str

    @property
    def digest(self) -> str:
        return _json_digest(asdict(self))


@dataclass(frozen=True)
class DecodePolicyKey:
    """The effective greedy policy captured from the vanilla generate call."""

    do_sample: bool
    num_beams: int
    repetition_penalty: float
    bos_token_id: Optional[int]
    eos_token_ids: Tuple[int, ...]
    max_new_tokens: Optional[int]
    input_ids_seq_length: int
    generation_shadow_ids: Tuple[int, ...]
    logits_processor_key: str
    stopping_key: str
    processor_classes: Tuple[str, ...]
    stopping_classes: Tuple[str, ...]
    #: Declared routing for the vanilla call ("inputs_embeds" or "input_ids"),
    #: or None for legacy captures.
    shadow_routing: Optional[str] = None

    @property
    def digest(self) -> str:
        return _json_digest(asdict(self))


def _json_digest(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _tensor_digest(value: torch.Tensor) -> str:
    tensor = value.detach().contiguous().cpu()
    header = "%s:%s:" % (str(tensor.dtype), tuple(tensor.shape))
    digest = hashlib.sha256(header.encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def make_prompt_key(
    *,
    session_uid: str,
    prompt_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    frame_ids: Sequence[int],
    num_patches: Sequence[int],
    visual_feature_keys: Optional[Sequence[str]],
    template_name: str,
) -> PromptKey:
    """Build a stable trace key without treating visual placeholder IDs as frames."""

    visual = (
        None
        if visual_feature_keys is None
        else tuple(str(value) for value in visual_feature_keys)
    )
    return PromptKey(
        session_uid=str(session_uid),
        prompt_ids_digest=_tensor_digest(prompt_ids),
        attention_mask_digest=_tensor_digest(attention_mask),
        frame_ids=tuple(int(value) for value in frame_ids),
        num_patches=tuple(int(value) for value in num_patches),
        visual_feature_keys=visual,
        template_name=str(template_name),
    )


def prompt_keys_match(gate: PromptKey, speak: PromptKey) -> Tuple[bool, Dict[str, bool]]:
    """Return the exact component comparison used by Phase-1 eligibility."""

    fields = {
        "session": gate.session_uid == speak.session_uid,
        "prompt_ids": gate.prompt_ids_digest == speak.prompt_ids_digest,
        "attention_mask": (
            gate.attention_mask_digest == speak.attention_mask_digest
        ),
        "frames": gate.frame_ids == speak.frame_ids,
        "num_patches": gate.num_patches == speak.num_patches,
        "visual_features": (
            gate.visual_feature_keys is not None
            and gate.visual_feature_keys == speak.visual_feature_keys
        ),
        "template": gate.template_name == speak.template_name,
    }
    return all(fields.values()), fields


def _simple_state(value: Any) -> Any:
    """Canonicalise processor state for a stable diagnostic key."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_simple_state(item) for item in value]
    if isinstance(value, set):
        return sorted(_simple_state(item) for item in value)
    if isinstance(value, dict):
        return {
            str(key): _simple_state(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if torch.is_tensor(value):
        return {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "digest": _tensor_digest(value),
        }
    return repr(value)


def _object_descriptors(values: Iterable[Any]) -> Tuple[Tuple[str, ...], str]:
    rows = []
    classes = []
    for value in values:
        cls = value.__class__
        name = "%s.%s" % (cls.__module__, cls.__name__)
        classes.append(cls.__name__)
        rows.append({
            "class": name,
            "state": _simple_state(getattr(value, "__dict__", {})),
        })
    return tuple(classes), _json_digest(rows)


def _eos_tuple(value: Any) -> Tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, int):
        return (int(value),)
    return tuple(int(item) for item in value)


def make_decode_policy_key(capture: Any) -> DecodePolicyKey:
    """Canonicalise the effective config and processors captured by generate()."""

    config = capture.generation_config
    processor_classes, processor_key = _object_descriptors(
        capture.logits_processor
    )
    stopping_classes, stopping_key = _object_descriptors(
        capture.stopping_criteria
    )
    return DecodePolicyKey(
        do_sample=bool(getattr(config, "do_sample", False)),
        num_beams=int(getattr(config, "num_beams", 1)),
        repetition_penalty=float(
            getattr(config, "repetition_penalty", 1.0)
        ),
        bos_token_id=(
            None
            if getattr(config, "bos_token_id", None) is None
            else int(config.bos_token_id)
        ),
        eos_token_ids=_eos_tuple(getattr(config, "eos_token_id", None)),
        max_new_tokens=(
            None
            if getattr(config, "max_new_tokens", None) is None
            else int(config.max_new_tokens)
        ),
        input_ids_seq_length=int(capture.input_ids_seq_length),
        generation_shadow_ids=tuple(
            int(value)
            for value in capture.generation_shadow_ids.detach().cpu().flatten().tolist()
        ),
        logits_processor_key=processor_key,
        stopping_key=stopping_key,
        processor_classes=processor_classes,
        stopping_classes=stopping_classes,
        shadow_routing=getattr(capture, "shadow_routing", None),
    )


#: Stopping-criterion classes decode_policy_matches accepts as consistent
#: with "vanilla greedy, no early-stop surprises". MaxLengthCriteria is
#: mandatory (max_new_tokens is always requested). EosTokenCriteria is
#: structural, not semantic, variation: some GenerationMixin implementations
#: fold EOS handling into the decode loop instead of a stopping-criteria
#: object (LiveStar's hand-copied, pre-EosTokenCriteria-era InternLM2
#: generate()) while current transformers' GenerationMixin.generate()
#: (Qwen3VLForConditionalGeneration's real, mixed-in one) always appends an
#: EosTokenCriteria whenever an eos token is configured. Both are "the
#: declared vanilla greedy policy" for their own backend; only a genuinely
#: unexpected criterion (StopStringCriteria, ConfidenceCriteria from
#: assisted decoding, ...) should fail this closed.
_ALLOWED_STOPPING_CLASSES = frozenset({"MaxLengthCriteria", "EosTokenCriteria"})


def _shadow_matches_declared_routing(
    policy: DecodePolicyKey,
    bos_shadow: Tuple[int, ...],
    prompt_ids_tuple: Optional[Tuple[int, ...]],
) -> bool:
    """Verify the observed generation shadow against the backend's declared routing."""
    trivial = {(), bos_shadow}
    shadow = policy.generation_shadow_ids

    if policy.shadow_routing == "inputs_embeds":
        return shadow in trivial

    if policy.shadow_routing == "input_ids":
        if prompt_ids_tuple is not None:
            return shadow == prompt_ids_tuple
        return shadow not in trivial

    if prompt_ids_tuple is not None:
        return shadow in (*trivial, prompt_ids_tuple)
    return True


def decode_policy_matches(
    requested: Dict[str, Any], policy: DecodePolicyKey,
    prompt_ids: Optional[Union[Sequence[int], "torch.Tensor"]] = None,
) -> Tuple[bool, Dict[str, bool]]:
    """Fail closed unless the captured policy matches the declared vanilla greedy policy.

    ``prompt_ids`` may be a (1, N) tensor or a sequence of ints representing the
    prepared prompt; when supplied, it is verified directly against the shadow
    for ``input_ids``-routed backends.
    """

    repetition_penalty = float(requested.get("repetition_penalty", 1.0))
    expected_processors = (
        ("RepetitionPenaltyLogitsProcessor",)
        if repetition_penalty != 1.0
        else ()
    )
    # Check eos_token_id strictly when explicitly requested; otherwise allow the
    # model's own generation_config default.
    eos_requested = "eos_token_id" in requested
    expected_eos = _eos_tuple(requested.get("eos_token_id"))
    expected_max_new = requested.get("max_new_tokens")
    bos_shadow = (
        () if policy.bos_token_id is None else (policy.bos_token_id,)
    )
    prompt_ids_tuple = None
    if prompt_ids is not None:
        if torch.is_tensor(prompt_ids):
            prompt_ids_tuple = tuple(
                int(value)
                for value in prompt_ids.detach().cpu().flatten().tolist()
            )
        else:
            prompt_ids_tuple = tuple(int(value) for value in prompt_ids)
    fields = {
        "greedy": (
            not policy.do_sample
            and policy.num_beams == 1
            and not bool(requested.get("do_sample", False))
            and int(requested.get("num_beams", 1)) == 1
        ),
        "repetition_penalty": (
            policy.repetition_penalty == repetition_penalty
        ),
        "eos": (
            policy.eos_token_ids == expected_eos if eos_requested else True
        ),
        "max_new_tokens": (
            policy.max_new_tokens
            == (None if expected_max_new is None else int(expected_max_new))
        ),
        # Verify generation_shadow_ids matches the backend's declared routing
        # (trivial placeholder for inputs_embeds; full prompt for input_ids).
        "generation_shadow": (
            policy.input_ids_seq_length == len(policy.generation_shadow_ids)
            and _shadow_matches_declared_routing(
                policy, bos_shadow, prompt_ids_tuple
            )
        ),
        "processors": policy.processor_classes == expected_processors,
        "stopping": (
            "MaxLengthCriteria" in policy.stopping_classes
            and set(policy.stopping_classes) <= _ALLOWED_STOPPING_CLASSES
        ),
    }
    return all(fields.values()), fields


def _apply_repetition_penalty(
    scores: torch.Tensor, previous_ids: torch.Tensor, penalty: float
) -> torch.Tensor:
    """Mirror HF's repetition processor for synthetic CPU tests only."""

    if penalty <= 0:
        raise ValueError("repetition_penalty must be strictly positive")
    if penalty == 1.0 or previous_ids.numel() == 0:
        return scores

    out = scores.clone()
    ids = previous_ids.to(device=out.device, dtype=torch.long).unsqueeze(0)
    gathered = torch.gather(out.unsqueeze(0), 1, ids)
    gathered = torch.where(
        gathered < 0, gathered * penalty, gathered / penalty
    )
    out.unsqueeze(0).scatter_(1, ids, gathered)
    return out


def greedy_prefix_oracle(
    candidate_ids: Union[Sequence[int], torch.Tensor],
    candidate_logits: torch.Tensor,
    repetition_penalty: float = 1.0,
    eos_token_ids: Iterable[int] = (),
) -> dict:
    """Synthetic-only longest-prefix oracle with a handwritten processor."""

    ids = torch.as_tensor(
        candidate_ids, dtype=torch.long, device=candidate_logits.device
    ).flatten()
    if candidate_logits.ndim != 2:
        raise ValueError("candidate_logits must have shape [tokens, vocab]")
    if candidate_logits.shape[0] != ids.numel():
        raise ValueError("candidate IDs and logits must have the same length")

    eos = {int(x) for x in eos_token_ids}
    accepted = 0
    rejected_at = None
    rejection_target = None
    rejection_margin = None
    accepted_eos = False

    for i in range(ids.numel()):
        scores = _apply_repetition_penalty(
            candidate_logits[i], ids[:i], float(repetition_penalty)
        )
        top = torch.topk(scores, k=min(2, scores.numel()))
        target_id = int(top.indices[0])
        candidate_id = int(ids[i])
        if candidate_id != target_id:
            rejected_at = i
            rejection_target = target_id
            if top.values.numel() == 2:
                rejection_margin = float(top.values[0] - top.values[1])
            break
        accepted += 1
        if candidate_id in eos:
            accepted_eos = True
            break

    return {
        "candidate_tokens": int(ids.numel()),
        "accepted_tokens": int(accepted),
        "accepted_fraction": (
            float(accepted) / ids.numel() if ids.numel() else 0.0
        ),
        "rejected_at": rejected_at,
        "rejection_target_id": rejection_target,
        "rejection_margin": rejection_margin,
        "all_accepted": bool(accepted == ids.numel()),
        "accepted_eos": accepted_eos,
    }


def processed_greedy_prefix_oracle(
    candidate_ids: Union[Sequence[int], torch.Tensor],
    candidate_logits: torch.Tensor,
    logits_processor: Any,
    eos_token_ids: Iterable[int] = (),
    bonus_logits: Optional[torch.Tensor] = None,
    initial_input_ids: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Apply the actual generation processors and observe a target-exact prefix.

    Processor calls remain on-device.  Only compact top-1 IDs and margins are
    copied to the host once all candidate positions have been processed.
    Teacher-forced decisions after the first mismatch are computed only to
    avoid per-token synchronisation and are discarded before returning.
    """

    ids = torch.as_tensor(
        candidate_ids, dtype=torch.long, device=candidate_logits.device
    ).flatten()
    if candidate_logits.ndim != 2:
        raise ValueError("candidate_logits must have shape [tokens, vocab]")
    if candidate_logits.shape[0] != ids.numel():
        raise ValueError("candidate IDs and logits must have the same length")
    if candidate_logits.shape[1] < 2 and ids.numel():
        raise ValueError("candidate logits need at least two vocabulary entries")

    top_ids = []
    margins = []
    if initial_input_ids is None:
        initial = ids[:0]
    else:
        initial = torch.as_tensor(
            initial_input_ids, dtype=torch.long, device=ids.device
        ).flatten()
    for i in range(ids.numel()):
        shadow = torch.cat([initial, ids[:i]]).unsqueeze(0)
        scores = logits_processor(
            shadow, candidate_logits[i:i + 1].clone()
        )
        # Vanilla ``greedy_search`` commits ``torch.argmax``.  ``topk`` has a
        # different tie-breaking order on CUDA, so it may only provide the
        # top-1/top-2 values used for the diagnostic margin.
        target_id = torch.argmax(scores, dim=-1)[0]
        top = torch.topk(scores, k=2, dim=-1)
        top_ids.append(target_id)
        margins.append(top.values[0, 0] - top.values[0, 1])

    if top_ids:
        compact = torch.stack(
            [torch.stack(top_ids), torch.stack(margins)], dim=0
        ).detach().cpu()
        target_ids = [int(value) for value in compact[0].tolist()]
        target_margins = [float(value) for value in compact[1].tolist()]
        candidate_host = [int(value) for value in ids.detach().cpu().tolist()]
    else:
        target_ids = []
        target_margins = []
        candidate_host = []

    eos = {int(value) for value in eos_token_ids}
    accepted = 0
    accepted_eos = False
    rejected_at = None
    for i, (candidate_id, target_id) in enumerate(
        zip(candidate_host, target_ids)
    ):
        if candidate_id != target_id:
            rejected_at = i
            break
        accepted += 1
        if candidate_id in eos:
            accepted_eos = True
            break

    valid_decisions = accepted + (1 if rejected_at is not None else 0)
    processed_target_ids = target_ids[:valid_decisions]
    accepted_margins = target_margins[:accepted]
    min_margin = min(accepted_margins) if accepted_margins else None
    min_margin_pos = (
        accepted_margins.index(min_margin) if min_margin is not None else None
    )

    bonus_id = None
    bonus_margin = None
    all_accepted = accepted == len(candidate_host)
    if (
        all_accepted
        and not accepted_eos
        and bonus_logits is not None
        and bonus_logits.numel() >= 2
    ):
        scores = logits_processor(
            torch.cat([initial, ids]).unsqueeze(0),
            bonus_logits.reshape(1, -1).clone(),
        )
        top = torch.topk(scores, k=2, dim=-1)
        compact_bonus = torch.stack(
            [torch.argmax(scores, dim=-1)[0],
             top.values[0, 0] - top.values[0, 1]]
        ).detach().cpu()
        bonus_id = int(compact_bonus[0])
        bonus_margin = float(compact_bonus[1])

    return {
        "candidate_token_ids": candidate_host,
        "candidate_tokens": len(candidate_host),
        "processed_target_ids": processed_target_ids,
        "target_match_prefix": int(accepted),
        "target_match_fraction": (
            float(accepted) / len(candidate_host) if candidate_host else 0.0
        ),
        "all_accepted": bool(all_accepted),
        "first_token_rejected": rejected_at == 0,
        "accepted_eos": bool(accepted_eos),
        "min_accepted_margin": min_margin,
        "min_accepted_margin_pos": min_margin_pos,
        "rejected_at": rejected_at,
        "rejection_target_id": (
            None if rejected_at is None else target_ids[rejected_at]
        ),
        "reject_top1_margin": (
            None if rejected_at is None else target_margins[rejected_at]
        ),
        "bonus_target_id": bonus_id,
        "bonus_margin": bonus_margin,
    }


__all__ = [
    "DecodePolicyKey",
    "PromptKey",
    "decode_policy_matches",
    "greedy_prefix_oracle",
    "make_decode_policy_key",
    "make_prompt_key",
    "processed_greedy_prefix_oracle",
    "prompt_keys_match",
]
