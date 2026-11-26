"""Prompt text, image-marker expansion and answer-span location.

LiveStar locates the scored span with hardcoded +4/-1 template offsets and
checks them with a second, independent slice. There are no magic offsets here:
the span starts where the policy's complete generation prefix ends (including
the empty reasoning closure on Thinking). What is kept verbatim from
LiveStar is the guard -- the span must decode back to the caption -- plus two
more that the offset-free construction makes cheap.
"""

from dataclasses import dataclass
from types import SimpleNamespace

from .qwen3vl_frames import MERGE_SIZE, tokens_for_grid

IMAGE_MARKER = "<image>"
IMAGE_PAD = "<|image_pad|>"
_PLACEHOLDER = "<|qwen3vl_pad_slot|>"
TURN_END = "<|im_end|>"
THINK_START = "<think>"
THINK_END = "</think>"


def think_token_ids(tokenizer):
    """Single-token ``<think>`` / ``</think>`` ids when the tokenizer has them.

    Qwen3-VL puts these above ``vocab_size``; Qwen3.5 keeps them inside the
    padded vocab and marks them ``special: false``, so neither
    ``all_special_ids`` nor the added-token range is enough by itself.
    """
    ids = set()
    unk = getattr(tokenizer, "unk_token_id", None)
    for token in (THINK_START, THINK_END):
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is None or (unk is not None and tid == unk and token != getattr(tokenizer, "unk_token", None)):
            continue
        if tokenizer.convert_ids_to_tokens(tid) != token:
            continue
        ids.add(int(tid))
    return ids


def structural_token_ids(tokenizer):
    return (set(tokenizer.all_special_ids)
            | set(range(tokenizer.vocab_size, len(tokenizer)))
            | think_token_ids(tokenizer))


@dataclass(frozen=True)
class AnswerPolicy:
    """Template-derived protocol, shared by score and every answer decoder.

    Instruct retains its historical EOS-inclusive score. Thinking uses the
    template's empty, closed reasoning turn and scores visible caption only.
    Native thinking is available solely through an explicit planner request.
    ``thinking_allowed`` is independent of whether the template emits
    thinking markers: Qwen3.5 non-thinking still has an official empty
    ``<think>`` prefix.
    """

    mode: str
    include_turn_end: bool
    eos_token_ids: tuple = ()
    suppressed_token_ids: tuple = ()
    thinking_allowed: bool = False
    template_has_thinking: bool = False
    enable_thinking: object = None

    @classmethod
    def from_processor(cls, processor, enable_thinking=None):
        kwargs = dict(tokenize=False, add_generation_prompt=True)
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        prefix = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": "Describe."}]}],
            **kwargs)
        tokenizer = processor.tokenizer
        eos = tuple(tokenizer.convert_tokens_to_ids(t) for t in (TURN_END, "<|endoftext|>"))
        # <think> and </think> are added tokens but are NOT in all_special_ids
        # in the released tokenizer. Include the added-token range explicitly,
        # and the think ids themselves when they sit inside vocab_size.
        suppressed = tuple(sorted(structural_token_ids(tokenizer) - set(eos)))
        if prefix.endswith("assistant\n"):
            # Freeze Instruct EOS for vLLM stop/suppress. HF Instruct still
            # drops eos_token_id in qwen3vl.py, so filling these fields does not
            # change the historical HF greedy path.
            return cls("instruct", True, eos, suppressed)
        if prefix.endswith("assistant\n<think>\n\n</think>\n\n"):
            return cls(
                "official_empty_think", False, eos, suppressed,
                thinking_allowed=False, template_has_thinking=True,
                enable_thinking=False,
            )
        if not prefix.endswith("assistant\n<think>\n"):
            raise ValueError("unsupported Qwen assistant generation prefix: %r" % prefix[-100:])
        return cls(
            "closed_think_prefix", False, eos, suppressed,
            thinking_allowed=True, template_has_thinking=True,
            enable_thinking=enable_thinking,
        )

    def generation_kwargs(self, config, purpose="answer"):
        cfg = dict(config)
        if self.mode in ("closed_think_prefix", "official_empty_think"):
            cfg["eos_token_id"] = list(self.eos_token_ids)
            if purpose == "answer":
                cfg["suppress_tokens"] = sorted(
                    set(cfg.get("suppress_tokens") or ()) | set(self.suppressed_token_ids))
        return cfg

    def decode_answer(self, shim, ids):
        if self.mode in ("closed_think_prefix", "official_empty_think"):
            values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
            for i, token in enumerate(values):
                if token in self.suppressed_token_ids:
                    raise ValueError("structural token in visible answer: %s" % token)
                if token in self.eos_token_ids and i != len(values) - 1:
                    raise ValueError("tokens after answer EOS")
        text = shim.decode(ids, skip_special_tokens=True).strip()
        if self.mode in ("closed_think_prefix", "official_empty_think") and not text:
            raise ValueError("empty visible answer")
        if self.mode in ("closed_think_prefix", "official_empty_think"):
            # A control's spelling can also be assembled from ordinary BPE
            # pieces. Retokenize before committing it to future prompt history.
            validate_caption(shim.tokenizer, text, self)
        return text


class TokenizerShim(object):
    """A Qwen tokenizer wearing the two attributes the gate expects.

    Qwen2TokenizerFast has no ``no_prefix_space_tokens``; word starts are the
    BPE marker instead. And its special ids sit *above* ``vocab_size``, so the
    ``set(range(vocab_size))`` idiom the InternLM2 path uses would exclude
    every one of them.
    """

    WORD_START_PREFIX = "Ġ"  # GPT-2 style BPE space marker.

    def __init__(self, processor, policy=None, enable_thinking=None):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.answer_policy = policy or AnswerPolicy.from_processor(
            processor, enable_thinking=enable_thinking)

    def __getattr__(self, item):
        return getattr(self.tokenizer, item)

    def __call__(self, text, **kwargs):
        if kwargs:
            return self.tokenizer(text, **kwargs)
        return SimpleNamespace(input_ids=self.tokenizer(text).input_ids)

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def word_start_ids(self):
        return set(i for token, i in self.tokenizer.get_vocab().items()
                   if token.startswith(self.WORD_START_PREFIX))

    @property
    def special_ids(self):
        return structural_token_ids(self.tokenizer)


def _content_items(text):
    """Split LiveStar's ``...<image>...`` text into chat-template content items."""
    parts = text.split(IMAGE_MARKER)
    items = []
    for i, part in enumerate(parts):
        if part:
            items.append({"type": "text", "text": part})
        if i < len(parts) - 1:
            items.append({"type": "image"})
    return items


#: Qwen is trained with a system turn present, so running it without one is
#: off-distribution -- and that, not the extra turn, is the unfair comparison.
#: This checkpoint's chat_template.json will not supply a default (unlike
#: Qwen2/2.5-VL's, whose templates injected this same sentence), so the caller
#: has to. LiveStar's side carries its own template-supplied system message
#: (conversation.py's InternVL identity string), so neither backbone is being
#: given something the other's convention denies it; the two system texts
#: differ because the two checkpoints' conventions differ, and that asymmetry
#: is disclosed rather than papered over.
SYSTEM_PROMPT = "You are a helpful assistant."


def _chat_template_kwargs(policy):
    kwargs = {}
    if getattr(policy, "enable_thinking", None) is not None:
        kwargs["enable_thinking"] = policy.enable_thinking
    return kwargs


def build_texts(processor, history, question, check_answer, policy=None, purpose="answer"):
    """Return (prefix_text, full_text).

    prefix ends at the selected answer/planner generation prompt; full is prefix plus the
    scored caption and the turn end. The chat template -- not this file --
    decides what those delimiters are.
    """
    if purpose not in ("answer", "planner"):
        raise ValueError("unknown Qwen request purpose: %s" % purpose)
    policy = policy or AnswerPolicy.from_processor(processor)
    if purpose == "planner" and (not policy.thinking_allowed or check_answer is not None):
        raise ValueError("planner needs a native Thinking generation request")
    messages = [{"role": "system",
                 "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
    for old_question, old_answer in (history or []):
        if policy.template_has_thinking:
            validate_caption(processor.tokenizer, old_answer, policy)
        messages.append({"role": "user", "content": _content_items(old_question)})
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": old_answer}]})
    messages.append({"role": "user", "content": _content_items(question)})
    prefix = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        **_chat_template_kwargs(policy))
    if policy.mode == "closed_think_prefix" and purpose == "answer":
        if not prefix.endswith("assistant\n<think>\n"):
            raise ValueError("Thinking generation prefix changed within a request")
        prefix += "\n</think>\n\n"
    if policy.mode == "official_empty_think":
        if not prefix.endswith("assistant\n<think>\n\n</think>\n\n"):
            raise ValueError("Qwen3.5 empty-thinking generation prefix changed within a request")
    if check_answer is None:
        return prefix, prefix
    messages.append({"role": "assistant",
                     "content": [{"type": "text", "text": check_answer}]})
    full = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
        **_chat_template_kwargs(policy))
    return prefix, full


def validate_caption(tokenizer, text, policy=None):
    """Reject reasoning/role/vision controls before the template can strip them."""
    ids = tokenizer(text).input_ids
    special = structural_token_ids(tokenizer)
    if policy is not None:
        special |= set(policy.suppressed_token_ids) | set(policy.eos_token_ids)
    if any(token in special for token in ids):
        raise ValueError("structural token in caption")


def expand_image_pads(text, grids, merge_size):
    """Replace each single ``<|image_pad|>`` with that frame's token run.

    Mirrors what Qwen3VLProcessor.__call__ does internally; done here because
    the pixels are already processed and must not be re-processed.

    ``merge_size`` is not an alternate merge factor to compute with -- the
    token run always comes from ``tokens_for_grid``, which reads the module
    constant ``MERGE_SIZE``, so that the grid, the row count and the token
    count stay one quantity derived from one constant. A caller passing a
    ``merge_size`` that disagrees with ``MERGE_SIZE`` is a checkpoint mismatch
    (a future merge_size-4 model, say) and must fail loudly here rather than
    silently expand against the wrong constant.
    """
    if merge_size != MERGE_SIZE:
        raise ValueError(
            "merge_size=%r does not match this module's MERGE_SIZE=%r; the "
            "token run is computed from MERGE_SIZE, so a mismatch here means "
            "the caller and this module disagree about the checkpoint"
            % (merge_size, MERGE_SIZE))
    if text.count(IMAGE_PAD) != len(grids):
        raise ValueError("prompt has %d image markers but %d frames were supplied"
                         % (text.count(IMAGE_PAD), len(grids)))
    for grid_h, grid_w in grids:
        text = text.replace(
            IMAGE_PAD, _PLACEHOLDER * tokens_for_grid(grid_h, grid_w), 1)
    return text.replace(_PLACEHOLDER, IMAGE_PAD)


def locate_answer_span(shim, prefix_ids, full_ids, check_answer, include_turn_end=True):
    """The [start, end) slice of full_ids holding the scored caption.

    By default ``end`` keeps the turn-end special and drops the trailing
    newline (legacy Instruct). Thinking explicitly excludes the turn end.
    """
    if not (check_answer or "").strip():
        # An empty/whitespace check_answer still lets the template emit
        # <|im_end|>, so end <= start never fires and the decode-back check
        # below compares "" == "" and passes -- a one-special-token span that
        # --gate-exclude-special then turns into a zero-token span, i.e. a
        # gate scoring nothing. Reject it here instead.
        raise ValueError(
            "check_answer is empty or whitespace-only: %r" % (check_answer,))
    if list(full_ids[:len(prefix_ids)]) != list(prefix_ids):
        raise ValueError(
            "the generation prompt is not a token prefix of the scored text; a "
            "BPE merge crossed the boundary and the span would be off by one")
    start, end = len(prefix_ids), len(full_ids) - 1
    if end <= start:
        raise ValueError("empty answer span for check_answer=%r" % check_answer)
    decoded = shim.decode(full_ids[start:end], skip_special_tokens=True).strip()
    if decoded != (check_answer or "").strip():
        raise ValueError(
            "answer span does not decode back to check_answer.\n  span: %r\n"
            "  want: %r" % (decoded, check_answer))
    turn_end_id = shim.tokenizer.convert_tokens_to_ids(TURN_END)
    if full_ids[end - 1] != turn_end_id:
        raise ValueError(
            "answer span's last token is not the turn-end special: got id %r, "
            "want %s (id %r)" % (full_ids[end - 1], TURN_END, turn_end_id))
    if not include_turn_end:
        validate_caption(shim.tokenizer, check_answer)
        end -= 1
    return start, end
