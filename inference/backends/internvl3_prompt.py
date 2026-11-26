"""Prompt text, image-marker expansion and answer-span location for InternVL3.

The HF path (``inference/backends/internvl3.py``) runs InternVL3-9B inside
LiveStar's own ``InternVLChatModel``, so the prompt this module builds is the
one ``modeling_livestar_chat.py`` builds: ``conversation.py``'s ``internvl2_5``
template, every ``<image>`` marker rewritten to ``<img>`` +
``<IMG_CONTEXT>`` * 256 + ``</img>``, tokenized with the BOS the InternLM3
sentencepiece adds.

Three measured facts decide the shape of this file; none of them is assumed.

  * **``<image>`` is not an added token.** ``tokenizer("<image>")`` gives three
    ordinary pieces (``<``, ``image``, ``>``), and in context the sentencepiece
    merges them with their neighbours, so that id triple appears **zero** times
    in a real prompt's id stream. vLLM's InternVL prompt update targets exactly
    that triple, so its token-space match fails and it falls back to
    decode -> string replace -> ``encode(add_special_tokens=False)``. Expanding
    with a plain string replace here reproduces that fallback token for token,
    which is what the engine's ``expected_ids`` has to equal. Sending an
    unexpanded marker and trusting a token-space replacement -- what the Qwen
    backend does with its single ``<|image_pad|>`` id -- would be wrong here.

  * **LiveStar's hardcoded ``+4 / -1`` span is offset-free once the generation
    prefix carries the assistant opener.** ``modeling_livestar_chat.py`` takes
    ``answer_start = len(prefix_ids) + 4`` and ``answer_end = len(full_ids) - 1``
    against a prefix that stops after the user turn. The 4 tokens are
    ``<|im_start|>``, ``assi``, ``stant``, ``\\n``; the dropped last token is the
    newline of the ``<|im_end|>\\n`` separator. Appending the opener to the
    prefix turns the span into ``[len(prefix_ids), len(full_ids) - 1)`` with no
    magic numbers, and the span keeps the turn end -- the same convention as
    Qwen Instruct's.

  * **The added tokens sit above ``vocab_size``** (128133..128141 against
    ``vocab_size`` 128133) but ``all_special_ids`` already covers them, so the
    union below is belt-and-braces rather than a correction. Word starts come
    from the sentencepiece U+2581 prefix, matching ``internvl3.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from types import SimpleNamespace

IMAGE_MARKER = "<image>"
IMG_START = "<img>"
IMG_END = "</img>"
IMG_CONTEXT = "<IMG_CONTEXT>"
TURN_START = "<|im_start|>"
TURN_END = "<|im_end|>"
#: What ``get_prompt()`` leaves off: the template only emits a role opener for a
#: message that exists, and the scored/generated turn does not exist yet.
ASSISTANT_OPEN = TURN_START + "assistant\n"
#: sentencepiece's word-start marker -- InternVL3-9B's InternLM3 tokenizer
#: (measured: 60163 of its 128142 tokens carry it).
SPIECE_UNDERLINE = "▁"
#: GPT-2 byte-level BPE's word-start marker -- InternVL3.5-8B swaps the InternLM2
#: LLM for Qwen3-8B, so its tokenizer is a Qwen2Tokenizer and word starts are
#: spelled this way instead (measured: 53021 of its 151678 tokens). Nothing else
#: about the prompt moves: both checkpoints declare template ``internvl2_5``, and
#: the two conversation.py definitions of it are byte-identical.
BPE_SPACE = "Ġ"
#: Which marker each backbone's tokenizer uses. Picking the wrong one yields an
#: empty ``word_start_ids`` and a gate whose locate step silently stops backing
#: off to word boundaries, so ``TokenizerShim`` refuses a marker that matches
#: nothing rather than returning the empty set.
WORD_START_PREFIXES = {"internvl3": SPIECE_UNDERLINE, "internvl35": BPE_SPACE,
                       # LiveStar-8B's LLM is InternLM2.5-7B: sentencepiece again.
                       "livestar_vllm": SPIECE_UNDERLINE}
#: Visual tokens per 448x448 tile after pixel_shuffle(0.5), kept local so this
#: module imports without torch.
NATIVE_TOKENS_PER_FRAME = 256
#: LiveStar's own conversation template name, from the checkpoint's config.
CONV_TEMPLATE = "internvl2_5"

_INFERENCE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_conversation():
    """``inference/conversation.py`` by path, not by sys.path.

    ``modeling_livestar_chat.py`` reaches it with a package-relative import
    because it is an HF remote-code snapshot; ``backends/`` is a plain package
    whose parent is not one, so neither a relative import nor a bare
    ``import conversation`` is reliable from here. The module is stdlib-only,
    so loading it eagerly costs nothing.
    """
    path = os.path.join(_INFERENCE_DIR, "conversation.py")
    spec = importlib.util.spec_from_file_location("livestar_conversation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_conversation = _load_conversation()
get_conv_template = _conversation.get_conv_template


@dataclass(frozen=True)
class AnswerPolicy:
    """Template-derived protocol shared by score and every answer decoder.

    InternVL3 has one mode. There is no reasoning turn to close, so unlike the
    Qwen policy there is no ``closed_think_prefix`` branch and no thinking
    prefix to re-open; ``include_turn_end`` is always true because that is what
    LiveStar's ``-1`` end offset does.
    """

    mode: str
    include_turn_end: bool
    eos_token_ids: tuple = ()
    suppressed_token_ids: tuple = ()

    @classmethod
    def from_tokenizer(cls, tokenizer, stop_on_tokenizer_eos=False):
        template = get_conv_template(CONV_TEMPLATE)
        # The driver stops on the separator the template actually emits, which
        # is what modeling_livestar_chat.py derives too (``template.sep.strip()``).
        stop = tokenizer.convert_tokens_to_ids(template.sep.strip())
        if stop is None or stop == tokenizer.unk_token_id:
            raise ValueError("conversation separator is not a token: %r" % template.sep)
        eos = (int(stop),)
        # LiveStar-8B's InternLM2 tokenizer hardcodes eos_token_id to the
        # sentencepiece EOS (</s>, 2) whatever the config says, and vLLM always
        # stops on the tokenizer's EOS. Declaring it keeps the policy equal to
        # what the service does; HF chat() would decode past a </s>, which a
        # caption does not emit in practice.
        extra = getattr(tokenizer, "eos_token_id", None) if stop_on_tokenizer_eos else None
        if extra is not None and int(extra) != eos[0]:
            eos += (int(extra),)
        structural = structural_ids(tokenizer)
        return cls("internvl_chat", True, eos, tuple(sorted(structural - set(eos))))

    def decode_answer(self, shim, ids):
        values = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        for i, token in enumerate(values):
            if token in self.suppressed_token_ids:
                raise ValueError("structural token in visible answer: %s" % token)
            if token in self.eos_token_ids and i != len(values) - 1:
                raise ValueError("tokens after answer EOS")
        text = shim.decode(values, skip_special_tokens=True).strip()
        if not text:
            raise ValueError("empty visible answer")
        validate_caption(shim.tokenizer, text)
        return text


def structural_ids(tokenizer):
    """Every id the caption must never contain, however it was spelled."""
    return set(tokenizer.all_special_ids) | set(
        range(tokenizer.vocab_size, len(tokenizer)))


class TokenizerShim(object):
    """The checkpoint's tokenizer wearing the two attributes the gate expects.

    Mirrors ``internvl3.InternVL3Backend``: word starts are a vocabulary prefix,
    and the special set is ``all_special_ids`` (which, unlike the InternLM2
    path's ``set(range(vocab_size))`` idiom, already reaches the added tokens
    that live above ``vocab_size``).

    ``word_start_prefix`` is the one thing the InternVL3.5-8B checkpoint moves:
    its LLM is Qwen3-8B, so word starts are ``Ġ`` rather than ``▁``. It is
    passed in per backbone rather than sniffed, and a prefix that matches no
    token at all is refused here -- an empty word-start set does not raise
    anywhere downstream, it just quietly stops the gate's locate step from
    backing off to a word boundary.
    """

    def __init__(self, tokenizer, word_start_prefix=SPIECE_UNDERLINE, stop_on_tokenizer_eos=False):
        self.tokenizer = tokenizer
        self.word_start_prefix = word_start_prefix
        self.answer_policy = AnswerPolicy.from_tokenizer(
            tokenizer, stop_on_tokenizer_eos=stop_on_tokenizer_eos)
        if not any(token.startswith(word_start_prefix)
                   for token in tokenizer.get_vocab()):
            raise ValueError(
                "no token in this tokenizer starts with %r; the backbone and the "
                "word-start marker disagree, and the gate would locate against an "
                "empty word-start set" % (word_start_prefix,))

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
        return {i for token, i in self.tokenizer.get_vocab().items()
                if token.startswith(self.word_start_prefix)}

    @property
    def special_ids(self):
        return structural_ids(self.tokenizer)


def build_texts(history, question, check_answer):
    """Return ``(generation_prefix, full)``.

    ``generation_prefix`` ends at the assistant opener, so it is a strict token
    prefix of ``full`` and the answer span needs no offsets. ``full`` is that
    prefix plus the scored caption and the template's separator. What those
    delimiters are is the template's business, not this file's.
    """
    template = get_conv_template(CONV_TEMPLATE)
    for old_question, old_answer in (history or []):
        validate_text_markers(old_answer)
        template.append_message(template.roles[0], old_question)
        template.append_message(template.roles[1], old_answer)
    template.append_message(template.roles[0], question)
    prefix = template.get_prompt() + ASSISTANT_OPEN
    if check_answer is None:
        return prefix, prefix
    validate_text_markers(check_answer)
    template.append_message(template.roles[1], check_answer)
    return prefix, template.get_prompt()


def validate_text_markers(text):
    """A caption carrying an image marker would grow the expansion silently."""
    if text and IMAGE_MARKER in text:
        raise ValueError("image marker inside a caption: %r" % text)


def validate_caption(tokenizer, text):
    """Reject role/vision controls before the template can strip them."""
    ids = tokenizer(text).input_ids
    structural = structural_ids(tokenizer)
    # The BOS the tokenizer adds to any text is not the caption's own spelling.
    bos = tokenizer.bos_token_id
    if ids and bos is not None and ids[0] == bos:
        ids = ids[1:]
    if any(token in structural for token in ids):
        raise ValueError("structural token in caption")


def expand_image_markers(text, n_frames, tokens_per_frame=NATIVE_TOKENS_PER_FRAME):
    """Replace each ``<image>`` with that frame's ``<img>...</img>`` run.

    Mirrors what ``modeling_livestar_chat.py`` does to ``query`` before
    tokenizing, and -- because every frame contributes exactly one 448x448 tile
    under ``dynamic_preprocess(max_num=1)`` -- also what vLLM's InternVL
    processor produces once the service pins ``max_dynamic_patch=1`` and
    ``use_thumbnail=false``. A service left on the checkpoint's own defaults
    tiles to 9 patches instead, which this expansion would understate by 8x;
    the engine's ``expected_ids`` check is what catches that, loudly.

    ``tokens_per_frame`` is a parameter rather than a constant because
    ``--tokens-per-frame`` is InternVL3's knob, but it is not a free one: it has
    to equal what the *service* was started with, not what the caller wants.
    """
    if tokens_per_frame < 1:
        raise ValueError("tokens_per_frame must be positive; got %r" % (tokens_per_frame,))
    count = text.count(IMAGE_MARKER)
    if count != n_frames:
        raise ValueError("prompt has %d image markers but %d frames were supplied"
                         % (count, n_frames))
    block = IMG_START + IMG_CONTEXT * int(tokens_per_frame) + IMG_END
    return text.replace(IMAGE_MARKER, block)


def collapse_image_blocks(expected_ids, block_ids, marker_ids, n_frames):
    """``expected_ids`` with every expanded image block swapped for the marker's ids.

    What the LiveStar-8B engine submits. vLLM expands a marker either by matching
    its token ids or, failing that, by decoding the whole prompt, replacing the
    marker in text and re-encoding. InternLM2's slow tokenizer cannot survive
    that round trip (its ``convert_tokens_to_string`` puts a space before every
    special token and drops the first character), so on this checkpoint the
    token match has to fire: the marker is spelled exactly as vLLM's target
    (``encode("<image>", add_special_tokens=False)``) and everything else is the
    HF prompt's own ids. The server then puts each block back and computes
    ``expected_ids`` itself, with no text in between.
    """
    expected = list(expected_ids)
    block, marker = list(block_ids), list(marker_ids)
    if _count(expected, marker):
        raise ValueError("the marker's own token ids occur in the prompt text; the "
                         "server would expand an image where there is none")
    out, i, found = [], 0, 0
    while i < len(expected):
        if expected[i:i + len(block)] == block:
            out.extend(marker)
            i += len(block)
            found += 1
        else:
            out.append(expected[i])
            i += 1
    if found != n_frames:
        raise ValueError("found %d expanded image blocks for %d frames" % (found, n_frames))
    return out


def _count(ids, pattern):
    n = len(pattern)
    return sum(1 for i in range(len(ids) - n + 1) if ids[i:i + n] == pattern)


def locate_answer_span(shim, prefix_ids, full_ids, check_answer, include_turn_end=True):
    """The ``[start, end)`` slice of ``full_ids`` holding the scored caption.

    ``end`` keeps the turn-end special and drops the separator's trailing
    newline, which is what LiveStar's ``-1`` offset does. Every guard below is
    LiveStar's own, kept because the offset-free construction makes them cheap:
    the prefix must be a token prefix, and the span must decode back.
    """
    if not (check_answer or "").strip():
        # An empty caption still lets the template emit <|im_end|>, so the span
        # would be one special token, which --gate-exclude-special then turns
        # into a gate scoring nothing. Reject it here instead.
        raise ValueError("check_answer is empty or whitespace-only: %r" % (check_answer,))
    if list(full_ids[:len(prefix_ids)]) != list(prefix_ids):
        raise ValueError(
            "the generation prompt is not a token prefix of the scored text; a "
            "sentencepiece merge crossed the boundary and the span would be off by one")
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
