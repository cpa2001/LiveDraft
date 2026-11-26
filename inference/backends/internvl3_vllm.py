"""InternVL3-9B requests over a resident vLLM HTTP service.

The arrival adapter owns streaming state. This module prepares CPU prompts and
calls the LiveStar endpoint plugin; it does not construct a local LLM. It is a
sibling of ``qwen3vl_vllm.py``, not a subclass of it. The two keep separate
model semantics and provenance while sharing only the model-neutral HTTP
request mechanics in ``vllm_http.MultimodalRequestMixin``. ``backends/`` keeps
its rule that importing one backend is not a side effect of importing another
(``qwen3vl_frames`` needs ``qwen2_vl`` symbols that the 4.37.2 pin does not
have).

**What this backbone does differently, and why each difference is load-bearing.**

  * *Every frame is one 448x448 tile.* ``dynamic_preprocess(max_num=1)`` on the
    HF side leaves 256 tokens per frame after ``pixel_shuffle(0.5)``, which is
    the 32x32 patch grid halved in each dimension. The grid is therefore a
    constant ``(32, 32)``, and the arrival adapter's backbone-agnostic
    ``grid_h * grid_w // 4`` lands on 256 without a special case.

  * *The service must be pinned to that tiling.* The checkpoint's own config
    says ``max_dynamic_patch=12, use_thumbnail=true``; left alone, vLLM tiles an
    OmniStar frame to **9** patches -- 2304 tokens per frame, 9x the intended
    cost, and a 10-frame window that does not fit any sane context. ``_apply_info``
    refuses such a service at connect time rather than letting the first
    ``expected_ids`` mismatch report it a thousand frames later.

  * *There is no HF processor and no chat template to compare.* The plugin's
    ``chat_template_sha256`` is computed through ``AutoProcessor``, which this
    checkpoint does not have, so the server reports ``None``. The prompt
    contract lives in ``conversation.py``'s ``internvl2_5`` template instead;
    this module fingerprints that and records it, and does not pretend the
    server confirmed it. What *is* confirmed end to end is stronger: every
    request asserts vLLM's own ``prompt_token_ids`` equal the ids this module
    predicted, image expansion included.
"""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import threading
import time

import backends.vllm_http

from .internvl3_prompt import (
    ASSISTANT_OPEN, CONV_TEMPLATE, IMAGE_MARKER, IMG_CONTEXT, IMG_END, IMG_START,
    NATIVE_TOKENS_PER_FRAME, WORD_START_PREFIXES, TokenizerShim, build_texts,
    collapse_image_blocks, expand_image_markers, get_conv_template, locate_answer_span,
)
from .vllm_http import (
    CONNECT_HINT, EngineCache, ExperimentLock, MultimodalRequestMixin,
    SamplingParams, VLLMHttpClient,
)

#: 448 / 14 = 32 patches a side; pixel_shuffle(0.5) merges 2x2 of them.
PATCH_GRID = (32, 32)
MERGE_FACTOR = 4
#: Context tokens per frame for each checkpoint family. LiveStar-8B is the one that
#: departs from the patch grid: ToMe merges the 256 down to the 16 it was SFT'd with,
#: inside the service's model class (integrations/vllm_livestar_model), not here.
NATIVE_TOKENS = {"internvl3": NATIVE_TOKENS_PER_FRAME, "internvl35": NATIVE_TOKENS_PER_FRAME,
                 "livestar_vllm": 16}

GREEDY_CAPTION_SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "repetition_penalty": 1.05,
    "presence_penalty": 0.0,
    "seed": None,
}


def caption_sampling_for(name, seed=0):
    """Only greedy. ``qwen3`` is a Qwen sampling profile, not a shared default."""
    name = "greedy" if name in (None, "", "greedy") else str(name)
    if name == "greedy":
        return dict(GREEDY_CAPTION_SAMPLING)
    raise ValueError("unknown InternVL3 caption sampling: " + str(name))


def tokens_for_grid(grid_h, grid_w):
    return int(grid_h) * int(grid_w) // MERGE_FACTOR


@dataclass(frozen=True)
class ImageFrame:
    image: object
    key: str
    grid: tuple
    path: str = None
    #: Context tokens this frame costs. The arrival session reads it before falling
    #: back to the grid, which only knows the unmerged 256.
    tokens: int = None


def describe_expansion_mismatch(shim, prompt, got):
    """Why the server's prompt ids differ from the ones this module predicted.

    The guard that raises this fires mid-campaign, after a model load and a
    queue of shards, and "differs from the HF protocol" alone leaves nothing to
    debug with. Report the first divergent index and a decoded window either
    side of it, which is enough to tell a tiling disagreement (the counts move
    by a multiple of the frame cost) from a tokenizer one (a short local edit).
    """
    want = list(prompt.expected_ids)
    got = list(got)
    index = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b),
                 min(len(want), len(got)))

    def window(ids):
        lo, hi = max(0, index - 12), min(len(ids), index + 12)
        piece = ids[lo:hi]
        try:
            text = shim.decode(piece, skip_special_tokens=False)
        except Exception:                      # pragma: no cover - decoder guard
            text = "<undecodable>"
        return "ids[%d:%d]=%s text=%r" % (lo, hi, piece, text)

    return ("vLLM multimodal expansion differs from the HF protocol: "
            "client %d ids, server %d ids, first difference at %d\n"
            "  client %s\n  server %s"
            % (len(want), len(got), index, window(want), window(got)))


@dataclass(frozen=True)
class EnginePrompt:
    token_ids: tuple
    expected_ids: tuple
    frames: tuple
    answer_span: object = None
    raw_label_span: object = None


def caption_nll(output, prompt):
    """Return every target logprob, or None when a cache hit hid target rows."""
    if tuple(output.prompt_token_ids) != prompt.expected_ids:
        raise ValueError("vLLM changed the prepared multimodal token sequence")
    start, end = prompt.answer_span
    # A cached hidden state does not reconstruct its target logprob. Validate
    # computation coverage, not just plausible dictionary contents.
    cached = getattr(output, "num_cached_tokens", None)
    if cached is None:
        return None
    if start <= cached:
        return None
    rows = output.prompt_logprobs
    if rows is None:
        return None
    # Newer GPU runners return [None, suffix logprobs...] after a cache hit,
    # whereas older runners used a full-length container.
    offset = len(prompt.expected_ids) - len(rows)
    if offset not in (0, cached):
        return None
    result = []
    for pos in range(start, end):
        token = prompt.expected_ids[pos]
        row = rows[pos - offset]
        if row is None or token not in row:
            return None
        nll = -float(row[token].logprob)
        if not math.isfinite(nll):
            raise ValueError("non-finite caption NLL")
        result.append(nll)
    return result


def _marker_submission(engine):
    # getattr: tests bind single methods onto stand-in engines without the attribute.
    return getattr(engine, "submission", "text") == "marker_ids"


def build_internvl3_vllm_engine(model_path, model_kind="internvl3", **kwargs):
    """``model_kind`` names the checkpoint family, not a template switch.

    InternVL3-9B and InternVL3.5-8B share this module because they share the
    vision stack (one 448x448 tile, 256 tokens after pixel_shuffle), the
    ``internvl2_5`` conversation template and the whole request contract. What
    they do not share is the LLM: InternLM2 against Qwen3-8B, hence two
    tokenizers with different word-start markers. That single difference is what
    this argument selects.

    ``livestar_vllm`` (LiveStar-8B, served from the directory
    ``livestar_vllm_model.checkpoint`` builds) moves two more things: 16 tokens a
    frame, and how a request is spelled -- see ``collapse_image_blocks``.
    """
    if model_kind not in WORD_START_PREFIXES:
        raise ValueError("unknown InternVL checkpoint family %r; known: %s"
                         % (model_kind, ", ".join(sorted(WORD_START_PREFIXES))))
    return InternVL3VLLMEngine(model_path, model_kind=model_kind, **kwargs)


class InternVL3VLLMEngine(MultimodalRequestMixin):
    def __init__(self, model_path, tokens_per_frame=None,
                 model_kind="internvl3",
                 transport=None, base_url=None, served_model=None, timeout=600,
                 expect_max_model_len=None, expect_gpu_memory_utilization=None,
                 expect_no_prefix_cache=False, expect_enforce_eager=False):
        from transformers import AutoTokenizer

        if model_kind not in NATIVE_TOKENS:
            raise ValueError("unknown InternVL checkpoint family %r" % (model_kind,))
        native = NATIVE_TOKENS[model_kind]
        if tokens_per_frame is None:
            tokens_per_frame = native
        if tokens_per_frame != native:
            # The count belongs to the service's model class, not the request:
            # stock InternVL has no merge step and the LiveStar class always
            # merges to 16. Asking for anything else would only fail the
            # expected_ids check on the first request.
            raise ValueError(
                "vLLM serves %s at its native %d tokens per frame; "
                "--tokens-per-frame %r has no seam to act on here"
                % (model_kind, native, tokens_per_frame))
        self.model_kind = model_kind
        self.tokenizer = TokenizerShim(
            AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True, use_fast=False, local_files_only=True),
            word_start_prefix=WORD_START_PREFIXES[model_kind],
            stop_on_tokenizer_eos=model_kind == "livestar_vllm")
        self.answer_policy = self.tokenizer.answer_policy
        if not self.answer_policy.eos_token_ids:
            raise ValueError("answer policy is missing frozen EOS ids")
        self.tokens_per_frame = int(tokens_per_frame)
        self.grid = PATCH_GRID
        if model_kind != "livestar_vllm" and tokens_for_grid(*PATCH_GRID) != self.tokens_per_frame:
            raise ValueError("patch grid and tokens per frame disagree")
        # LiveStar-8B's slow InternLM2 tokenizer does not survive vLLM's text
        # fallback, so its requests carry the marker as token ids (see
        # collapse_image_blocks). The other families keep the text route their
        # campaigns ran on.
        self.submission = "marker_ids" if model_kind == "livestar_vllm" else "text"
        if self.submission == "marker_ids":
            self._marker_ids = tuple(self.tokenizer.encode(IMAGE_MARKER, add_special_tokens=False))
            self._block_ids = tuple(self.tokenizer.encode(
                IMG_START + IMG_CONTEXT * self.tokens_per_frame + IMG_END, add_special_tokens=False))
            if len(self._block_ids) != self.tokens_per_frame + 2:
                raise ValueError("an image block does not encode to its own special tokens")
        self.max_model_len = 8192
        self.prefix_cache = True
        self.SamplingParams = SamplingParams
        self.caption_sampling = dict(GREEDY_CAPTION_SAMPLING)
        self.calls = []
        self.served_model = served_model
        self.base_url = base_url
        self._sent_mm_uuids = set()
        self.local_template_sha256 = _conversation_fingerprint()
        self.settings = dict(
            model_path=str(Path(model_path).resolve()),
            tokens_per_frame=self.tokens_per_frame,
            patch_grid=list(PATCH_GRID),
            max_model_len=self.max_model_len, prefix_cache=self.prefix_cache,
            dtype="bfloat16", backend=model_kind, submission=self.submission,
            conv_template=CONV_TEMPLATE,
            conv_template_sha256=self.local_template_sha256,
            eos_token_ids=list(self.answer_policy.eos_token_ids),
            answer_policy_mode=self.answer_policy.mode,
            transport="livestar_http", transport_schema=1)
        if transport is not None:
            self.transport = transport
            info = getattr(transport, "info", None)
        else:
            if not base_url:
                raise ConnectionError("missing --vllm-base-url. " + CONNECT_HINT)
            self.transport = VLLMHttpClient(base_url, timeout=timeout)
            info = self.transport.connect()
        if info:
            self._apply_info(info, expect_max_model_len, expect_gpu_memory_utilization,
                             expect_no_prefix_cache, expect_enforce_eager)
        self.server_info = info or {}
        self.server_instance_id = (info or {}).get("server_instance_id") or "local-test"
        self.session_lock = ExperimentLock(self.server_instance_id)
        self.cache = EngineCache(self.transport, on_mm_clear=self._forget_mm)

    # ---- connect-time refusals -------------------------------------------------

    def _apply_info(self, info, expect_max_model_len=None, expect_gpu_memory_utilization=None,
                    expect_no_prefix_cache=False, expect_enforce_eager=False):
        model = info.get("model") or {}
        self._check_tiling(model.get("mm_processor_kwargs") or {})
        if expect_max_model_len is not None and model.get("max_model_len") != expect_max_model_len:
            raise ValueError("server max_model_len differs from --engine-max-model-len")
        if expect_gpu_memory_utilization is not None:
            got = model.get("gpu_memory_utilization")
            if got is not None and abs(float(got) - float(expect_gpu_memory_utilization)) > 1e-6:
                raise ValueError("server gpu_memory_utilization differs")
        if expect_no_prefix_cache and model.get("prefix_cache"):
            raise ValueError("server has prefix cache enabled")
        if expect_enforce_eager and not model.get("enforce_eager"):
            raise ValueError("server enforce_eager is off")
        names = model.get("served_name")
        if self.served_model and names:
            names = [names] if isinstance(names, str) else list(names)
            if self.served_model not in names:
                raise ValueError("served model name does not match --vllm-model")
        server_eos = {int(t) for t in (model.get("eos_token_ids") or [])}
        local_eos = {int(t) for t in self.answer_policy.eos_token_ids}
        if server_eos:
            # Both directions matter here, unlike on Qwen: an id the server
            # knows and this policy does not would stop a caption the gate then
            # scores as complete, and an id this policy sends that the server
            # does not know would never stop one.
            if server_eos - local_eos:
                raise ValueError("server EOS ids are not in the local policy: %s"
                                 % sorted(server_eos - local_eos))
            if local_eos - server_eos:
                raise ValueError("local EOS ids are unknown to the server: %s"
                                 % sorted(local_eos - server_eos))
        self.max_model_len = int(model.get("max_model_len") or self.max_model_len)
        self.prefix_cache = bool(model.get("prefix_cache", True))
        self.settings.update(
            max_model_len=self.max_model_len, prefix_cache=self.prefix_cache,
            gpu_memory_utilization=model.get("gpu_memory_utilization"),
            enforce_eager=model.get("enforce_eager"),
            dtype=model.get("dtype") or "bfloat16",
            mm_processor_kwargs=dict(model.get("mm_processor_kwargs") or {}),
            server_chat_template_sha256=model.get("chat_template_sha256"),
            engine_fingerprint=info.get("engine_fingerprint"),
        )

    def _check_tiling(self, mm_kwargs):
        """The one server setting this backbone cannot detect any other way.

        The client expands each marker to exactly ``tokens_per_frame`` context
        tokens. If the service still carries the checkpoint's dynamic tiling,
        vLLM produces a different count per frame and every request fails the
        ``expected_ids`` check -- after a model load and a queue of shards. Read
        the setting instead, at connect.
        """
        wanted = {"min_dynamic_patch": 1, "max_dynamic_patch": 1,
                  "dynamic_image_size": False, "use_thumbnail": False}
        missing = [key for key in wanted if key not in mm_kwargs]
        if missing:
            raise ValueError(
                "server did not pin InternVL3 tiling (missing %s in "
                "mm_processor_kwargs). Start it with --mm-processor-kwargs "
                "'%s', or every frame costs 9 tiles instead of one."
                % (", ".join(sorted(missing)), _tiling_flag(wanted)))
        wrong = {key: mm_kwargs[key] for key, value in wanted.items()
                 if bool(mm_kwargs[key]) != bool(value)
                 or (isinstance(value, int) and not isinstance(value, bool)
                     and int(mm_kwargs[key]) != value)}
        if wrong:
            raise ValueError(
                "server InternVL3 tiling is not one tile per frame: %s; the "
                "client expands each frame to %d context tokens"
                % (wrong, self.tokens_per_frame))

    # ---- prompts ---------------------------------------------------------------

    def load_frame(self, path, expected_sha256=None):
        from PIL import Image
        from io import BytesIO

        payload = Path(path).read_bytes()
        key = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and key != expected_sha256:
            raise ValueError("frame identity changed: " + str(path))
        with Image.open(BytesIO(payload)) as image:
            image = image.convert("RGB")
        # Unlike Qwen's, the grid does not depend on the source resolution:
        # dynamic_preprocess(max_num=1) resizes any frame onto one 448 tile.
        return ImageFrame(image, key, PATCH_GRID, path=str(Path(path).resolve()),
                          tokens=self.tokens_per_frame)

    def prepare(self, history, question, frames, caption=None, self_check=False,
                thought_ids=(), native_thinking=False):
        if thought_ids or native_thinking:
            raise ValueError("InternVL3 has no reasoning turn; use --cot-mode off")
        frames = tuple(frames)
        if self_check:
            if not frames:
                raise ValueError("self-check needs a current frame to duplicate")
            frames += (frames[-1],)
        prefix, full = build_texts(history, question, caption)
        expanded_prefix = self._expand(prefix, frames, prefix_only=True)
        expanded_full = self._expand(full, frames)
        expected = self.tokenizer(expanded_full).input_ids
        token_ids = (self._submitted(expected, frames) if _marker_submission(self)
                     else self.tokenizer(full).input_ids)
        span = None
        if caption is not None:
            span = locate_answer_span(
                self.tokenizer, self.tokenizer(expanded_prefix).input_ids,
                expected, caption, include_turn_end=self.answer_policy.include_turn_end)
        self._check_len(expected)
        return EnginePrompt(tuple(token_ids), tuple(expected), frames, span)

    def prepare_ids(self, history, question, frames, label_ids, self_check=False):
        """Continue from text the model already produced.

        The name is historical: *exact* ids are not deliverable on this
        transport, and pretending otherwise is what used to abort a campaign.
        vLLM reaches the image expansion by decoding the submitted ids,
        replacing the marker in text and re-encoding -- the token-space match
        cannot fire because ``<image>`` is not an added token -- so the model is
        conditioned on the encoder's spelling of the label's text no matter what
        ids are sent. A generation is free to spell its own text some other way
        (greedy decoding wrote one word as two tokens where the encoder writes
        one), and concatenating prefix ids with label ids then predicts a token
        stream the server never builds.

        So the ids submitted are unchanged -- prefix ids plus the label's own,
        byte for byte what this method always sent -- and ``expected_ids`` is
        the encoder's reading of the same text, which is what the server
        computes. Where the two used to agree they still do; where they did not,
        this is right and the concatenation was wrong.
        """
        frames = tuple(frames)
        if self_check:
            if not frames:
                raise ValueError("self-check needs a current frame to duplicate")
            frames += (frames[-1],)
        prefix, _ = build_texts(history, question, None)
        expanded_prefix = self._expand(prefix, frames, prefix_only=True)
        raw = list(self.tokenizer(prefix).input_ids)
        prefix_expected = list(self.tokenizer(expanded_prefix).input_ids)
        # Leading whitespace is the one shape that breaks the *seam*: the
        # assistant opener ends in "\n" and the encoder merges it with a newline
        # that opens the label. Trimming changes no text and keeps the prefix a
        # token prefix, which is what makes the scored span well defined.
        labels = tuple(self._drop_leading_whitespace(int(t) for t in label_ids))
        if _marker_submission(self):
            # No text round trip on the server, so the label's own ids are what
            # it computes: exact ids, as on Qwen, and no seam to check.
            expected = prefix_expected + list(labels)
            raw = self._submitted(expected, frames)
            self._check_len(expected)
            return EnginePrompt(tuple(raw), tuple(expected), frames,
                                (len(prefix_expected), len(expected)),
                                (len(raw) - len(labels), len(raw)))
        raw_span = (len(raw), len(raw) + len(labels))
        raw.extend(labels)
        if labels:
            text = self.tokenizer.decode(labels, skip_special_tokens=False)
            expected = list(self.tokenizer(expanded_prefix + text).input_ids)
            self._check_seam(prefix_expected, expected, text)
        else:
            expected = prefix_expected
        expanded_span = (len(prefix_expected), len(expected))
        self._check_len(expected)
        return EnginePrompt(tuple(raw), tuple(expected), frames, expanded_span, raw_span)

    def _check_seam(self, prefix_expected, expected, text):
        """The scored span is only well defined if the prefix survives the join.

        ``expected`` is the encoder's own reading of prefix + label, so the
        label's tokens are whatever is left after the prefix. That subtraction
        needs the prefix to still be a token prefix. Trimming leading
        whitespace removes the only join measured to merge on this checkpoint;
        anything else that merges is refused here, where the label is still in
        hand, rather than as an expansion mismatch a thousand frames later.
        """
        if list(expected[:len(prefix_expected)]) == list(prefix_expected):
            return
        index = next((i for i, (a, b) in enumerate(zip(prefix_expected, expected))
                      if a != b), min(len(prefix_expected), len(expected)))
        raise ValueError(
            "the label merges into the prompt prefix at %d (label opens %r); "
            "the scored span would be off by one" % (index, text[:40]))

    def _submitted(self, expected, frames):
        return collapse_image_blocks(expected, self._block_ids, self._marker_ids, len(frames))

    def _expand(self, text, frames, prefix_only=False):
        if not frames:
            if IMAGE_MARKER in text:
                raise ValueError("text-only request still contains image markers")
            return text
        return expand_image_markers(text, text.count(IMAGE_MARKER), self.tokens_per_frame)

    def _check_len(self, expected):
        if len(expected) >= self.max_model_len:
            raise ValueError("prepared prompt exceeds the engine context limit")

    # ---- transport -------------------------------------------------------------

    def _run(self, prompt, params, kind):
        output, call = self._send_mm(prompt, kind, self.transport.generate, params)
        if tuple(output.prompt_token_ids) != prompt.expected_ids:
            raise ValueError(describe_expansion_mismatch(
                self.tokenizer, prompt, output.prompt_token_ids))
        output_tokens = len(output.outputs[0].token_ids) if getattr(output, "outputs", None) else None
        cached = getattr(output, "num_cached_tokens", None)
        call.update(prompt_tokens=len(prompt.expected_ids), cached_tokens=cached,
                    output_tokens=output_tokens)
        spec = getattr(output, "speculative_decoding", None)
        if spec is not None:
            call["speculative_decoding"] = spec
        self.calls.append(call)
        span = getattr(prompt, "answer_span", None)
        self._remember_prefix(self._prefix_key(prompt, span[0] if span else len(prompt.expected_ids)))
        return output

    # ---- prefixes that just ran ---------------------------------------------------
    #
    # vLLM returns no prompt logprob for a cached token, so a score finds its caption unscorable when
    # the cache reaches past the caption's first token -- which is what happens right after a request
    # with the same history + question + frames: the caption generated from it, or labels already
    # scored on it, are cached behind the prefix. Such a score used to pay a cached read and then a
    # fresh fallback (2026-09-27: 23 fallbacks a video on InternVL3.5 NOK-Context, 29% of its
    # foreground time); it now reads fresh at once. Only the request pattern changes: the fresh read
    # is the fallback's own request, and an unpredicted hit still falls back.
    RECENT_PREFIXES = 256

    def _prefix_key(self, prompt, end):
        # Frame keys too: an image marker expands to the same ids whatever image it carries.
        return (tuple(prompt.expected_ids[:end]), tuple(getattr(f, "key", None) for f in prompt.frames))

    def _prefix_state(self):
        state = self.__dict__.get("_recent_prefixes")
        if state is None:
            state = self.__dict__.setdefault("_recent_prefixes", (threading.Lock(), OrderedDict()))
        return state

    def _remember_prefix(self, key):
        lock, recent = self._prefix_state()
        with lock:
            recent[key] = True
            recent.move_to_end(key)
            while len(recent) > self.RECENT_PREFIXES:
                recent.popitem(last=False)

    def _prefix_ran(self, key):
        lock, recent = self._prefix_state()
        with lock:
            return key in recent

    # ---- the four request kinds ------------------------------------------------

    def score(self, prompt):
        if prompt.answer_span is None:
            raise ValueError("score requires a caption span")
        start = time.perf_counter()
        a, b = prompt.answer_span
        local_scores: bool = backends.vllm_http.supports_local_prompt_logprobs(
            self.transport
        )
        fresh = (
            not local_scores
            and self.prefix_cache
            and self._prefix_ran(self._prefix_key(prompt, a))
        )
        params = self.SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0,
                                     skip_reading_prefix_cache=fresh or not self.prefix_cache)
        if local_scores:
            params.prompt_logprobs_start = a
            params.prompt_logprobs_end = b
        output = self._run(prompt, params, "score_fresh" if fresh else "score")
        nll = caption_nll(output, prompt)
        fallback = nll is None and not fresh
        if fallback:
            # Repeated identical scores may cache part/all of the labels. Pay a
            # fresh score; never silently shorten the gate's target span.
            params.skip_reading_prefix_cache = True
            params.prompt_logprobs_start = None
            params.prompt_logprobs_end = None
            output = self._run(prompt, params, "score_cache_fallback")
            nll = caption_nll(output, prompt)
        if nll is None:
            raise RuntimeError("fresh vLLM scoring did not return every caption logprob")
        return dict(token_ids=list(prompt.expected_ids[a:b]), token_nll=nll,
                    ppl=math.exp(sum(nll) / len(nll)), cache_fallback=fallback, cache_skipped=fresh,
                    seconds=time.perf_counter() - start)

    def _drop_leading_whitespace(self, ids):
        """Trim whitespace-only tokens from the front of a generated body.

        A body that opens with a newline makes the next prompt ill-formed on
        this transport, and the failure lands nowhere near the cause. The
        assistant opener ends in ``\n``; vLLM reaches the image expansion by
        decoding the submitted ids, replacing the marker in text and
        re-encoding, and the encoder writes ``"\n"`` + ``" \n"`` as the single
        token ``"\n \n"``. The ids this module submits then stop being a token
        prefix of the ids the server computes, and ``_run``'s expansion check
        fires -- on the one video in a few hundred where greedy decoding opened
        with a newline, hours into a campaign.

        Measured on this checkpoint: the seam merges **only** when the body
        begins with a newline. A leading space, tab, digit, quote or dash does
        not, and none of the 993 OmniStar GT captions begins with a newline. So
        this trims whitespace no caption wanted and is a no-op for real text.
        """
        kept = list(ids)
        while kept and not self.tokenizer.decode(
                kept[:1], skip_special_tokens=False).strip():
            kept.pop(0)
        return kept

    def _stop_and_ban(self):
        suppressed = set(self.answer_policy.suppressed_token_ids)
        stops = list(self.answer_policy.eos_token_ids)
        bad_words = [self.tokenizer.decode([t]) for t in sorted(suppressed)]
        return stops, suppressed, bad_words

    def generate(self, prompt, max_tokens=64, thinking=False, temporal_draft_ids=None):
        if thinking:
            raise ValueError("InternVL3 has no reasoning turn; use --cot-mode off")
        self._check_budget(prompt, max_tokens)
        stops, suppressed, bad_words = self._stop_and_ban()
        params = self.SamplingParams(temperature=0, max_tokens=max_tokens,
                                     skip_reading_prefix_cache=not self.prefix_cache,
                                     repetition_penalty=1.05, stop_token_ids=stops,
                                     bad_words=bad_words, skip_special_tokens=False)
        if temporal_draft_ids is not None:
            if self.model_kind not in ("internvl3", "livestar_vllm"):
                raise ValueError("temporal decoding requires InternVL3 or LiveStar-8B")
            if not self.server_info.get("capabilities", {}).get("temporal_spec_v1"):
                raise ValueError("server does not support temporal_spec_v1")
            draft = tuple(temporal_draft_ids)
            if not 1 <= len(draft) <= 512 or any(type(t) is not int or t < 0 for t in draft):
                raise ValueError("temporal draft must contain 1..512 token IDs")
            params.temporal_draft_ids = draft
        output = self._run(prompt, params, "answer")
        result = output.outputs[0]
        ids = self._drop_leading_whitespace(result.token_ids)
        text = self.answer_policy.decode_answer(self.tokenizer, ids)
        data = dict(text=text, token_ids=ids, body_ids=ids, natural_close=False,
                    finish_reason=result.finish_reason, stop_reason=result.stop_reason,
                    cached_tokens=getattr(output, "num_cached_tokens", 0))
        # The existing backend trims leading whitespace for caption/gate use.
        # Drafting and acceptance evidence must retain the original target IDs.
        data["raw_token_ids"] = list(result.token_ids)
        if temporal_draft_ids is not None:
            data["speculative_decoding"] = getattr(output, "speculative_decoding", None)
            if data["speculative_decoding"] is None:
                raise RuntimeError("temporal response is missing acceptance evidence")
        return data

    def generate_raw(self, prompt, max_tokens, kind="answer", token_logprobs=False,
                     repetition_penalty=None):
        """As the Qwen backend's (2026-09-27, --wm-reverse-surprise-evidence generation):
        ``token_logprobs`` also returns ``token_nll``, the NLL of each body token as sampled
        (a server with --logprobs-mode raw_logprobs gives them without the repetition penalty);
        ``repetition_penalty`` overrides the caption sampling's. A body whose leading whitespace
        was trimmed returns no ``token_nll``: those NLLs were conditioned on the trimmed tokens,
        which no score request carries, so the caller scores the evidence itself."""
        self._check_budget(prompt, max_tokens)
        stops, suppressed, bad_words = self._stop_and_ban()
        sampling = getattr(self, "caption_sampling", None) or GREEDY_CAPTION_SAMPLING
        if repetition_penalty is None:
            repetition_penalty = sampling.get("repetition_penalty", 1.05)
        extra = dict(logprobs=0) if token_logprobs else {}
        params = self.SamplingParams(
            temperature=float(sampling.get("temperature", 0)),
            max_tokens=max_tokens,
            skip_reading_prefix_cache=not self.prefix_cache,
            repetition_penalty=float(repetition_penalty),
            stop_token_ids=stops,
            bad_words=bad_words,
            skip_special_tokens=False,
            top_p=float(sampling.get("top_p", 1.0)),
            top_k=int(sampling.get("top_k", -1)),
            presence_penalty=float(sampling.get("presence_penalty", 0.0)),
            seed=sampling.get("seed"),
            **extra,
        )
        output = self._run(prompt, params, kind)
        result = output.outputs[0]
        ids = list(result.token_ids)
        eos = set(self.answer_policy.eos_token_ids)
        hit_eos = bool(ids and ids[-1] in eos)
        raw_body = ids[:-1] if hit_eos else ids
        body = self._drop_leading_whitespace(raw_body)
        if any(t in set(self.answer_policy.suppressed_token_ids) for t in body):
            raise ValueError("structural token in generated body")
        try:
            text = self.tokenizer.decode(body, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        except TypeError:
            text = self.tokenizer.decode(body, skip_special_tokens=False)
        out = dict(text=text, token_ids=ids, body_ids=body, hit_eos=hit_eos,
                   finish_reason=result.finish_reason, stop_reason=result.stop_reason,
                   cached_tokens=getattr(output, "num_cached_tokens", 0))
        if token_logprobs and len(body) == len(raw_body):
            rows = getattr(result, "logprobs", None)
            if rows is None or len(rows) < len(body):
                raise ValueError("vLLM returned no logprob for some generated token")
            out["token_nll"] = [-float(row[token].logprob) for token, row in zip(body, rows)]
        return out

    def _check_budget(self, prompt, max_tokens):
        if max_tokens < 1 or len(prompt.expected_ids) + max_tokens > self.max_model_len:
            raise ValueError("generation budget exceeds the engine context limit")

    def beam_search(self, prompt, beam_width, max_tokens):
        def send(body):
            payload = dict(body)
            payload.update(beam_width=beam_width, max_tokens=max_tokens, temperature=0.0,
                           length_penalty=1.0, ignore_eos=False, include_stop_str_in_output=True)
            return self.transport.beam_search(payload)

        (sequences, prompt_ids), call = self._send_mm(prompt, "beam", send)
        if prompt_ids != prompt.expected_ids:
            raise ValueError(describe_expansion_mismatch(
                self.tokenizer, prompt, prompt_ids))
        prompt_len = len(prompt.expected_ids)
        parsed = []
        for seq in sequences:
            tokens = tuple(int(t) for t in (seq.tokens if hasattr(seq, "tokens") else seq))
            if tokens[:prompt_len] != prompt.expected_ids:
                raise ValueError("beam sequence does not start with the expanded prompt")
            parsed.append(seq)
        call.update(prompt_tokens=prompt_len, cached_tokens=None, output_tokens=None,
                    beam_width=beam_width)
        self.calls.append(call)
        return parsed, call["seconds"]

    def parse_beam_sequences(self, sequences, prompt, k):
        """Adapter: vLLM sequences -> ``BeamCandidate`` (EOS excluded)."""
        from .beam_results import parse_beam_sequences as parse

        def decode(ids):
            try:
                return self.tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            except TypeError:
                return self.tokenizer.decode(ids, skip_special_tokens=False)

        return parse(
            sequences,
            prompt.expected_ids,
            self.answer_policy.eos_token_ids,
            k,
            decode=decode,
        )

    def reset_cache(self, multimodal=False):
        self.cache.clear("reset_cache", multimodal=multimodal)
        lock, recent = self._prefix_state()
        with lock:
            recent.clear()
        if multimodal:
            self._forget_mm()


def _tiling_flag(wanted):
    import json

    return json.dumps(wanted, separators=(",", ":"))


def _conversation_fingerprint():
    """Hash the prompt contract that actually decides this backbone's text.

    Not the tokenizer's ``chat_template``: that template is not what
    ``modeling_livestar_chat.py`` runs, and using it here would fingerprint a
    string no request ever contains.
    """
    template = get_conv_template(CONV_TEMPLATE)
    template.append_message(template.roles[0], "Describe." + IMAGE_MARKER)
    payload = template.get_prompt() + ASSISTANT_OPEN
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
