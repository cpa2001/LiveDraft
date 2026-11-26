"""LiveStarPro streaming inference: SVeD + TSHM (Peak-End + Recursive Event Tree
+ retrieval-augmented generation) on the real model.

Mirrors demo.py's proven SVeD perplexity-verification calling convention (the
verified frame is re-shown in `question`, captions live inline in `history`),
but replaces the unbounded cumulative context with a TSHM-managed active window
(stm.clips is the single source of truth) and re-injects retrieved historical
events on decode activation.
"""

import time
import argparse
import hashlib
from dataclasses import dataclass, replace as _dc_replace
from typing import Any, Optional, Tuple

import torch
try:
    from decord import VideoReader, cpu
except ImportError:  # only load_video() needs it
    VideoReader = cpu = None
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from backends import make_backend
from backends.livestar import LiveStarBackend
from tshm import (ShortTermMemory, RecursiveEventTree, StreamingKVCache,
                  embed_text)
import online_transcript
from streaming_config import (StreamingProfile, add_streaming_arguments,
                              apply_pro_preset, resolve_backend_args,
                              resolve_gate_theta, streaming_config_from_args,
                              validate_config)
from streaming_gate import ScoreResult, StreamingGate, TokenIdentityError
from streaming_observability import (ContextSnapshot, RiseTraceSink,
                                     SessionStats, SpecOracleSink)
from speculative_core import (decode_policy_matches, make_decode_policy_key,
                              make_prompt_key,
                              processed_greedy_prefix_oracle,
                              prompt_keys_match)
from video_preprocess import (IMAGENET_MEAN, IMAGENET_STD, build_transform,
                              dynamic_preprocess, find_closest_aspect_ratio)

# 0 keeps this file's original 0-based markers; the OmniStar eval
# protocol and the SFT data use 1-based ones, so evaluate/ sets this to 1.
FRAME_LABEL_OFFSET = 0
TASK_PROMPT = (
    "You are an expert in real-time streaming video description. "
    "I will provide video frames sequentially, and you need to comprehend "
    "each frame's content in real-time while dynamically generating concise "
    "descriptions. Use transitional phrases to maintain textual coherence and "
    "avoid repeating already described content.\n")
# Optional next-event oracle prompt prefix for ablation runs.
ANTICIPATION_TEMPLATE = "Future prediction: {x}. "


@dataclass
class _ScoreCall:
    gate_score: ScoreResult
    model_result: Any
    frame_ids: Tuple[int, ...]
    visual_feature_keys: Optional[Tuple[str, ...]]


@dataclass
class _GenerationCall:
    caption: str
    model_result: Any
    generation_config: Any
    frame_ids: Tuple[int, ...]
    visual_feature_keys: Optional[Tuple[str, ...]]


@dataclass
class _PreparedGenerationCall:
    model_prepared: Any
    generation_config: Any
    frame_ids: Tuple[int, ...]
    visual_feature_keys: Optional[Tuple[str, ...]]
    started_at: float


def load_video(video_path, input_size=448, max_num=1, num_segments=32, sample_fps=1):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())
    transform = build_transform(input_size=input_size)
    interval = max(1, int(fps / sample_fps))
    frame_indices = list(range(0, max_frame + 1, interval))[:num_segments]
    px_per_frame = []
    for idx in frame_indices:
        img = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
        tiles = dynamic_preprocess(img, image_size=input_size,
                                   use_thumbnail=True, max_num=max_num)
        px_per_frame.append(torch.stack([transform(t) for t in tiles]))
    return px_per_frame


def _resolve_theta(args):
    """theta = log(alpha_k), in the same coordinates the base harness uses.

    Mirrors evaluate/omnistar/eval_omnistar_rng.py:resolve_gate_threshold so a run can be
    specified identically against either harness. At gate_k == 0 the gate is
    LiveStar's own expression against --alpha and theta is never read.
    """
    return resolve_gate_theta(args)


class StreamingSession:
    """SVeD gate + TSHM memory over a live frame stream.

    stm.clips is the single source of truth for the active context. history and
    pixel_values are derived from the *captioned* clips each call so that every
    <image> marker has exactly one matching frame (demo.py convention).
    """

    def __init__(self, model, tokenizer, gen_cfg, frames_px, args, config=None,
                 rise_trace=None, spec_oracle=None, backend=None,
                 replay_fires=None, anticipation=None, arrival_mode=False,
                 task_prompt=None):
        self.model = model
        self.tok = tokenizer
        # Instance lead for caption/gate/history. None keeps the module default
        # so omitted callers and object.__new__ tests stay on TASK_PROMPT.
        self.task_prompt = TASK_PROMPT if task_prompt is None else task_prompt
        self.backend = backend or LiveStarBackend(model, tokenizer)
        # Qwen3VLBackend.tokens_per_frame is None until a video's frames have
        # been loaded (it derives from the first frame's grid); the drivers
        # load frames before constructing a session, so this should already
        # be resolved. A plain `assert` is stripped under `python -O`, and a
        # None here would otherwise surface as a TypeError several frames
        # into the STM's token arithmetic, far from this cause -- so this is
        # a real raise, not an assertion.
        if self.backend.tokens_per_frame is None and not arrival_mode:
            raise ValueError(
                "backend.tokens_per_frame is None: frames must be loaded "
                "before the session is constructed"
            )
        self.gen_cfg = gen_cfg
        self.frames_px = {} if arrival_mode else frames_px
        self.arrival_mode = bool(arrival_mode)
        self.frame_arrivals = {}
        self.frame_releases = {}
        self.arrival_watermark = -1
        if arrival_mode and frames_px:
            raise ValueError("arrival session must start without preloaded frames")
        self.config = config or streaming_config_from_args(args)
        if self.config.gate.max_silence_seconds and not arrival_mode:
            raise ValueError("max silence needs Qwen3.5 vLLM arrival")

        memory = self.config.memory
        self.stm = ShortTermMemory(
            l_max=(memory.l_max if memory.tshm_enabled else 10**9)
        )
        self.tree = RecursiveEventTree(
            sigma=memory.sigma, beta=memory.beta, beam_k=memory.beam_k
        )
        self.kv = StreamingKVCache()
        self.vit_cache = {}
        self.vit_cache_generation = 0
        self.verify_kv = None
        self.verify_ids = None
        self.recall_by_clip = {}
        # Design B: the recall block a caption carries for its whole life. It
        # is retrieved once, when the caption is born, so the gate's reference
        # and every later score sit under the same context.
        self.active_recall = None
        # Optional next-event oracle callback and fixed-fire replay schedule.
        self.anticipation = anticipation
        self.anticipation_by_clip = {}
        self.anticipation_used = []
        self.replay_fires = (
            None if replay_fires is None else set(int(t) for t in replay_fires)
        )
        # fires is every delivered event (birth / commit / revise); narration
        # is the lines a viewer is left with once each revise replaced its line.
        self.narration = []   # List[online_transcript.Utterance]
        self.fires = []       # List[online_transcript.FireEvent]
        self.recall_used = []
        # The driver assigns this per video; it only labels dump records.
        self.video_id = "?"

        gate_config = self.config.gate
        if gate_config.k > 0 and gate_config.num_runs != 1:
            raise SystemExit(
                "--gate-k > 0 needs --num-runs 1: the gate compares a per-token "
                "NLL vector against the one armed at t0, and averaging several "
                "passes would average the ppl while keeping one pass's vector."
            )
        if gate_config.k > 0:
            word_start_ids = self.backend.word_start_ids
            special_ids = self.backend.special_ids
        else:
            word_start_ids = special_ids = set()
        self.gate = StreamingGate(gate_config, word_start_ids, special_ids)
        self.stats = SessionStats()
        self.context = ContextSnapshot()
        self.rise_trace = rise_trace or RiseTraceSink(
            self.config.dump_rise, failure_policy="raise"
        )
        self.spec_oracle = spec_oracle or SpecOracleSink(
            self.config.spec_oracle.path, failure_policy="raise"
        )
        if self.config.spec_decode.enabled:
            self._validate_spec_generation_request()
        if self.replay_fires is not None and (
            self.config.spec_decode.enabled or self.config.spec_oracle.enabled
        ):
            raise SystemExit(
                "replay pins the gate: run it with --spec-decode off and "
                "without a spec oracle"
            )

    # -- helpers ---------------------------------------------------------- #
    def _validate_spec_generation_request(self):
        """Reject unsupported decode intent before the first frame is touched."""
        cfg = self.gen_cfg

        def value(name, default=None):
            if isinstance(cfg, dict):
                return cfg.get(name, default)
            return getattr(cfg, name, default)

        if bool(value("do_sample", False)):
            raise SystemExit("--spec-decode temporal does not support sampling")
        if int(value("num_beams", 1) or 1) != 1:
            raise SystemExit("--spec-decode temporal supports only num_beams=1")
        for name in (
            "logits_processor",
            "prefix_allowed_tokens_fn",
            "constraints",
            "force_words_ids",
        ):
            if value(name, None):
                raise SystemExit(
                    "--spec-decode temporal does not support explicit %s" % name
                )

    def _cap_tokens(self, text):
        return len(self.tok(text).input_ids)

    def _emb(self, text):
        return embed_text(self.model, self.tok, text)

    def _trace(self, msg):
        if self.config.trace:
            print(msg, flush=True)

    def _captioned_clips(self):
        return [c for c in self.stm.clips if c.caption]

    def _source_time(self, t):
        if getattr(self, "arrival_mode", False):
            return self.frame_arrivals[t].sample_time
        return t

    def _source_gap(self, t, old_t):
        return self._source_time(t) - self._source_time(old_t)

    def _frame_marker(self, t):
        if getattr(self, "arrival_mode", False):
            # Structural TSHM indices stay integer. Only the prompt carries
            # source seconds, including the actual (quantized) evidence PTS.
            a = self.frame_arrivals[t]
            return "Frame at %.6f s (image PTS %.6f s): <image>\n" % (
                a.sample_time, a.evidence_source_time)
        return "Frame-%d: <image>\n" % (t + FRAME_LABEL_OFFSET)

    def _committed_gids(self):
        return [f.t for c in self._captioned_clips() for f in c.frames]

    def _recall_text(self, rc):
        if not rc:
            return ""
        if self.config.memory.recall_verbatim:
            return "[Recall relevant earlier events: " + rc + "] "
        return ("[For continuity only - earlier you already described: " + rc +
                ". Do NOT restate it; describe only what is NEW in the current frame.] ")

    def _anticipation_text(self, anticipation):
        if not anticipation:
            return ""
        return ANTICIPATION_TEMPLATE.format(x=anticipation)

    # Use getattr so bare sessions built via object.__new__ remain supported.
    def _anticipate(self, t):
        oracle = getattr(self, "anticipation", None)
        return oracle(t) if oracle is not None else None

    def _remember_anticipation(self, anticipation):
        """Freeze the block on the clip just started, and log it per fire."""
        if getattr(self, "anticipation", None) is None:
            return
        if anticipation:
            self.anticipation_by_clip[self.stm.clips[-1].clip_id] = anticipation
        self.anticipation_used.append(anticipation)

    def _active_anticipation(self):
        """The block the active caption was born with; None without the oracle."""
        by_clip = getattr(self, "anticipation_by_clip", None)
        if not by_clip or not self.stm.clips:
            return None
        return by_clip.get(self.stm.clips[-1].clip_id)

    def _replay_decision(self, t, decision):
        """Under replay the schedule decides; the score is still recorded."""
        schedule = getattr(self, "replay_fires", None)
        if schedule is None:
            return decision
        return _dc_replace(decision, fired=(t in schedule))

    def _validate_replay_completeness(self):
        schedule = getattr(self, "replay_fires", None)
        if schedule is None:
            return
        fired = sorted(int(f.t) for f in self.fires)
        scheduled = sorted(schedule)
        if fired != scheduled:
            raise RuntimeError(
                "replay did not reproduce the fire schedule for %s: fired %s "
                "vs scheduled %s" % (self.video_id, fired, scheduled)
            )

    def _gate_recall(self):
        """The recall block the gate's context carries; None keeps today's gate."""
        if not self.config.gate.recall_in_context:
            return None
        return self.active_recall

    def _freeze_recall(self, t, caption):
        """Retrieve once, at caption birth, and hold the result for its life.

        The query is the caption's own embedding and the tree only grows in
        ``_compress()``, which ``run()`` calls after ``_step_frame``; so this
        returns exactly what today's fire-time retrieval would return at this
        same frame. What differs is only that the caption keeps it: at the
        frame that supersedes it, today would retrieve again against a tree
        that may have grown and a looser gap filter.
        """
        memory = self.config.memory
        if not memory.retrieval_enabled or len(self.tree) == 0:
            return None
        hits, n_eval = self.tree.retrieve(self._emb(caption), k=memory.beam_k)
        gap = memory.recall_min_gap
        if gap > 0:
            hits = [hit for hit in hits if self._source_gap(t, hit.t_end) >= gap]
        caps = [hit.caption for hit in hits][: memory.max_recall]
        if not caps:
            return None
        recall = " | ".join(caps)
        self._trace("    [retrieve] %d sims / %d nodes -> %s"
                    % (n_eval, len(self.tree),
                       " || ".join(cap[:26] for cap in caps)))
        return recall

    def _task_lead(self):
        """Caption/gate lead. Instance value, else the module TASK_PROMPT."""
        value = getattr(self, "task_prompt", None)
        if value is None:
            return TASK_PROMPT
        return value

    def _derive_history(self):
        hist = []
        for i, c in enumerate(self._captioned_clips()):
            ut = self._task_lead() if i == 0 else ""
            ut += self._recall_text(self.recall_by_clip.get(c.clip_id))
            ut += self._anticipation_text(
                getattr(self, "anticipation_by_clip", {}).get(c.clip_id)
            )
            ut += "".join(self._frame_marker(f.t) for f in c.frames)
            hist.append((ut, c.caption))
        return hist

    def _frame_question(self, t, recall, history, anticipation=None):
        """The last question of the prompt, for scoring and for speaking alike.

        One function so that "the gate's prompt equals the speak prompt" is a
        structural property rather than something two call sites have to keep
        agreeing about by hand.
        """
        question = (
            self._recall_text(recall)
            + self._anticipation_text(anticipation)
            + self._frame_marker(t)
        )
        if not history:
            question = self._task_lead() + question
        return question

    def _pixels(self, gids):
        if getattr(self, "arrival_mode", False) and any(g > self.arrival_watermark for g in gids):
            raise ValueError("model request crossed the processed evidence watermark")
        px = torch.cat([self.frames_px[g] for g in gids])
        return px.to(torch.bfloat16).to(self.model.device), [1] * len(gids)

    # -- model calls (mirror demo.py) ------------------------------------- #
    def _score_call(self, t, check_answer, self_check, return_token_nll=False,
                    return_candidate_evidence=False, recall=None):
        """Score `check_answer` against the context as it stands at frame t.

        Phase 3's typed model boundary keeps the public variable-length
        ``chat()`` tuples out of the streaming runtime.
        """
        if return_candidate_evidence and not return_token_nll:
            raise ValueError("candidate evidence requires per-token NLL")
        committed = self._committed_gids()
        gids = committed + ([t] if t not in committed else [])
        px, npatch = self._pixels(gids)
        history = self._derive_history()
        question = self._frame_question(
            t, recall, history, self._active_anticipation()
        )
        total = 0.0
        _t = time.time()
        kv_last = None
        ids = nll = None
        result = None
        evidence_kwargs = (
            {"return_candidate_evidence": True}
            if return_candidate_evidence
            else {}
        )
        for _ in range(self.config.gate.num_runs):
            if return_token_nll:
                result = self.model._score_chat(
                    self.tok, px, question, self.gen_cfg,
                    num_patches_list=list(npatch), history=list(history),
                    return_history=False, check_answer=check_answer,
                    self_check=self_check, visual_features=self._vis(gids),
                    return_token_nll=True,
                    use_kvcache=self.config.memory.kv_enabled,
                    past_key_values=self.verify_kv, past_input_ids=self.verify_ids,
                    **evidence_kwargs)
            else:
                result = self.model._score_chat(
                    self.tok, px, question, self.gen_cfg,
                    num_patches_list=list(npatch), history=list(history),
                    return_history=False, check_answer=check_answer,
                    self_check=self_check, visual_features=self._vis(gids),
                    use_kvcache=self.config.memory.kv_enabled,
                    past_key_values=self.verify_kv, past_input_ids=self.verify_ids)
            total += result.ppl
            ids = result.token_ids
            nll = result.token_nll
            kv_last = result.kv
        if self.config.memory.kv_enabled and kv_last is not None:
            self.verify_kv, self.verify_ids = kv_last
        self.stats.t_ppl += time.time() - _t
        gate_score = ScoreResult(
            ppl=total / self.config.gate.num_runs,
            token_ids=(tuple(int(value) for value in ids)
                       if return_token_nll else None),
            token_nll=(tuple(float(value) for value in nll)
                       if return_token_nll else None),
            kv=kv_last,
        )
        return _ScoreCall(
            gate_score=gate_score,
            model_result=result,
            frame_ids=tuple(int(value) for value in gids),
            visual_feature_keys=(
                self._visual_feature_keys(gids)
                if return_candidate_evidence
                else None
            ),
        )

    def _score(self, t, check_answer, self_check, return_token_nll=False,
               recall=None):
        return self._score_call(
            t, check_answer, self_check, return_token_nll, recall=recall
        ).gate_score

    def _ppl(self, t, check_answer, self_check, return_token_nll=False,
             recall=None):
        """Legacy thin wrapper retained for existing private callers."""
        score = self._score(
            t, check_answer, self_check, return_token_nll, recall=recall
        )
        if return_token_nll:
            return score.ppl, list(score.token_ids or ()), list(score.token_nll or ())
        return score.ppl

    def _generate_call(self, t, recall, capture_generation_policy=False,
                       anticipation=None):
        committed = self._committed_gids()
        gids = committed + ([t] if t not in committed else [])
        px, npatch = self._pixels(gids)
        history = self._derive_history()
        question = self._frame_question(t, recall, history, anticipation)
        _t = time.time()
        cfg = self.gen_cfg
        capture_kwargs = (
            {"capture_generation_policy": True}
            if capture_generation_policy
            else {}
        )
        result = self.model._generate_chat(
            self.tok, px, question, cfg, num_patches_list=list(npatch),
            history=list(history), return_history=True, visual_features=self._vis(gids),
            **capture_kwargs)
        caption = result.response
        self.stats.t_gen += time.time() - _t
        return _GenerationCall(
            caption=caption,
            model_result=result,
            generation_config=cfg,
            frame_ids=tuple(int(value) for value in gids),
            visual_feature_keys=(
                self._visual_feature_keys(gids)
                if capture_generation_policy
                else None
            ),
        )

    def _prepare_generation_call(self, t, recall, anticipation=None):
        """Build the active speak prompt once, before choosing vanilla/spec."""
        committed = self._committed_gids()
        gids = committed + ([t] if t not in committed else [])
        px, npatch = self._pixels(gids)
        history = self._derive_history()
        question = self._frame_question(t, recall, history, anticipation)
        started_at = time.time()
        cfg = self.gen_cfg
        prepared = self.model._prepare_generation_chat(
            self.tok,
            px,
            question,
            cfg,
            num_patches_list=list(npatch),
            history=list(history),
            return_history=True,
            visual_features=self._vis(gids),
        )
        return _PreparedGenerationCall(
            model_prepared=prepared,
            generation_config=cfg,
            frame_ids=tuple(int(value) for value in gids),
            visual_feature_keys=self._visual_feature_keys(gids),
            started_at=started_at,
        )

    def _finish_prepared_generation(self, prepared_call, result):
        self.stats.t_gen += time.time() - prepared_call.started_at
        return _GenerationCall(
            caption=result.response,
            model_result=result,
            generation_config=prepared_call.generation_config,
            frame_ids=prepared_call.frame_ids,
            visual_feature_keys=prepared_call.visual_feature_keys,
        )

    def _generate_prepared_vanilla(self, prepared_call):
        result = self.model._generate_prepared_chat(
            prepared_call.model_prepared,
            capture_generation_policy=False,
        )
        return self._finish_prepared_generation(prepared_call, result)

    def _generate_prepared_temporal(self, prepared_call, **kwargs):
        result = self.model._generate_temporal_prepared_chat(
            prepared_call.model_prepared,
            **kwargs,
        )
        return self._finish_prepared_generation(prepared_call, result)

    def _generate(self, t, recall, anticipation=None):
        return self._generate_call(t, recall, anticipation=anticipation).caption

    def _speak(self, t, recall, anticipation):
        """Vanilla speak; the two-argument form is kept for callers without the oracle."""
        if anticipation is None:
            return self._generate(t, recall)
        return self._generate(t, recall, anticipation)

    # -- TSHM maintenance ------------------------------------------------- #
    def _ctx_frames(self):
        return sum(len(c.frames) for c in self.stm.clips)

    def _compress(self):
        if self.stm.token_count() <= self.stm.l_max:
            return
        # Frames before/after, because compress() reports evicted CLIPS and
        # dropped KV POSITIONS but not peak-end's per-clip frame pruning, which
        # is the part that can thin the active clip the gate is scoring against.
        frames_before = self._ctx_frames()
        evicted, dropped = self.stm.compress()
        lost = frames_before - self._ctx_frames()
        evicted_frames = sum(u.t_end - u.t_start + 1 for u in evicted)
        pruned = max(0, lost - evicted_frames)
        self.context.record_compression(len(evicted), pruned)
        self.stats.evicted += len(evicted)
        self.stats.pruned += pruned
        for u in evicted:
            if not self.config.memory.retrieval_enabled:
                continue
            u.embedding = self._emb(u.caption)
            tag = self.tree.insert(u)
            self._trace("    [compress] evict t=%d-%d '%s' -> %s"
                        % (u.t_start, u.t_end, u.caption[:38], tag))
        if evicted:
            self._trace("    [compress] active=%d tok, tree=%s"
                        % (self.stm.token_count(), self.tree.stats()))
        if dropped:
            self.kv.prune(dropped)

    def _precompute_visual(self):
        if getattr(self, "arrival_mode", False):
            raise RuntimeError("arrival sessions cannot precompute future visual features")
        if not self.config.memory.viscache_enabled:
            return
        if self.vit_cache:
            return
        # Causal streaming: encode each frame independently (batch=1) once on
        # arrival, so a frame embedding never leaks future frames and stays
        # fixed thereafter (prerequisite for a valid LLM KV cache).
        _t = time.time()
        for g in range(len(self.frames_px)):
            px = self.frames_px[g].to(torch.bfloat16).to(self.model.device)
            self.vit_cache[g] = self.model.extract_feature(px)
        self.stats.t_vit = time.time() - _t

    def _vis(self, gids):
        if not self.config.memory.viscache_enabled or not self.vit_cache:
            return None
        return torch.cat([self.vit_cache[g] for g in gids])

    def _visual_feature_keys(self, gids):
        """Stable provenance for the cached per-frame visual features."""
        if not self.config.memory.viscache_enabled or not self.vit_cache:
            return None
        if any(g not in self.vit_cache for g in gids):
            return None
        return tuple(
            "%s:frame:%d:viscache:%d"
            % (self.video_id, g, self.vit_cache_generation)
            for g in gids
        )

    # -- k-ladder gate ----------------------------------------------------- #
    def _context_snapshot(self):
        return self.context.refresh(
            self.stm.token_count(), len(self.stm.clips), self._ctx_frames()
        )

    def _write_rise(self, t, kind, fired, score, reference, decision=None):
        if not self.rise_trace.enabled:
            return None
        return self.rise_trace.write(
            video_id=self.video_id,
            t=t,
            kind=kind,
            fired=fired,
            score=score,
            reference=reference,
            context=self._context_snapshot(),
            decision=decision,
        )

    def _arm_score(self, t, score):
        reference = self.gate.arm(t, score)
        self.context.reset_reference()
        if score.token_ids is not None:
            self._write_rise(t, "birth", True, score, reference)
        return reference

    def _arm_reference(self, t, caption, recall=None):
        with_tokens = self.config.gate.k > 0
        score = self._score(
            t,
            check_answer=caption,
            self_check=True,
            return_token_nll=with_tokens,
            recall=recall,
        )
        return self._arm_score(t, score)

    def _decide_score(self, t, score):
        try:
            decision = self.gate.decide(score)
        except TokenIdentityError as exc:
            self.stats.identity_breaks += 1
            raise RuntimeError(
                "token identity broken at %s t=%d: %d vs %d tokens"
                % (self.video_id, t, exc.actual, exc.expected)
            )
        if self.config.gate.k > 0:
            reference = self.gate.reference
            if reference is None:
                raise RuntimeError("streaming gate lost its reference")
            self._write_rise(
                t, "score", decision.fired, score, reference, decision
            )
        return decision

    def _gate_score_call(self, t, caption, recall=None,
                         return_candidate_evidence=False):
        with_tokens = self.config.gate.k > 0
        call = self._score_call(
            t,
            check_answer=caption,
            self_check=False,
            return_token_nll=with_tokens,
            return_candidate_evidence=return_candidate_evidence,
            recall=recall,
        )
        decision = self._decide_score(t, call.gate_score)
        return call, decision

    def _gate_decision(self, t, caption, recall=None):
        return self._gate_score_call(t, caption, recall)[1]

    def _active_prompt_match(self, score_call, prepared_call):
        """Exact tensor/provenance comparison; hashes are trace-only."""
        scored = score_call.model_result.prepared
        spoken = prepared_call.model_prepared.prepared
        if scored.answer_start_abs is None:
            raise RuntimeError("scored context has no explicit answer start")
        gate_ids = scored.input_ids[:, :scored.answer_start_abs]
        gate_mask = scored.attention_mask[:, :scored.answer_start_abs]
        components = {
            "prompt_ids": bool(torch.equal(gate_ids, spoken.input_ids)),
            "attention_mask": bool(
                torch.equal(gate_mask, spoken.attention_mask)
            ),
            "frames": score_call.frame_ids == prepared_call.frame_ids,
            "num_patches": (
                tuple(scored.num_patches_list)
                == tuple(spoken.num_patches_list)
            ),
            "visual_features": (
                score_call.visual_feature_keys is not None
                and score_call.visual_feature_keys
                == prepared_call.visual_feature_keys
            ),
            "template": str(getattr(self.model, "template", "unknown"))
            == str(getattr(self.model, "template", "unknown")),
        }
        return all(components.values()), components

    @staticmethod
    def _discard_candidate_evidence(score_call):
        model_result = getattr(score_call, "model_result", None)
        if model_result is not None:
            model_result.candidate_evidence = None

    @staticmethod
    def _require_supported_spec_policy(capture, requested_config, prompt_ids=None):
        """Verify that the captured generation policy matches the requested greedy config."""
        policy_key = make_decode_policy_key(capture)
        policy_match, policy_fields = decode_policy_matches(
            requested_config, policy_key, prompt_ids=prompt_ids
        )
        if not policy_match:
            raise RuntimeError(
                "--spec-decode temporal encountered an unsupported actual "
                "generation policy: %r" % policy_fields
            )
        return policy_key

    def _generate_active_spec(self, score_call, prepared_call):
        """Choose exact temporal fusion or a complete prepared vanilla fallback."""
        self.stats.spec_decode_fired += 1
        context_match, context_fields = self._active_prompt_match(
            score_call, prepared_call
        )
        if not context_match:
            if self.config.spec_decode.recall_verify:
                return self._generate_recall_spec(
                    score_call, prepared_call, context_fields
                )
            self.stats.spec_decode_context_fallback += 1
            self._discard_candidate_evidence(score_call)
            self._trace(
                "    [spec] vanilla fallback: prompt_context_mismatch %s"
                % context_fields
            )
            call = self._generate_prepared_vanilla(prepared_call)
            return call

        model_score = score_call.model_result
        evidence = getattr(model_score, "candidate_evidence", None)
        kv_pair = getattr(model_score, "kv", None)
        full_past = None if kv_pair is None else kv_pair[0]
        if (
            evidence is None
            or full_past is None
            or int(evidence.candidate_ids.numel()) == 0
        ):
            self.stats.spec_decode_cache_fallback += 1
            self._discard_candidate_evidence(score_call)
            self._trace(
                "    [spec] vanilla fallback: candidate_or_verification_cache_unavailable"
            )
            call = self._generate_prepared_vanilla(prepared_call)
            return call

        capture = self.model._capture_prepared_generation_policy(
            prepared_call.model_prepared
        )
        try:
            policy_key = self._require_supported_spec_policy(
                capture, prepared_call.generation_config,
                prompt_ids=prepared_call.model_prepared.input_ids,
            )
        except RuntimeError:
            self._discard_candidate_evidence(score_call)
            raise

        scored_tokens = int(evidence.candidate_ids.numel())
        candidate_tokens = scored_tokens
        if policy_key.max_new_tokens is not None:
            candidate_tokens = min(
                candidate_tokens, int(policy_key.max_new_tokens)
            )
        if candidate_tokens <= 0:
            self.stats.spec_decode_cache_fallback += 1
            self._discard_candidate_evidence(score_call)
            call = self._generate_prepared_vanilla(prepared_call)
            return call

        candidate_ids = evidence.candidate_ids[:candidate_tokens]
        candidate_logits = evidence.candidate_logits[:candidate_tokens]
        max_limit_reached = bool(
            policy_key.max_new_tokens is not None
            and candidate_tokens >= policy_key.max_new_tokens
        )
        if candidate_tokens < scored_tokens:
            bonus_logits = evidence.candidate_logits[candidate_tokens]
        else:
            bonus_logits = evidence.bonus_logits
        if max_limit_reached:
            bonus_logits = None
        observation = processed_greedy_prefix_oracle(
            candidate_ids,
            candidate_logits,
            capture.logits_processor,
            eos_token_ids=policy_key.eos_token_ids,
            bonus_logits=bonus_logits,
            initial_input_ids=capture.generation_shadow_ids,
        )

        # Keep only compact token IDs and the already-paid verification cache.
        # The [candidate, vocab] rows are released before q_len=1 continuation.
        compact_candidate_ids = candidate_ids.detach().clone()
        context_len = int(evidence.context_len)
        full_len = int(full_past[0][0].shape[2])
        if full_len < context_len + candidate_tokens:
            self._discard_candidate_evidence(score_call)
            raise RuntimeError(
                "verification cache length %d cannot cover context %d + "
                "candidate %d" % (full_len, context_len, candidate_tokens)
            )
        self._discard_candidate_evidence(score_call)

        self.stats.spec_decode_eligible += 1
        self.stats.spec_decode_proposed_tokens += candidate_tokens
        generation_call = self._generate_prepared_temporal(
            prepared_call,
            verification_past_key_values=full_past,
            candidate_ids=compact_candidate_ids,
            accepted_len=int(observation["target_match_prefix"]),
            correction_id=observation["rejection_target_id"],
            bonus_id=observation["bonus_target_id"],
            accepted_eos=bool(observation["accepted_eos"]),
            context_len=context_len,
            generation_policy=capture,
        )
        generation_call.model_result.temporal_verification = observation
        temporal = generation_call.model_result.temporal_decode
        self.stats.spec_decode_accepted_tokens += int(
            temporal.accepted_tokens
        )
        self.stats.spec_decode_correction_tokens += int(
            temporal.correction_tokens
        )
        self.stats.spec_decode_bonus_tokens += int(temporal.bonus_tokens)
        self.stats.spec_decode_continuation_tokens += int(
            temporal.continuation_tokens
        )
        self.stats.spec_decode_target_steps += int(
            temporal.target_forward_steps
        )
        self._trace(
            "    [spec] accepted=%d/%d correction=%d bonus=%d continuation=%d"
            % (
                temporal.accepted_tokens,
                candidate_tokens,
                temporal.correction_tokens,
                temporal.bonus_tokens,
                temporal.continuation_tokens,
            )
        )
        return generation_call

    def _generate_recall_spec(self, score_call, prepared_call, context_fields):
        """Paid second verification on the true recall context.

        The gate's logits belong to the no-recall context and are discarded
        here; only the committed old caption's token IDs survive as the
        temporal draft.  One block forward over the prepared speak prompt
        re-verifies them on the context vanilla would have prefilled anyway,
        and the identical temporal consumer takes over from there.
        """
        model_score = score_call.model_result
        evidence = getattr(model_score, "candidate_evidence", None)
        if evidence is None or int(evidence.candidate_ids.numel()) == 0:
            self.stats.spec_decode_cache_fallback += 1
            self._discard_candidate_evidence(score_call)
            self._trace(
                "    [spec] vanilla fallback: recall candidate_unavailable"
            )
            call = self._generate_prepared_vanilla(prepared_call)
            return call
        draft_ids = evidence.candidate_ids.detach().clone()
        # The wrong-context gate logits die before the paid forward runs.
        self._discard_candidate_evidence(score_call)

        capture = self.model._capture_prepared_generation_policy(
            prepared_call.model_prepared
        )
        policy_key = self._require_supported_spec_policy(
            capture, prepared_call.generation_config,
            prompt_ids=prepared_call.model_prepared.input_ids,
        )
        candidate_tokens = int(draft_ids.numel())
        if policy_key.max_new_tokens is not None:
            candidate_tokens = min(
                candidate_tokens, int(policy_key.max_new_tokens)
            )
        if candidate_tokens <= 0:
            self.stats.spec_decode_cache_fallback += 1
            call = self._generate_prepared_vanilla(prepared_call)
            return call
        max_limit_reached = bool(
            policy_key.max_new_tokens is not None
            and candidate_tokens >= policy_key.max_new_tokens
        )
        draft_ids = draft_ids[:candidate_tokens]

        verify_evidence, full_past = self.model._verify_prepared_candidate(
            prepared_call.model_prepared, draft_ids
        )
        compact_candidate_ids = verify_evidence.candidate_ids
        candidate_logits = verify_evidence.candidate_logits
        bonus_logits = (
            None if max_limit_reached else verify_evidence.bonus_logits
        )
        context_len = int(verify_evidence.context_len)
        verify_evidence = None
        full_len = int(full_past[0][0].shape[2])
        if full_len < context_len + candidate_tokens:
            raise RuntimeError(
                "recall verification cache length %d cannot cover context %d "
                "+ candidate %d" % (full_len, context_len, candidate_tokens)
            )
        observation = processed_greedy_prefix_oracle(
            compact_candidate_ids,
            candidate_logits,
            capture.logits_processor,
            eos_token_ids=policy_key.eos_token_ids,
            bonus_logits=bonus_logits,
            initial_input_ids=capture.generation_shadow_ids,
        )
        # Release the [candidate, vocab] rows before q_len=1 continuation.
        candidate_logits = None
        bonus_logits = None

        self.stats.spec_recall_eligible += 1
        self.stats.spec_recall_proposed_tokens += candidate_tokens
        generation_call = self._generate_prepared_temporal(
            prepared_call,
            verification_past_key_values=full_past,
            candidate_ids=compact_candidate_ids,
            accepted_len=int(observation["target_match_prefix"]),
            correction_id=observation["rejection_target_id"],
            bonus_id=observation["bonus_target_id"],
            accepted_eos=bool(observation["accepted_eos"]),
            context_len=context_len,
            generation_policy=capture,
        )
        generation_call.model_result.temporal_verification = observation
        temporal = generation_call.model_result.temporal_decode
        self.stats.spec_recall_accepted_tokens += int(
            temporal.accepted_tokens
        )
        self.stats.spec_recall_correction_tokens += int(
            temporal.correction_tokens
        )
        self.stats.spec_recall_bonus_tokens += int(temporal.bonus_tokens)
        self.stats.spec_recall_continuation_tokens += int(
            temporal.continuation_tokens
        )
        self.stats.spec_recall_target_steps += int(
            temporal.target_forward_steps
        )
        self._trace(
            "    [spec] recall-verified accepted=%d/%d correction=%d "
            "bonus=%d continuation=%d (mismatch %s)"
            % (
                temporal.accepted_tokens,
                candidate_tokens,
                temporal.correction_tokens,
                temporal.bonus_tokens,
                temporal.continuation_tokens,
                context_fields,
            )
        )
        return generation_call

    def _oracle_prompt_keys(self, score_call, generation_call):
        scored = score_call.model_result.prepared
        spoken = generation_call.model_result.prepared
        if scored.answer_start_abs is None:
            raise RuntimeError("scored context has no explicit answer start")

        gate_ids = scored.input_ids[:, :scored.answer_start_abs]
        gate_mask = scored.attention_mask[:, :scored.answer_start_abs]
        speak_ids = spoken.input_ids
        speak_mask = spoken.attention_mask
        template_name = str(getattr(self.model, "template", "unknown"))
        gate_key = make_prompt_key(
            session_uid=self.video_id,
            prompt_ids=gate_ids,
            attention_mask=gate_mask,
            frame_ids=score_call.frame_ids,
            num_patches=scored.num_patches_list,
            visual_feature_keys=score_call.visual_feature_keys,
            template_name=template_name,
        )
        speak_key = make_prompt_key(
            session_uid=self.video_id,
            prompt_ids=speak_ids,
            attention_mask=speak_mask,
            frame_ids=generation_call.frame_ids,
            num_patches=spoken.num_patches_list,
            visual_feature_keys=generation_call.visual_feature_keys,
            template_name=template_name,
        )
        _, components = prompt_keys_match(gate_key, speak_key)
        # Hashes are for the JSON trace.  Eligibility uses exact tensor
        # equality in the live process and exact tuple equality for provenance.
        components["prompt_ids"] = bool(torch.equal(gate_ids, speak_ids))
        components["attention_mask"] = bool(
            torch.equal(gate_mask, speak_mask)
        )
        return gate_key, speak_key, all(components.values()), components

    def _write_spec_oracle(self, t, score_call, decision, reference,
                           generation_call, retrieval_used):
        """Observe the fired candidate after vanilla commit and re-arm."""
        if not self.spec_oracle.enabled:
            return None

        model_score = score_call.model_result
        evidence = getattr(model_score, "candidate_evidence", None)
        capture = getattr(
            generation_call.model_result, "generation_policy", None
        )
        gate_key, speak_key, context_match, context_fields = (
            self._oracle_prompt_keys(score_call, generation_call)
        )

        policy_key = None
        policy_match = False
        policy_fields = {}
        if capture is not None:
            policy_key = make_decode_policy_key(capture)
            policy_match, policy_fields = decode_policy_matches(
                generation_call.generation_config, policy_key,
                prompt_ids=generation_call.model_result.prepared.input_ids,
            )

        verification_kv_available = bool(
            getattr(model_score, "kv", None) is not None
            and model_score.kv[0] is not None
        )
        scored_candidate_tokens = (
            0 if evidence is None else int(evidence.candidate_ids.numel())
        )
        candidate_tokens = scored_candidate_tokens
        observation = None
        if evidence is not None and policy_match:
            if policy_key.max_new_tokens is not None:
                candidate_tokens = min(
                    candidate_tokens, policy_key.max_new_tokens
                )
            candidate_ids = evidence.candidate_ids[:candidate_tokens]
            candidate_logits = evidence.candidate_logits[:candidate_tokens]
            # Reaching max_new_tokens ends vanilla generation, so a target
            # bonus is not committable at that boundary.
            max_limit_reached = bool(
                policy_key.max_new_tokens is not None
                and candidate_tokens >= policy_key.max_new_tokens
            )
            if candidate_tokens < scored_candidate_tokens:
                bonus_logits = evidence.candidate_logits[candidate_tokens]
            else:
                bonus_logits = evidence.bonus_logits
            if max_limit_reached:
                bonus_logits = None
            observation = processed_greedy_prefix_oracle(
                candidate_ids,
                candidate_logits,
                capture.logits_processor,
                eos_token_ids=policy_key.eos_token_ids,
                bonus_logits=bonus_logits,
                initial_input_ids=capture.generation_shadow_ids,
            )

        phase1_eligible = bool(
            evidence is not None
            and capture is not None
            and context_match
            and policy_match
            and verification_kv_available
            and candidate_tokens > 0
        )
        fallback_reason = None
        if evidence is None:
            fallback_reason = "candidate_evidence_unavailable"
        elif capture is None:
            fallback_reason = "generation_policy_unavailable"
        elif not policy_match:
            fallback_reason = "decode_policy_mismatch"
        elif not context_match:
            fallback_reason = "prompt_context_mismatch"
        elif not verification_kv_available:
            fallback_reason = "verification_kv_unavailable"
        elif candidate_tokens == 0:
            fallback_reason = "empty_candidate"

        estimated_saved = 0
        if phase1_eligible and observation is not None:
            accepted = int(observation["target_match_prefix"])
            terminal = bool(observation["accepted_eos"])
            maxed = bool(
                policy_key.max_new_tokens is not None
                and candidate_tokens >= policy_key.max_new_tokens
                and observation["all_accepted"]
            )
            estimated_saved = accepted if terminal or maxed else accepted + 1

        observed = observation or {
            "candidate_token_ids": [],
            "processed_target_ids": [],
            "target_match_prefix": None,
            "target_match_fraction": None,
            "all_accepted": None,
            "first_token_rejected": None,
            "accepted_eos": None,
            "min_accepted_margin": None,
            "min_accepted_margin_pos": None,
            "rejected_at": None,
            "rejection_target_id": None,
            "reject_top1_margin": None,
            "bonus_target_id": None,
            "bonus_margin": None,
        }
        record = self.spec_oracle.write(
            video_id=self.video_id,
            frame=int(t),
            gate_fired=True,
            ppl=round(float(decision.ppl), 6),
            gate_threshold=round(float(reference.reference_ppl), 6),
            gate_j=(
                int(decision.locate_j)
                if decision.fired and decision.locate_j is not None
                else None
            ),
            gate_stat=(
                None
                if decision.statistic is None
                else round(float(decision.statistic), 6)
            ),
            scored_candidate_tokens=scored_candidate_tokens,
            candidate_tokens=int(candidate_tokens),
            candidate_token_ids=observed["candidate_token_ids"],
            processed_target_ids=observed["processed_target_ids"],
            target_match_prefix=observed["target_match_prefix"],
            target_match_fraction=observed["target_match_fraction"],
            all_accepted=observed["all_accepted"],
            first_token_rejected=observed["first_token_rejected"],
            accepted_eos=observed["accepted_eos"],
            min_accepted_margin=observed["min_accepted_margin"],
            min_accepted_margin_pos=observed["min_accepted_margin_pos"],
            rejected_at=observed["rejected_at"],
            rejection_target_id=observed["rejection_target_id"],
            reject_top1_margin=observed["reject_top1_margin"],
            bonus_target_id=observed["bonus_target_id"],
            bonus_margin=observed["bonus_margin"],
            gate_prompt_key=gate_key.digest,
            speak_prompt_key=speak_key.digest,
            gate_prompt_ids_digest=gate_key.prompt_ids_digest,
            speak_prompt_ids_digest=speak_key.prompt_ids_digest,
            gate_frame_ids=list(gate_key.frame_ids),
            speak_frame_ids=list(speak_key.frame_ids),
            gate_num_patches=list(gate_key.num_patches),
            speak_num_patches=list(speak_key.num_patches),
            gate_visual_feature_keys=(
                None
                if gate_key.visual_feature_keys is None
                else list(gate_key.visual_feature_keys)
            ),
            speak_visual_feature_keys=(
                None
                if speak_key.visual_feature_keys is None
                else list(speak_key.visual_feature_keys)
            ),
            context_match=bool(context_match),
            context_match_fields=context_fields,
            decode_policy_key=(None if policy_key is None else policy_key.digest),
            logits_processor_key=(
                None if policy_key is None else policy_key.logits_processor_key
            ),
            stopping_key=(
                None if policy_key is None else policy_key.stopping_key
            ),
            policy_match=bool(policy_match),
            policy_match_fields=policy_fields,
            decode_policy=(
                None
                if policy_key is None
                else {
                    "do_sample": policy_key.do_sample,
                    "num_beams": policy_key.num_beams,
                    "repetition_penalty": policy_key.repetition_penalty,
                    "bos_token_id": policy_key.bos_token_id,
                    "eos_token_ids": list(policy_key.eos_token_ids),
                    "max_new_tokens": policy_key.max_new_tokens,
                    # Record a digest and length rather than the full prompt shadow list.
                    "generation_shadow_len": len(
                        policy_key.generation_shadow_ids
                    ),
                    "generation_shadow_digest": hashlib.sha256(
                        repr(policy_key.generation_shadow_ids).encode("utf-8")
                    ).hexdigest(),
                    "processor_classes": list(
                        policy_key.processor_classes
                    ),
                    "stopping_classes": list(policy_key.stopping_classes),
                }
            ),
            retrieval_used=bool(retrieval_used),
            verification_kv_available=verification_kv_available,
            phase1_eligible=phase1_eligible,
            estimated_sequential_steps_saved=int(estimated_saved),
            fallback_reason=fallback_reason,
            context_len=(None if evidence is None else evidence.context_len),
            scored_input_offset=(
                None if evidence is None else evidence.scored_input_offset
            ),
        )
        self.stats.spec_oracle_rows += 1
        self.stats.spec_oracle_eligible += int(phase1_eligible)
        self.stats.spec_oracle_retrieval += int(bool(retrieval_used))
        self.stats.spec_oracle_saved_steps += int(estimated_saved)
        return record

    def _validate_spec_oracle_completeness(self):
        if not self.spec_oracle.enabled:
            return
        expected = max(0, self.stats.decode - 1)
        if self.stats.spec_oracle_rows != expected:
            raise RuntimeError(
                "spec oracle completeness failed for %s: %d rows vs %d fired "
                "decisions" % (
                    self.video_id, self.stats.spec_oracle_rows, expected
                )
            )
        if self.stats.spec_oracle_retrieval != self.stats.retrieval:
            raise RuntimeError(
                "spec oracle retrieval counter failed for %s: %d rows vs %d "
                "session retrievals" % (
                    self.video_id,
                    self.stats.spec_oracle_retrieval,
                    self.stats.retrieval,
                )
            )

    # -- main loop -------------------------------------------------------- #
    def _arrival_pixels(self, pixel_values):
        return pixel_values.to(torch.bfloat16).to(self.model.device)

    def step_arrival(self, released, pixel_values, foreground_start):
        """One arrived frame, preserving the legacy gate/speak/re-arm ordering.

        IO and preprocessing are performed by the caller inside its measured
        foreground unit. This call owns H2D, causal ViT and memory maintenance.
        Only metadata of processed frames is retained in frame_arrivals.
        """
        if not self.arrival_mode:
            raise RuntimeError("step_arrival requires an arrival-mode session")
        a = released.arrival
        if foreground_start < released.actual_release:
            raise ValueError("foreground processing began before frame release")
        t = self.arrival_watermark + 1
        if a.video_id != self.video_id or (t and a.sample_time <= self.frame_arrivals[t - 1].sample_time):
            raise ValueError("out-of-order or wrong-video arrival")
        self.frame_arrivals[t] = a
        self.frame_releases[t] = (released.actual_release, foreground_start)
        self.arrival_watermark = t
        if self.backend.tokens_per_frame is None:
            raise ValueError("single-frame preprocessing did not establish a visual grid")
        pixels = self._arrival_pixels(pixel_values)
        self.frames_px[t] = pixels
        if self.config.memory.viscache_enabled:
            started = time.perf_counter()
            self.vit_cache[t] = self.model.extract_feature(pixels)
            self.stats.t_vit += time.perf_counter() - started
        before = len(self.fires)
        self._init_frame() if t == 0 else self._step_frame(t)
        self._compress()
        keep = {f.t for c in self.stm.clips for f in c.frames}
        for old in set(self.frames_px) - keep:
            del self.frames_px[old]
            self.vit_cache.pop(old, None)
        return len(self.fires) > before

    def run(self, num_frames):
        self._precompute_visual()
        t0 = time.time()
        n = min(num_frames, len(self.frames_px))
        for t in range(n):
            self._init_frame() if t == 0 else self._step_frame(t)
            self._compress()
        self._validate_spec_oracle_completeness()
        self._validate_replay_completeness()
        dt = time.time() - t0
        # Copy the gate's per-video running scale onto the stats so the summary
        # can report what threshold this video actually ran at.
        self.stats.gate_stat_mean = self.gate.scale.mean
        self.stats.gate_stat_sd = self.gate.scale.sd
        self.stats.gate_stat_n = self.gate.scale.n
        return self.stats.summary(
            frames=n,
            seconds=dt,
            tree=self.tree.stats(),
            active_clips=len(self.stm.clips),
            active_tokens=self.stm.token_count(),
            config=self.config,
        )

    def _init_frame(self):
        anticipation = self._anticipate(0)
        if self.config.spec_decode.enabled:
            generation_call = self._generate_call(
                0, None, capture_generation_policy=True,
                anticipation=anticipation,
            )
            self._require_supported_spec_policy(
                generation_call.model_result.generation_policy,
                generation_call.generation_config,
                prompt_ids=generation_call.model_result.prepared.input_ids,
            )
            caption = generation_call.caption
            self.stm.start_clip()
            self.stm.add_frame(t=0, score=0.0, n_tokens=self.backend.tokens_per_frame)
        else:
            self.stm.start_clip()
            self.stm.add_frame(t=0, score=0.0, n_tokens=self.backend.tokens_per_frame)
            caption = self._speak(0, None, anticipation)
        # Pre-existing bug, not stage-2 related: 7f23f56 dropped _account's
        # second (forced-prefix) parameter and fixed _step_frame's call site
        # but missed this one, the only other caller. Any --pro run hit this
        # unconditionally at frame 0, on every backend -- found running this
        # task's A4 verification.
        self._account(caption)
        self.stm.clips[-1].caption = caption
        self._remember_anticipation(anticipation)
        if self.config.gate.recall_in_context:
            self.active_recall = self._freeze_recall(0, caption)
        reference = self._arm_reference(0, caption, self._gate_recall())
        self.stm.clips[-1].frames[0].score = reference.reference_ppl
        self._record_fire(0, caption, online_transcript.BIRTH)
        self.stats.decode += 1
        self._trace(
            "Frame-0 [DECODE] ppl_ref=%.3f | %s"
            % (reference.reference_ppl, caption[:80])
        )

    def _step_frame(self, t):
        cur = self.stm.clips[-1]
        active_caption = cur.caption
        # Captured before _arm_reference() overwrites it: the trace has to name the
        # threshold the frame was actually judged against, not its successor.
        reference = self.gate.reference
        if reference is None:
            raise RuntimeError("streaming gate must be armed before the next frame")
        thr = reference.reference_ppl
        gate_recall = self._gate_recall()
        score_call = None
        if self.spec_oracle.enabled or self.config.spec_decode.enabled:
            score_call, decision = self._gate_score_call(
                t, active_caption, gate_recall, return_candidate_evidence=True
            )
        else:
            decision = self._gate_decision(t, active_caption, gate_recall)
        decision = self._replay_decision(t, decision)

        if decision.fired:
            self._trace_fire_kind(online_transcript.COMMIT)
            self.stm.finalize_clip(cur.caption, self._cap_tokens(cur.caption),
                                   self._emb(cur.caption))
            recall = None
            memory = self.config.memory
            if self.config.gate.recall_in_context:
                # Design B: already retrieved, when this caption was born.
                recall = self.active_recall
                if recall:
                    self.stats.retrieval += 1
            elif len(self.tree) > 0 and memory.retrieval_enabled:
                hits, n_eval = self.tree.retrieve(self._emb(cur.caption),
                                                  k=memory.beam_k)
                gap = memory.recall_min_gap
                if gap > 0:
                    hits = [h for h in hits if self._source_gap(t, h.t_end) >= gap]
                caps = [h.caption for h in hits][: memory.max_recall]
                if caps:
                    recall = " | ".join(caps)
                    self.stats.retrieval += 1
                    self._trace("    [retrieve] %d sims / %d nodes -> %s"
                                % (n_eval, len(self.tree),
                                   " || ".join(c[:26] for c in caps)))
            generation_call = None
            anticipation = self._anticipate(t)
            if self.spec_oracle.enabled:
                generation_call = self._generate_call(
                    t,
                    recall,
                    capture_generation_policy=True,
                    anticipation=anticipation,
                )
                caption = generation_call.caption
            elif self.config.spec_decode.enabled:
                prepared_call = self._prepare_generation_call(
                    t, recall, anticipation
                )
                generation_call = self._generate_active_spec(
                    score_call, prepared_call
                )
                caption = generation_call.caption
            else:
                caption = self._speak(t, recall, anticipation)
            self._account(caption)
            self.stm.start_clip()
            self.stm.add_frame(t=t, score=0.0, n_tokens=self.backend.tokens_per_frame)
            self.stm.clips[-1].caption = caption
            self._remember_anticipation(anticipation)
            if recall:
                self.recall_by_clip[self.stm.clips[-1].clip_id] = recall
            if self.config.gate.recall_in_context:
                self.active_recall = self._freeze_recall(t, caption)
            new_reference = self._arm_reference(t, caption, self._gate_recall())
            self.stm.clips[-1].frames[-1].score = new_reference.reference_ppl
            self._record_fire(t, caption, online_transcript.COMMIT)
            self.recall_used.append(recall)
            self.stats.decode += 1
            if self.spec_oracle.enabled:
                self._write_spec_oracle(
                    t,
                    score_call,
                    decision,
                    reference,
                    generation_call,
                    retrieval_used=bool(recall),
                )
            self._trace("Frame-%d [DECODE] ppl=%.3f %s | %s"
                        % (t, decision.ppl,
                           self._gate_desc(decision.statistic, thr), caption[:80]))
        else:
            if self.config.spec_decode.enabled and score_call is not None:
                self._discard_candidate_evidence(score_call)
            self.stm.add_frame(t=t, score=decision.ppl, n_tokens=self.backend.tokens_per_frame)
            self.stats.silent += 1
            self._trace("Frame-%d [silent] ppl=%.3f %s"
                        % (t, decision.ppl,
                       self._gate_desc(decision.statistic, thr)))

    def _trace_fire_kind(self, kind):
        """Per-frame trace hook; the vLLM session records it."""

    def _record_fire(self, t, caption, kind):
        """Append one delivered event and refold the lines a viewer sees.

        ``kind`` is decided where the text was generated: birth at frame 0,
        commit for a caption generated in a new turn, revise for one that
        replaced the last clip's caption (see online_transcript).
        """
        self.fires.append(online_transcript.FireEvent(t=t, text=caption, kind=kind))
        if kind == online_transcript.REVISE:
            self.stats.revised += 1
        self.narration = online_transcript.fold(self.fires)
        self.stats.delivered = len(self.narration)

    def _account(self, caption):
        """Token bookkeeping: the caption the model ended up with.

        Kept here rather than derived afterwards from the dump because the
        caption is only in scope at this moment.
        """
        self.stats.account_caption(self._cap_tokens(caption))

    def _gate_desc(self, stat, thr):
        if self.config.gate.k <= 0:
            return "vs %.3f*%.2f" % (thr, self.config.gate.alpha)
        return "stat=%s vs theta=%.3f" % (
            "n/a" if stat is None else "%.3f" % stat,
            self.config.gate.theta,
        )


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="./")
    p.add_argument("--video", default="../assets/videos/HPtIGhOsViM.mp4")
    p.add_argument("--num-segments", type=int, default=64)
    p.add_argument("--num-frames", type=int, default=0)
    p.add_argument("--sample-fps", type=float, default=1.0)
    add_streaming_arguments(p, StreamingProfile.DEMO)
    args = p.parse_args()
    apply_pro_preset(args)
    validate_config(args, parser=p)
    resolve_backend_args(p, args)
    return args


def main():
    args = build_args()
    config = streaming_config_from_args(args)
    rise_trace = RiseTraceSink(config.dump_rise, failure_policy="raise")
    spec_oracle = SpecOracleSink(
        config.spec_oracle.path, failure_policy="raise"
    )
    backend = make_backend(args.backend, args.model_path, device="cuda",
                           max_pixels=args.max_pixels,
                           tokens_per_frame=args.tokens_per_frame)
    tok, model = backend.tokenizer, backend.model
    gen_cfg = dict(temperature=0.0, max_new_tokens=args.max_new_tokens,
                   top_p=0.1, num_beams=1, repetition_penalty=1.05)
    frames_px = load_video(args.video, max_num=args.max_num,
                           num_segments=args.num_segments,
                           sample_fps=args.sample_fps)
    n = args.num_frames or len(frames_px)
    mode = "LiveStarPro" if args.pro else "LiveStar (base)"
    print("== %s | %d frames | L_max=%d alpha=%.2f | retrieval=%s gap=%d kv=%s ==" %
          (mode, n, args.l_max, args.alpha, (not args.no_retrieval),
           args.recall_min_gap, args.kv))
    with torch.no_grad():
        session_kwargs = dict(config=config, rise_trace=rise_trace, backend=backend)
        if config.spec_oracle.enabled:
            session_kwargs["spec_oracle"] = spec_oracle
        sess = StreamingSession(
            model, tok, gen_cfg, frames_px, args,
            **session_kwargs,
        )
        summary = sess.run(n)
    print("\n== SUMMARY ==")
    for k, v in summary.items():
        print("  %-14s %s" % (k, v))
    print("\n== NARRATION (spoken moments) ==")
    for u in sess.narration:
        marker = "" if u.n_revisions == 0 else (
            " (revised x%d, ->t=%d)" % (u.n_revisions, u.t_final)
        )
        print("  t=%-3d %s%s" % (u.t_start, u.text, marker))


if __name__ == "__main__":
    main()
