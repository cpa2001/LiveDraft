"""Small vLLM bridge: reuse gate/STM/arrival ordering, submit blocking chunks.

Each chunk is a normal engine request, never an engine scheduler extension.
Resubmission keeps exact generated IDs. Greedy decoding and repetition penalty
are used; sampled resume and HF-style request KV handles are not implemented.
"""
from dataclasses import replace
from types import SimpleNamespace
import time

from streaming_infer import StreamingSession, _ScoreCall, _GenerationCall, TASK_PROMPT
from streaming_gate import ScoreResult
from streaming_cot import ThoughtCoordinator, COT_PROMPT
from streaming_planner import PlannerTask, PlannerSnapshot, snapshot_blueprint
from revise import temporal_evidence


def _tokens_for_grid(grid_h, grid_w):
    """Same count as ``backends.qwen3vl_frames.tokens_for_grid``.

    Kept local so this module imports on interpreters without ``qwen2_vl``.
    """
    return int(grid_h) * int(grid_w) // 4


class VLLMArrivalSession(StreamingSession):
    def __init__(self, engine, args, config, clock, replay_fires=None,
                 task_prompt=None):
        if (config.memory.retrieval_enabled or config.spec_decode.enabled
                or config.spec_oracle.enabled or config.gate.recall_in_context):
            raise ValueError("vLLM arrival supports retrieval/spec/oracle off")
        self.engine, self.clock = engine, clock
        if config.gate.max_silence_seconds and (
                getattr(engine, "model_kind", None) != "qwen35" or config.gate.k != 1
                or config.gate.normalised
                or getattr(args, "cot_mode", "off") != "off"
                or getattr(args, "planner_mode", "off") != "off" or replay_fires is not None):
            raise ValueError("max silence needs plain Qwen3.5 top-1 arrival, CoT/planner/replay off")
        backend = SimpleNamespace(model=engine, tokenizer=engine.tokenizer,
            tokens_per_frame=None, loader=SimpleNamespace(grid=None),
            word_start_ids=engine.tokenizer.word_start_ids,
            special_ids=engine.tokenizer.special_ids)
        # This flag controls the HF feature-tensor dictionary. Engine-owned
        # multimodal processing/cache settings are recorded separately.
        config = replace(config, memory=replace(config.memory, viscache_enabled=False))
        super().__init__(engine, engine.tokenizer, {"max_new_tokens": args.max_new_tokens},
                         {}, args, config=config, backend=backend, arrival_mode=True,
                         replay_fires=replay_fires, task_prompt=task_prompt)
        self.current_trace = {}
        self.planner = None
        self.temporal_enabled = getattr(args, "vllm_spec_decode", "off") == "temporal"
        self.public_history_enabled = getattr(args, "history_session", "inference") in ("public", "public-clip")
        self._temporal_caption_ids = ()
        if self.temporal_enabled:
            if not 1 <= args.max_new_tokens <= 512:
                raise ValueError("temporal decoding requires a 1..512 token budget")
            if (getattr(engine, "model_kind", None) not in ("instruct", "qwen35", "internvl3", "livestar_vllm")
                    or getattr(args, "cot_mode", "off") != "off"):
                raise ValueError("temporal decoding requires Qwen3-VL Instruct, Qwen3.5, InternVL3 or LiveStar-8B, CoT off")
            if not engine.server_info.get("capabilities", {}).get("temporal_spec_v1"):
                raise ValueError("server does not support temporal_spec_v1")

    def _arrival_pixels(self, frame):
        return frame

    def step_arrival(self, released, frame, foreground_start):
        if self.backend.loader.grid not in (None, frame.grid):
            raise ValueError("a video's visual grid changed")
        self.backend.loader.grid = frame.grid
        # A frame that knows its own cost says so (LiveStar-8B: ToMe leaves 16 of
        # the grid's 256); otherwise the grid decides, as it always has.
        self.backend.tokens_per_frame = (getattr(frame, "tokens", None)
                                         or _tokens_for_grid(*frame.grid))
        return super().step_arrival(released, frame, foreground_start)

    def _emb(self, text):
        # No retrieval consumes these embeddings. STM pruning/eviction only
        # uses frame scores, clip ordering and token counts.
        return None

    def _request_context(self, t, recall=None, anticipation=None):
        gids = self._committed_gids()
        if t not in gids:
            gids += [t]
        if any(g > self.arrival_watermark for g in gids):
            raise ValueError("request crossed the processed evidence watermark")
        history = self._derive_history()
        return gids, history, self._frame_question(t, recall, history, anticipation)

    def _score_call(self, t, check_answer, self_check, return_token_nll=False,
                    return_candidate_evidence=False, recall=None):
        if return_candidate_evidence:
            raise ValueError("vLLM bridge does not implement speculative evidence")
        started = time.perf_counter()
        gids, history, question = self._request_context(t, recall)
        prompt = self.engine.prepare(history, question, [self.frames_px[g] for g in gids],
                                     caption=check_answer, self_check=self_check)
        result = self.engine.score(prompt)
        elapsed = time.perf_counter() - started
        self.stats.t_ppl += elapsed
        stage = "rearm" if self_check else "gate"
        self.current_trace.setdefault("stage_seconds", {})[stage] = elapsed
        self.current_trace[stage + "_context_tokens"] = len(prompt.expected_ids)
        self.current_trace[stage + "_cache_fallback"] = result["cache_fallback"]
        if not self_check:
            self.current_trace["gate_done"] = self.clock.now()
        score = ScoreResult(ppl=result["ppl"], token_ids=tuple(result["token_ids"]),
                            token_nll=tuple(result["token_nll"]), kv=None)
        return _ScoreCall(score, SimpleNamespace(**result), tuple(gids), None)

    def _gate_decision(self, *args, **kwargs):
        decision = super()._gate_decision(*args, **kwargs)
        frac = None
        token_id = None
        if decision.locate_j is not None and decision.locate_n:
            frac = float(decision.locate_j) / float(decision.locate_n)
        if (
            decision.locate_i is not None
            and decision.token_ids
            and 0 <= decision.locate_i < len(decision.token_ids)
        ):
            token_id = int(decision.token_ids[decision.locate_i])
        self.current_trace.update(
            natural_gate_fire=decision.fired,
            gate_statistic=decision.statistic,
            gate_ppl=decision.ppl,
            gate_theta=decision.theta_eff,
            gate_locate_i=decision.locate_i,
            gate_locate_j=decision.locate_j,
            gate_locate_n=decision.locate_n,
            gate_locate_j_frac=frac,
            gate_locate_token_id=token_id,
        )
        limit = self.config.gate.max_silence_seconds
        if limit:
            t = args[0] if args else kwargs["t"]
            reference_t = self.gate.reference.t0
            age = self._source_gap(t, reference_t)
            forced = not decision.fired and age >= limit
            self.current_trace.update(gate_max_silence_seconds=limit,
                gate_caption_age_source_seconds=age, gate_last_caption_frame=reference_t,
                gate_forced_fire=forced,
                gate_fire_reason="natural" if decision.fired else ("max_silence" if forced else "silent"))
            if forced:
                decision = replace(decision, fired=True)
        return decision

    def _generate_call(self, t, recall, capture_generation_policy=False, anticipation=None):
        if capture_generation_policy:
            raise ValueError("vLLM bridge does not expose HF generation policies")
        self.current_trace["fire_decision"] = self.clock.now()
        if self.planner is not None:
            self.current_trace["planner_fire_check"] = self.planner.before_fire(self, t)
        thought = getattr(self.planner, "current_thought", ())
        started = time.perf_counter()
        gids, history, question = self._request_context(t, recall, anticipation)
        extra = {"thought_ids": thought} if thought else {}
        prompt = self.engine.prepare(history, question, [self.frames_px[g] for g in gids], **extra)
        generation_extra = {}
        if self.temporal_enabled and self._temporal_caption_ids:
            generation_extra["temporal_draft_ids"] = self._temporal_caption_ids
        result = self.engine.generate(prompt, self.gen_cfg["max_new_tokens"], **generation_extra)
        if self.temporal_enabled or self.public_history_enabled:
            evidence = (temporal_evidence(self._temporal_caption_ids, result,
                        self.gen_cfg["max_new_tokens"]) if generation_extra else None)
            self.current_trace["revise_evidence"] = dict(
                reason="scored" if evidence else ("birth" if not self.fires else "spec_disabled"),
                ratio=evidence["target_match_fraction"] if evidence else None,
                evidence=evidence)
            self._temporal_caption_ids = tuple(result.get("raw_token_ids", result["token_ids"])[:512])
            self.current_trace["temporal_spec"] = result.get("speculative_decoding")
        elapsed = time.perf_counter() - started
        self.stats.t_gen += elapsed
        self.current_trace.setdefault("stage_seconds", {})["answer"] = elapsed
        self.current_trace.update(answer_context_tokens=len(prompt.expected_ids),
            answer_cot_tokens=len(thought), answer_tokens=len(result["token_ids"]),
            answer_hit_cap=result["finish_reason"] == "length",
            whole_caption_ready=self.clock.now(), first_visible_token_ready=None)
        return _GenerationCall(result["text"], SimpleNamespace(response=result["text"]),
                               self.gen_cfg, tuple(gids), None)

    def _trace_fire_kind(self, kind):
        self.current_trace["fire_kind"] = kind

    def _record_fire(self, *args, **kwargs):
        super()._record_fire(*args, **kwargs)
        self.current_trace["delivery_time"] = self.clock.now()


class VLLMThinkingTask(PlannerTask):
    def __init__(self, engine, snapshot, cap, chunk_tokens, max_context_tokens=None):
        super().__init__(engine, snapshot, think_cap=cap, plan_cap=0,
                         max_context_tokens=max_context_tokens)
        self.chunk_tokens = chunk_tokens

    def _chunk(self):
        snapshot = self.snapshot
        prompt = self.model.prepare(list(snapshot.history), snapshot.question,
                                    snapshot.pixels, native_thinking=True,
                                    thought_ids=self.think_ids)
        self.prefill_tokens = len(prompt.expected_ids)
        remaining = self.think_cap - self.think_tokens
        if self.max_context_tokens is not None and self.prefill_tokens + remaining > self.max_context_tokens:
            self.cancel("unsupported_context")
            return
        result = self.model.generate(prompt, min(self.chunk_tokens, remaining), thinking=True)
        self.think_ids.extend(result["body_ids"])
        self.think_tokens += len(result["token_ids"])
        if result["natural_close"]:
            self.phase, self.reason = "READY", "natural_think_close"
        elif self.think_tokens >= self.think_cap:
            self.phase, self.reason = "READY", "forced_token_cap"
        else:
            self.phase = "THINK"

    def prefill(self):
        if self.phase != "PREFILL":
            raise RuntimeError("thinking chunk already started")
        self.unit_counts["prefill"] += 1
        self._chunk()

    def decode_one(self):
        if self.phase != "THINK":
            raise RuntimeError("thinking chunk is not active")
        self.unit_counts["decode"] += 1
        self._chunk()


class VLLMThoughtCoordinator(ThoughtCoordinator):
    def __init__(self, *args, chunk_tokens=8, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunk_tokens = chunk_tokens

    def _new_task(self, session):
        data = snapshot_blueprint(session, self.manifest_hash, COT_PROMPT)
        gids = session._committed_gids()
        snapshot = PlannerSnapshot(data["snapshot_id"], data["video_id"], data["frame_id"],
            self.manifest_hash, data["caption_epoch"], data["source_seconds"],
            data["observed_until"], tuple(tuple(h) for h in data["history"]),
            tuple(session.frames_px[g] for g in gids), (), tuple(data["grid"]), COT_PROMPT)
        return VLLMThinkingTask(self.model, snapshot, self.config.think_max_new_tokens,
                               self.chunk_tokens, self.profile["max_context_tokens"])
