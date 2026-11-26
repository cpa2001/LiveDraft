"""Historical campaign readers and merge/metric helpers.

Execution routes and queue builders were retired in the LiveDraft refactor.
Old semantic fields stay here solely to validate archived result provenance.
"""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from evaluate.common import paths

from evaluate.common.eval_infer_result import _load_ground_truth_segments


DEFAULT_GT = str(paths.OMNISTAR_ROOT / "RNG_task_eval.txt")
DEFAULT_EVAL_JSONL = str(paths.OMNISTAR_ROOT / "RNG_task_eval.jsonl")
JSONL_ARTIFACTS = (
    "online_eval_result.jsonl",
    "delivered_wall.jsonl",
    "video_summary.jsonl",
    "engine_calls.jsonl",
    "wm_trace.jsonl",
    "decision_log.jsonl",
    "frame_trace.jsonl",
    "canonical_b_fires.jsonl",
)
REQUIRED_SHARD_FILES = (
    "run_config.json",
    "online_eval_result.jsonl",
    "video_summary.jsonl",
    "engine_calls.jsonl",
    "summary.json",
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def read_campaign(campaign_dir):
    """A campaign.json read back. Its root was recorded as an absolute path inside some
    checkout; point it, like any recorded results path, at where the results live now."""
    campaign = read_json(Path(campaign_dir) / "campaign.json")
    campaign["root"] = str(paths.resolve_recorded(campaign["root"]))
    return campaign


def redirect_jobs(jobs):
    """Recorded job output directories -> where they live now (see read_campaign)."""
    for job in jobs:
        if job.get("out_dir"):
            job["out_dir"] = str(paths.resolve_recorded(job["out_dir"]))
    return jobs


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_ids(path, video_ids):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(vid + "\n" for vid in video_ids))
    return path


def full200_ids(eval_jsonl=DEFAULT_EVAL_JSONL):
    ids = []
    seen = set()
    for row in read_jsonl(eval_jsonl):
        vid = Path(row["image"][0]).parent.name
        if vid in seen:
            raise ValueError("duplicate video id in eval jsonl: " + vid)
        seen.add(vid)
        ids.append(vid)
    if len(ids) != 200:
        raise ValueError("expected 200 unique videos, got %d" % len(ids))
    return ids


def remaining160_ids(full_ids, quality40_ids):
    keep = set(quality40_ids)
    missing = keep - set(full_ids)
    if missing:
        raise ValueError("quality40 ids absent from full200: " + ", ".join(sorted(missing)))
    return [vid for vid in full_ids if vid not in keep]


def shard_ids(video_ids, size=40):
    return [list(video_ids[i:i + size]) for i in range(0, len(video_ids), size)]


def _nonempty_times(record):
    times = []
    for fire in record.get("fires") or []:
        text = (fire.get("caption") or "").strip()
        if not text:
            continue
        source = fire.get("source_seconds")
        if source is None:
            raise ValueError("fire missing source_seconds")
        times.append(float(source))
    return sorted(times)


def _cursor_metrics(segments, times):
    prediction_idx = 0
    diffs_first, diffs_cum, redun, cover = [], [], [], []
    hits = 0
    for start, end, _caption in segments:
        matched = []
        temp = prediction_idx
        while temp < len(times):
            pred = times[temp]
            if start <= pred <= end:
                matched.append(pred)
                prediction_idx = temp + 1
                temp += 1
            elif pred > end:
                break
            else:
                prediction_idx = temp + 1
                temp += 1
        if matched:
            diffs_first.append(matched[0] - start)
            diffs_cum.append(sum(pred - start for pred in matched))
            cover.append(1.0)
            hits += 1
        else:
            diffs_first.append(end - start)
            diffs_cum.append(end - start)
            cover.append(0.0)
        redun.append(abs(1 - len(matched)))
    n = len(segments)
    return {
        "TimDiff_released": sum(diffs_first) / n,
        "TimDiff_paper": sum(diffs_cum) / n,
        "TimRedun": sum(redun) / n,
        "TimCover": sum(cover) / n,
        "n_responses": len(times),
        "n_segments": n,
        "n_hits": hits,
    }


def score_append_only_records(records, gt_path, selected=None):
    segments = _load_ground_truth_segments(gt_path)
    if selected is None:
        selected = [row["video_id"] for row in records]
    by_id = {row["video_id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate video_id in append-only records")
    missing = [vid for vid in selected if vid not in by_id]
    if missing:
        raise ValueError("incomplete video set: " + ", ".join(missing))
    per_video = []
    fractional = 0
    for vid in selected:
        record = by_id[vid]
        schema = record.get("schema")
        if schema not in ("append_only_utterances_v1", "source_seconds_emissions_v1"):
            raise ValueError("append-only Tim* refuses non-WM schema")
        segs = segments.get(vid)
        if not segs:
            raise ValueError("ground truth did not cover " + vid)
        times = _nonempty_times(record)
        fractional += sum(not float(t).is_integer() for t in times)
        row = {"video_id": vid, **_cursor_metrics(segs, times)}
        row["TimDiff_first_match"] = row["TimDiff_released"]
        per_video.append(row)
    n = len(per_video)
    summary = {
        "n_videos": n,
        "n_segments": sum(row["n_segments"] for row in per_video),
        "fractional_timestamps": fractional,
        "avg_responses_per_video": sum(row["n_responses"] for row in per_video) / n,
        "TimDiff_released": sum(row["TimDiff_released"] for row in per_video) / n,
        "TimDiff_first_match": sum(row["TimDiff_released"] for row in per_video) / n,
        "TimDiff_paper": sum(row["TimDiff_paper"] for row in per_video) / n,
        "TimRedun": sum(row["TimRedun"] for row in per_video) / n,
        "TimCover": sum(row["TimCover"] for row in per_video) / n,
    }
    return {
        "schema": "wm_append_only_tim_v2",
        "stream": "fire_source_seconds",
        "note": "Tim* on nonempty fire source_seconds from append_only_utterances_v1 or source_seconds_emissions_v1; SemCor/SumFluen still use archived utterances; exact source seconds, no integer rounding; not legacy score_rng.py",
        "gt": str(Path(gt_path).resolve()),
        "summary": summary,
        "per_video": per_video,
    }


def score_append_only_tim(arm_dir, gt_path=DEFAULT_GT, selected=None):
    arm_dir = Path(arm_dir)
    records = read_jsonl(arm_dir / "online_eval_result.jsonl")
    config_path = arm_dir / "run_config.json"
    if selected is None and config_path.is_file():
        selected = read_json(config_path).get("selected_videos")
    return score_append_only_records(records, gt_path, selected=selected)


def campaign_subset_ids(campaign, subset):
    if subset == "full200":
        return None
    if subset == "quality40":
        return list(campaign["quality40"])
    if subset == "remaining160":
        return list(campaign["remaining160"])
    raise ValueError("unknown subset: " + subset)


def rows_for_videos(rows, selected=None):
    if selected is None:
        return list(rows)
    keep = set(selected)
    return [row for row in rows if row.get("video_id") in keep]


def p090_reference_name(arm):
    if arm.endswith("_p090") or "_p090_" in arm:
        return None
    parts = arm.split("_")
    if not parts:
        return None
    return parts[0] + "_p090"


def public_stream_diff(arm_dir, ref_dir, selected=None):
    left = {row["video_id"]: row for row in read_jsonl(Path(arm_dir) / "online_eval_result.jsonl")}
    right = {row["video_id"]: row for row in read_jsonl(Path(ref_dir) / "online_eval_result.jsonl")}
    ids = list(selected) if selected is not None else [row["video_id"] for row in read_jsonl(Path(arm_dir) / "online_eval_result.jsonl")]
    missing = [vid for vid in ids if vid not in left or vid not in right]
    if missing:
        raise ValueError("public-stream compare missing videos: " + ", ".join(missing[:8]))

    def visible(record):
        rows = []
        for utt in record.get("utterances") or []:
            if not (utt.get("text") or "").strip():
                continue
            wall = utt.get("first_commit_wall")
            rows.append((
                utt.get("text") or "",
                float(utt["first_commit_source"]),
                None if wall is None else float(wall),
            ))
        return rows

    text_different = 0
    source_different = 0
    wall_different = 0
    for vid in ids:
        a, b = visible(left[vid]), visible(right[vid])
        if [text for text, _source, _wall in a] != [text for text, _source, _wall in b]:
            text_different += 1
        if [source for _text, source, _wall in a] != [source for _text, source, _wall in b]:
            source_different += 1
        if [wall for _text, _source, wall in a] != [wall for _text, _source, wall in b]:
            wall_different += 1
    n = len(ids) or 1
    return {
        "reference": Path(ref_dir).name,
        "n_videos": len(ids),
        "text_different": text_different,
        "source_time_different": source_different,
        "wall_time_different": wall_different,
        "text_different_rate": text_different / n,
        "source_time_different_rate": source_different / n,
        "wall_time_different_rate": wall_different / n,
    }


def cost_descriptives(arm_dir, selected=None):
    rows = rows_for_videos(read_jsonl(Path(arm_dir) / "video_summary.jsonl"), selected)

    def kind_seconds(row, kind):
        block = (row.get("engine_calls_by_kind") or {}).get(kind) or {}
        return float(block.get("seconds") or 0.0)

    return {
        "executor_service_seconds": sum(float(row.get("executor_service_seconds") or 0.0) for row in rows),
        "wm_seconds": sum(float(row.get("wm_seconds") or 0.0) for row in rows),
        "score_seconds": sum(kind_seconds(row, "score") for row in rows),
        "caption_seconds": sum(kind_seconds(row, "answer") for row in rows),
        "max_backlog": max((row.get("max_backlog") or 0) for row in rows) if rows else 0,
        "engine_prefill_decode_split": "unavailable",
        "foreground_next_arrival_misses": sum(int(row.get("foreground_next_arrival_misses") or 0) for row in rows),
        "n_videos": len(rows),
    }


def _value_stats(values):
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None}
    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }


def delay_descriptives(arm_dir, selected=None):
    source_delays = []
    wall_birth = []
    wall_speak = []
    for record in rows_for_videos(read_jsonl(Path(arm_dir) / "online_eval_result.jsonl"), selected):
        for utt in record.get("utterances") or []:
            if not (utt.get("text") or "").strip():
                continue
            if utt.get("born_source") is not None:
                source_delays.append(float(utt["first_commit_source"]) - float(utt["born_source"]))
            if utt.get("born_wall") is not None and utt.get("first_commit_wall") is not None:
                wall_birth.append(float(utt["first_commit_wall"]) - float(utt["born_wall"]))
            if utt.get("finalized_wall") is not None and utt.get("first_commit_wall") is not None:
                wall_speak.append(float(utt["finalized_wall"]) - float(utt["first_commit_wall"]))
    return {
        "source_birth_to_first_public": _value_stats(source_delays),
        "wall_birth_to_first_public": _value_stats(wall_birth),
        "wall_first_public_to_finalize": _value_stats(wall_speak),
    }


def finalize_reason_counts(arm_dir, selected=None):
    counts = defaultdict(int)
    truncated = 0
    n_utt = 0
    for record in rows_for_videos(read_jsonl(Path(arm_dir) / "online_eval_result.jsonl"), selected):
        for utt in record.get("utterances") or []:
            if not (utt.get("text") or "").strip():
                continue
            n_utt += 1
            counts[utt.get("finalize_reason") or "unknown"] += 1
            if utt.get("final_truncated"):
                truncated += 1
    return {"n_utterances": n_utt, "reasons": dict(counts), "final_truncated": truncated}


def legacy_score_rng_forbidden(pred_path):
    for row in read_jsonl(pred_path):
        if row.get("schema") == "append_only_utterances_v1" or row.get("legacy_matcher_compatible") is False:
            raise ValueError("score_rng cannot read append-only WM outputs; use score_append_only_tim")
    raise ValueError("score_rng is not used by the probability-window analyzer")


def semantic_config(run_config):
    args = run_config.get("args") or {}
    wm = run_config.get("wm_config") or args.get("wm_config") or {}
    return {
        "backend": args.get("backend") or "qwen3vl",
        "manifest_hash": run_config.get("manifest_hash"),
        "wm_window_policy": run_config.get("wm_window_policy") or args.get("wm_window_policy"),
        "task_prompt": run_config.get("task_prompt"),
        "sfa_causal_archive_policy": run_config.get("sfa_causal_archive_policy"),
        "gate_theta": args.get("gate_theta"),
        "plain_gate_max_silence_seconds": args.get("gate_max_silence_seconds", 0.0),
        "revise_min_frac": args.get("revise_min_frac"),
        "commit_n_threshold": args.get("commit_n_threshold"),
        "silent_commit_n_threshold": args.get("silent_commit_n_threshold"),
        "token_verify_revise": args.get("token_verify_revise", False),
        "accepted_prefix_extension": args.get("accepted_prefix_extension", False),
        "native_boundary_gate": args.get("native_boundary_gate", False),
        "b_triggered_native_revise": args.get("b_triggered_native_revise", False),
        "hidden_draft": args.get("hidden_draft", False),
        "hidden_draft_rebase": args.get("hidden_draft_rebase", False),
        "hidden_draft_current_evidence": args.get("hidden_draft_current_evidence", False),
        "hidden_draft_text_novelty_model": args.get("hidden_draft_text_novelty_model"),
        "hidden_draft_text_novelty_birth": args.get("hidden_draft_text_novelty_birth", False),
        "hidden_draft_text_novelty_int8": args.get("hidden_draft_text_novelty_int8", False),
        "hidden_draft_text_novelty_park_birth": args.get("hidden_draft_text_novelty_park_birth", False),
        "hidden_draft_visual_witness": args.get("hidden_draft_visual_witness", False),
        "hidden_draft_relative_rise": args.get("hidden_draft_relative_rise", False),
        "caption_token_policy": (run_config.get("caption_token_policy", "caption_with_eos_v1")
                                 if args.get("hidden_draft_relative_rise", False) else None),
        "hidden_draft_anchor_delta": args.get("hidden_draft_anchor_delta", False),
        "hidden_draft_current_score": args.get("hidden_draft_current_score", False),
        "hidden_draft_renew_after_delivery": args.get("hidden_draft_renew_after_delivery", False),
        "hidden_draft_public_anchor": args.get("hidden_draft_public_anchor", False),
        "hidden_draft_reset_duplicate": args.get("hidden_draft_reset_duplicate", False),
        "hidden_draft_score_no_public": args.get("hidden_draft_score_no_public", False),
        "hidden_draft_public_target": args.get("hidden_draft_public_target", False),
        "hidden_draft_local_novelty": args.get("hidden_draft_local_novelty", False),
        "hidden_draft_event_delta": args.get("hidden_draft_event_delta", False),
        "public_caption_sentence_commit": args.get("public_caption_sentence_commit", False),
        "public_caption_sentence_commit_policy": (
            run_config.get("public_caption_sentence_commit_policy", "keep_last_before_verify_v1")
            if args.get("public_caption_sentence_commit", False) else None),
        "public_caption_stale_fire_archive": args.get("public_caption_stale_fire_archive", False),
        "public_caption_current_context": args.get("public_caption_current_context", False),
        "token_revise_single_state": args.get("token_revise_single_state", False),
        "token_revise_current_frame_gate": args.get("token_revise_current_frame_gate", False),
        "token_revise_two_frame_gate": args.get("token_revise_two_frame_gate", False),
        "token_revise_alternative_argmax_gate": args.get("token_revise_alternative_argmax_gate", False),
        "token_revise_chronological_history": args.get("token_revise_chronological_history", False),
        "token_revise_exclude_target_history": args.get("token_revise_exclude_target_history", False),
        "token_revise_native_recent_frames": args.get("token_revise_native_recent_frames", 0),
        "token_revise_native_since_public": args.get("token_revise_native_since_public", False),
        "token_revise_shared_context": args.get("token_revise_shared_context", False),
        "token_revise_shared_reference": args.get("token_revise_shared_reference", False),
        "token_revise_recent_context": args.get("token_revise_recent_context", False),
        "token_revise_current_text_context": args.get("token_revise_current_text_context", False),
        "token_revise_gate_cache": args.get("token_revise_gate_cache", False),
        "token_revise_static_gate_cache": args.get("token_revise_static_gate_cache", False),
        "token_revise_gate_nll_only": args.get("token_revise_gate_nll_only", False),
        "token_revise_running_min_reference": args.get("token_revise_running_min_reference", False),
        "token_revise_nll_rise_prefix": args.get("token_revise_nll_rise_prefix", False),
        "token_revise_draft_memory": args.get("token_revise_draft_memory", False),
        "token_revise_history_prefix": args.get("token_revise_history_prefix", False),
        "token_revise_event_once": args.get("token_revise_event_once", False),
        "token_revise_post_archive_incremental": args.get("token_revise_post_archive_incremental", False),
        "token_revise_post_archive_incremental_v2": args.get("token_revise_post_archive_incremental_v2", False),
        "token_revise_post_archive_incremental_v3": args.get("token_revise_post_archive_incremental_v3", False),
        "token_revise_early_commit_frac": args.get("token_revise_early_commit_frac"),
        "token_revise_sfa_same_frame": args.get("token_revise_sfa_same_frame", False),
        "token_revise_online_question_prefix": args.get("token_revise_online_question_prefix"),
        "token_revise_online_question_active_only": args.get("token_revise_online_question_active_only", False),
        "token_revise_autonomous_local_question": args.get("token_revise_autonomous_local_question", False),
        "token_revise_local_question_after_archive": args.get("token_revise_local_question_after_archive", False),
        "token_revise_first_crossing": args.get("token_revise_first_crossing", False),
        "token_revise_suffix_total_budget": args.get("token_revise_suffix_total_budget", 64),
        "token_revise_replace_active": args.get("token_revise_replace_active", False),
        "token_revise_argmax_route_frac": args.get("token_revise_argmax_route_frac"),
        "token_revise_argmax_route_policy": run_config.get("token_revise_argmax_route_policy"),
        "token_revise_argmax_repeat_task": args.get("token_revise_argmax_repeat_task", False),
        "token_revise_argmax_repeat_task_policy": run_config.get("token_revise_argmax_repeat_task_policy"),
        "token_revise_revision_task": args.get("token_revise_revision_task", False),
        "token_revise_reuse_correction": args.get("token_revise_reuse_correction", False),
        "token_revise_prefix_logprob_margin": args.get("token_revise_prefix_logprob_margin", 0.0),
        "token_revise_action_detail": args.get("token_revise_action_detail", False),
        "token_revise_action_detail_after_birth": args.get("token_revise_action_detail_after_birth", False),
        "token_revise_cache_alignment": args.get("token_revise_cache_alignment", False),
        "token_revise_native_context_prime": args.get("token_revise_native_context_prime", False),
        "commit_n_negative": args.get("commit_n_negative", "revise"),
        "commit_n_positive": args.get("commit_n_positive", "fresh"),
        "commit_delta": args.get("commit_delta", False),
        "commit_visual_window": args.get("commit_visual_window", False),
        "commit_two_frame": args.get("commit_two_frame", False),
        "commit_active_turn": args.get("commit_active_turn", False),
        "wm_release_prob": run_config.get("wm_release_prob", args.get("wm_release_prob")),
        "wm_mode": run_config.get("wm_mode", args.get("wm_mode")),
        "wm_full_request_probe": args.get("wm_full_request_probe"),
        "no_wm_utterance_cap": args.get("no_wm_utterance_cap"),
        "model_path": args.get("model_path"),
        "clock": args.get("clock"),
        "input_fps": args.get("input_fps"),
        "playback_rate": args.get("playback_rate"),
        "l_max": args.get("l_max"),
        "max_new_tokens": args.get("max_new_tokens"),
        "max_pixels": args.get("max_pixels"),
        "beam_width": wm.get("beam_width"),
        "horizon_seconds": wm.get("horizon_seconds"),
        "wm_max_new_tokens": wm.get("wm_max_new_tokens"),
        "w_max": wm.get("w_max"),
        "window_fraction": wm.get("window_fraction"),
        "wm_prompt": wm.get("prompt"),
        "wm_task_prompt": wm.get("task_prompt"),
        "wm_recent_frames": wm.get("recent_frames", 0),
        "caption_history_text": bool(wm.get("caption_history_text", True)),
        "caption_history_last_sentences": int(wm.get("caption_history_last_sentences", 0)),
        "inject_template": wm.get("inject_template"),
        "assistant_prefill_template": wm.get("assistant_prefill_template"),
        "caption_instruction": wm.get("caption_instruction"),
        "sentence_commit": bool(wm.get("sentence_commit", False)),
        "sentence_commit_all": bool(wm.get("sentence_commit_all", False)),
        "stale_fire_archive": bool(wm.get("stale_fire_archive", False)),
        "fire_fresh": bool(wm.get("fire_fresh", False)),
        "idle_hint": bool(wm.get("idle_hint", False)),
        "fresh_verify": wm.get("fresh_verify"),
        "fresh_verify_ref": wm.get("fresh_verify_ref", "gate"),
        "silent_draft": bool(wm.get("silent_draft", False)),
        "idle_draft": bool(wm.get("idle_draft", False)),
        "fresh_verify_max_jaccard": wm.get("fresh_verify_max_jaccard"),
        "fresh_verify_random": wm.get("fresh_verify_random"),
        "fresh_verify_silence_weight": wm.get("fresh_verify_silence_weight"),
        "verify_births": bool(wm.get("verify_births", False)),
        "fresh_verify_evidence": wm.get("fresh_verify_evidence", "frame"),
        "draft_hint": bool(wm.get("draft_hint", False)),
        "locate_commit_frac": wm.get("locate_commit_frac"),
        "gate_refractory_seconds": float(wm.get("gate_refractory_seconds") or 0.0),
        "gate_max_silence_seconds": wm.get("gate_max_silence_seconds"),
        "gate_clock_seconds": wm.get("gate_clock_seconds"),
        "long_silence_seconds": wm.get("long_silence_seconds"),
        "long_silence_instruction": wm.get("long_silence_instruction"),
        "speak_probe": bool(wm.get("speak_probe", False)),
        "sentence_score": bool(wm.get("sentence_score", False)),
        "sentence_window": wm.get("sentence_window"),
        "sentence_window_rearm": bool(wm.get("sentence_window_rearm", False)),
        "sentence_window_tail": bool(wm.get("sentence_window_tail", False)),
        "sentence_window_frames": wm.get("sentence_window_frames"),
        "sentence_window_releases": wm.get("sentence_window_releases"),
        "reuse_layout": bool(wm.get("reuse_layout", False)),
        "reverse_surprise_stat": wm.get("reverse_surprise_stat") or "mean",
        "concurrent_requests": bool(wm.get("concurrent_requests", False)),
        "draft_context": wm.get("draft_context") or "caption",
        "reverse_surprise_ref": wm.get("reverse_surprise_ref") or "repeat",
        "reverse_surprise_shadow": bool(wm.get("reverse_surprise_shadow", False)),
        "reverse_surprise_evidence": wm.get("reverse_surprise_evidence") or "score",
        "reverse_surprise_held_context": bool(wm.get("reverse_surprise_held_context", False)),
        "previous_draft_probe": bool(wm.get("previous_draft_probe", False)),
        "draft_reuse_delta": wm.get("draft_reuse_delta"),
        "draft_whole": bool(wm.get("draft_whole", False)),
        "inject_lookup_file": wm.get("inject_lookup_file"),
        "speak_probe_variants": tuple(wm.get("speak_probe_variants") or ()),
        "speak_probe_question": wm.get("speak_probe_question"),
        "speak_probe_reversed_question": wm.get("speak_probe_reversed_question"),
        "speak_probe_extra": tuple(tuple(row) for row in wm.get("speak_probe_extra") or ()),
        "speak_verdict_source": wm.get("speak_verdict_source"),
        "speak_verdict_high": wm.get("speak_verdict_high"),
        "speak_verdict_high_instruction": wm.get("speak_verdict_high_instruction"),
        "speak_verdict_low": wm.get("speak_verdict_low"),
        "speak_verdict_low_instruction": wm.get("speak_verdict_low_instruction"),
    }


def _require_shard(shard_dir):
    shard_dir = Path(shard_dir)
    missing = [name for name in REQUIRED_SHARD_FILES if not (shard_dir / name).is_file()]
    if missing:
        raise ValueError("incomplete shard %s missing %s" % (shard_dir, missing))
    config = read_json(shard_dir / "run_config.json")
    records = read_jsonl(shard_dir / "online_eval_result.jsonl")
    selected = list(config["selected_videos"])
    found = [row["video_id"] for row in records]
    if found != selected or not found:
        raise ValueError("incomplete or reordered video set in " + str(shard_dir))
    if any(row.get("video_id") != vid for row, vid in zip(records, selected)):
        raise ValueError("record video_id mismatch in " + str(shard_dir))
    return config, records


def _index_by_video(rows):
    grouped = defaultdict(list)
    for row in rows:
        vid = row.get("video_id")
        if not vid:
            raise ValueError("artifact row missing video_id")
        grouped[vid].append(row)
    return grouped


def merge_shards(shard_dirs, out_dir, selected_videos, selected_order=None):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError("merge output already exists: " + str(out_dir))
    selected_videos = list(selected_videos)
    order = list(selected_order or selected_videos)
    if sorted(order) != sorted(selected_videos):
        raise ValueError("selected_order does not match selected_videos")
    loaded = []
    seen = {}
    semantic = None
    for raw in shard_dirs:
        shard = Path(raw)
        config, records = _require_shard(shard)
        current = semantic_config(config)
        if semantic is None:
            semantic = current
        elif current != semantic:
            raise ValueError("mixed semantic config cannot be merged")
        for record in records:
            vid = record["video_id"]
            if vid in seen:
                raise ValueError("duplicate video_id %s in shards %s and %s" % (
                    vid, seen[vid], shard))
            seen[vid] = str(shard)
        loaded.append((shard, config, records))
    if set(seen) != set(selected_videos):
        raise ValueError("incomplete selected video set after merge")
    artifacts = {name: [] for name in JSONL_ARTIFACTS}
    video_summary = []
    engine_calls = []
    lineage = {}
    shard_meta = []
    record_by_id = {}
    for shard, config, records in loaded:
        for record in records:
            record_by_id[record["video_id"]] = record
            lineage[record["video_id"]] = {
                "source_dir": str(shard.resolve()),
                "record_sha256": sha256_text(json.dumps(record, sort_keys=True)),
            }
        for name in JSONL_ARTIFACTS:
            rows = read_jsonl(shard / name)
            artifacts[name].extend(rows)
        video_summary.extend(read_jsonl(shard / "video_summary.jsonl"))
        engine_calls.extend(read_jsonl(shard / "engine_calls.jsonl"))
        shard_meta.append({
            "path": str(shard.resolve()),
            "sha256": {name: sha256_file(shard / name) for name in REQUIRED_SHARD_FILES if (shard / name).is_file()},
            "url": ((config.get("args") or {}).get("vllm_base_url")),
            "selected_videos": list(config["selected_videos"]),
            "started": config.get("started_utc"),
            "finished": config.get("finished_utc"),
        })
    grouped = {name: _index_by_video(rows) for name, rows in artifacts.items()}
    summaries = _index_by_video(video_summary)
    calls = _index_by_video(engine_calls)
    ordered_records = [record_by_id[vid] for vid in order]
    out_dir.mkdir(parents=True)
    write_jsonl(out_dir / "online_eval_result.jsonl", ordered_records)
    for name in JSONL_ARTIFACTS:
        if name == "online_eval_result.jsonl":
            continue
        rows = []
        for vid in order:
            rows.extend(grouped[name].get(vid, []))
        if rows or (out_dir / name).exists():
            write_jsonl(out_dir / name, rows)
    ordered_summaries = []
    for vid in order:
        items = summaries.get(vid) or []
        if len(items) != 1:
            raise ValueError("video_summary must have one row per video: " + vid)
        ordered_summaries.append(items[0])
    write_jsonl(out_dir / "video_summary.jsonl", ordered_summaries)
    ordered_calls = []
    for vid in order:
        ordered_calls.extend(calls.get(vid, []))
    write_jsonl(out_dir / "engine_calls.jsonl", ordered_calls)
    frames = sum(row.get("frames") or 0 for row in ordered_summaries)
    fires = sum(row.get("fires") or 0 for row in ordered_summaries)
    service = sum(row.get("executor_service_seconds") or 0 for row in ordered_summaries)
    background = sum(row.get("background_seconds") or 0 for row in ordered_summaries)
    fallbacks = sum(row.get("score_cache_fallbacks") or 0 for row in ordered_summaries)
    max_backlog = max((row.get("max_backlog") or 0) for row in ordered_summaries) if ordered_summaries else 0
    first_config = loaded[0][1]
    merged_config = dict(first_config)
    merged_config["aggregation"] = "sharded_campaign"
    merged_config["selected_videos"] = list(order)
    merged_config["source_shards"] = shard_meta
    merged_config["video_lineage"] = lineage
    merged_config["semantic_config"] = semantic
    write_json(out_dir / "run_config.json", merged_config)
    write_json(out_dir / "summary.json", {
        "completed_videos": len(order),
        "requested_videos": len(order),
        "frames": frames,
        "fires": fires,
        "executor_service_seconds": service,
        "processing_fps_by_service": (frames / service) if service else None,
        "background_seconds": background,
        "score_cache_fallbacks": fallbacks,
        "cot_consumed_fires": 0,
        "max_backlog": max_backlog,
        "aggregation": "sharded_campaign",
        "note": "recomputed from shards; not a single CLI run",
    })
    return out_dir


def ready_full200_arms(jobs):
    by_arm = defaultdict(list)
    for job in jobs:
        if not str(job.get("job_id", "")).startswith("f200_"):
            continue
        by_arm[job["arm"]].append(job)
    ready = []
    for arm, items in sorted(by_arm.items()):
        if not items:
            continue
        if any(job.get("status") != "done" or not job_artifacts_complete(job) for job in items):
            continue
        videos = []
        for job in items:
            videos.extend(job.get("video_ids") or [])
        if len(videos) != 200 or len(set(videos)) != 200:
            continue
        ready.append((arm, items))
    return ready


def assert_repeat_isolated(first_dir, second_dir):
    first = read_json(Path(first_dir) / "run_config.json").get("video_lineage") or {}
    second = read_json(Path(second_dir) / "run_config.json").get("video_lineage") or {}
    overlap = set(first) & set(second)
    if not overlap:
        raise ValueError("r1/r2 isolation requires overlapping videos")
    shared = [vid for vid in overlap if first[vid].get("record_sha256") == second[vid].get("record_sha256")]
    if shared:
        raise ValueError("r2 lineage reuses r1 generation for " + ", ".join(sorted(shared)))


def _public_stream(arm_dir):
    arm_dir = Path(arm_dir)
    records = read_jsonl(arm_dir / "online_eval_result.jsonl")
    deliveries = _index_by_video(read_jsonl(arm_dir / "delivered_wall.jsonl"))
    decisions = _index_by_video(read_jsonl(arm_dir / "decision_log.jsonl"))
    traces = _index_by_video(read_jsonl(arm_dir / "wm_trace.jsonl"))
    calls = _index_by_video(read_jsonl(arm_dir / "engine_calls.jsonl"))
    stream = {}
    for record in records:
        vid = record["video_id"]
        utts = tuple(
            (utt.get("text") or "", utt.get("first_commit_source"))
            for utt in record.get("utterances") or []
            if (utt.get("text") or "").strip()
        )
        ids = tuple(
            tuple(row.get("delta_ids") or [])
            for row in deliveries.get(vid, [])
            if row.get("delta_text")
        )
        sources = tuple(row.get("source_seconds") for row in deliveries.get(vid, []) if row.get("delta_text"))
        windows = tuple(
            (row.get("W"), row.get("changed_action"), row.get("reason") or row.get("kind"))
            for row in decisions.get(vid, [])
        )
        opportunities = len(traces.get(vid, []))
        wm_calls = sum(1 for row in traces.get(vid, []) if row.get("snapshot_id") is not None)
        if not wm_calls:
            wm_calls = sum(1 for row in calls.get(vid, []) if row.get("kind") == "beam")
        stream[vid] = {
            "texts": utts,
            "delta_ids": ids,
            "source_times": sources,
            "windows": windows,
            "wm_opportunities": opportunities,
            "wm_calls": wm_calls,
        }
    return stream


def q40_behavior_equivalent(left_dir, right_dir):
    left = _public_stream(left_dir)
    right = _public_stream(right_dir)
    if set(left) != set(right):
        return False
    return all(left[vid] == right[vid] for vid in left)


def job_artifacts_complete(job):
    out = Path(job["out_dir"])
    if not out.is_dir():
        return False
    try:
        config, records = _require_shard(out)
    except (ValueError, KeyError, FileNotFoundError, json.JSONDecodeError):
        return False
    selected = list(job.get("video_ids") or config.get("selected_videos") or [])
    return [row["video_id"] for row in records] == selected


#: Everything that is a fact about the backbone rather than about a sweep.
#: ``l_max`` is ten frames of whatever a frame costs on that backbone -- Qwen's
#: 252 tokens under --max-pixels 262144, InternVL3's 256 under one 448x448 tile
#: -- so the two backbones carry the same ten-frame window, not the same number.


def format_theta_tag(theta):
    value = float(theta)
    if value == int(value):
        return str(int(value))
    return ("%g" % value).replace(".", "p")


def parse_theta_tag(tag):
    if tag is None:
        return None
    text = str(tag)
    if "p" in text:
        whole, frac = text.split("p", 1)
        if not whole.isdigit() or not frac.isdigit():
            return None
        return normalize_theta(float("%s.%s" % (whole, frac)))
    if text.isdigit():
        return int(text)
    return None


def normalize_theta(theta):
    value = float(theta)
    if value == int(value):
        return int(value)
    return value


def observed_nondominated(rows, keys=None):
    keys = keys or (
        ("TimDiff_first_match", -1),
        ("TimRedun", -1),
        ("TimCover", 1),
        ("SemCor_allresp", 1),
        ("SumFluen_allresp", 1),
    )

    def better_or_equal(left, right):
        ge = True
        gt = False
        for key, direction in keys:
            a, b = left[key], right[key]
            if direction > 0:
                ge = ge and a >= b
                gt = gt or a > b
            else:
                ge = ge and a <= b
                gt = gt or a < b
        return ge and gt

    keep = []
    for row in rows:
        if any(better_or_equal(other, row) for other in rows if other is not row):
            continue
        keep.append(row)
    return keep


def words_in_text(text):
    return len((text or "").split())


def arm_descriptives(arm_dir, selected=None):
    records = rows_for_videos(read_jsonl(Path(arm_dir) / "online_eval_result.jsonl"), selected)
    n = len(records) or 1
    utt = 0
    words = 0
    fires = 0
    empty = []
    deliveries = rows_for_videos(read_jsonl(Path(arm_dir) / "delivered_wall.jsonl"), selected)
    appends = sum(1 for row in deliveries if row.get("delta_text"))
    for record in records:
        texts = [(utt.get("text") or "") for utt in record.get("utterances") or []]
        visible = [text for text in texts if text.strip()]
        utt += len(visible)
        words += sum(words_in_text(text) for text in visible)
        fires += len(record.get("fires") or [])
        if not visible:
            empty.append(record["video_id"])
    return {
        "utt_per_video": utt / n,
        "words_per_video": words / n,
        "fires": fires,
        "nonempty_utterances": utt,
        "append_count": appends,
        "n_videos": len(records),
        "empty_output_videos": empty,
    }


def probability_diagnostics(arm_dir, selected=None):
    traces = rows_for_videos(read_jsonl(Path(arm_dir) / "wm_trace.jsonl"), selected)
    decisions = rows_for_videos(read_jsonl(Path(arm_dir) / "decision_log.jsonl"), selected)
    seen = set()
    confidences = []
    per_video_conf = defaultdict(list)
    valid = expired = version_error = truncated = 0
    repeat_snapshots = 0
    for row in traces:
        key = (row.get("video_id"), row.get("snapshot_id"))
        if row.get("snapshot_id") is None:
            continue
        if key in seen:
            repeat_snapshots += 1
            continue
        seen.add(key)
        probs = row.get("probabilities")
        confidence = row.get("confidence")
        if probs:
            total = sum(probs)
            if not math.isclose(total, 1.0, abs_tol=1e-5):
                raise ValueError("probabilities do not sum to 1")
            if confidence is None:
                confidence = max(probs)
            confidences.append(confidence)
            per_video_conf[row.get("video_id")].append(confidence)
        reason = row.get("invalid_reason") or row.get("skip")
        if reason == "expired":
            expired += 1
        elif reason in ("version", "wrong_epoch", "malformed"):
            version_error += 1
        elif reason:
            truncated += 1
        else:
            valid += 1
    windows = [row.get("W") for row in decisions if row.get("W") is not None]
    changed = sum(1 for row in decisions if row.get("changed_action"))
    nonempty_delta = sum(1 for row in decisions if row.get("delta_ids"))
    consumed = sum(1 for row in decisions if row.get("consumed"))
    video_means = [sum(values) / len(values) for values in per_video_conf.values() if values]
    return {
        "unique_requests": len(seen),
        "repeat_snapshot_reads": repeat_snapshots,
        "confidence": _value_stats(confidences),
        "confidence_by_video": _value_stats(video_means),
        "valid": valid,
        "expired": expired,
        "version_error": version_error,
        "other_invalid": truncated,
        "window_values": sorted(set(windows)),
        "W0": sum(1 for window in windows if window == 0),
        "changed_action": changed,
        "nonempty_delta": nonempty_delta,
        "consumed": consumed,
    }


def _q35_theta_tag(theta):
    return "t%03d" % int(round(float(theta) * 100))


def _q35_alpha_tag(alpha):
    return "a%03d" % int(round(float(alpha) * 100))


def qwen35_highcover_arm_name(series, theta=None, alpha=None, inject=False):
    if series == "A":
        suffix = "inj" if inject else "noinj"
        return "loc010_sc_sfa_%s_%s" % (suffix, _q35_theta_tag(theta))
    if series == "B":
        return "nowm_top1_syn_%s" % _q35_theta_tag(theta)
    if series == "C":
        return "nowm_mean_origin_%s" % _q35_alpha_tag(alpha)
    raise ValueError("unknown highcover series: " + series)
