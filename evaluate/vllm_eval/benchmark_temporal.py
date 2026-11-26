"""Capture ordinary online requests, then replay paired temporal timing arms.

Connects to an already running official service. Replay freezes B's prompts,
frames, previous-caption IDs and fire trajectory; it measures request cost,
not autonomous system quality or online delivery latency.
"""

import argparse
import copy
import hashlib
import json
import statistics
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from backends.vllm_http import EngineCache, ExperimentLock, VLLMHttpClient, experiment


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def append(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def model_contract(info):
    model = info["model"]
    keys = (
        "path",
        "dtype",
        "max_model_len",
        "chat_template_sha256",
        "generation_prefix_sha256",
        "eos_token_ids",
        "mm_processor_kwargs",
        "limit_mm_per_prompt",
        "prefix_cache",
        "enforce_eager",
        "max_num_seqs",
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "logprobs_mode",
        "seed",
    )
    return {
        **{k: model.get(k) for k in keys},
        "versions": info.get("versions"),
        "plugin": info.get("plugin"),
        "async_scheduling": model.get("speculative_decoding", {}).get(
            "async_scheduling"
        ),
        "native_source_sha256": info.get("runtime", {}).get("native_source_sha256"),
    }


def capture(args):
    from evaluate.vllm_eval import eval_qwen3vl_vllm as driver

    path = Path(args.corpus)
    path.parent.mkdir(parents=True, exist_ok=True)
    original_video = driver.run_video
    header_written = False
    with path.open("x") as stream:

        def run_video(engine, cli, config, ac, video_id, *rest, **kwargs):
            nonlocal header_written
            if engine.model_kind not in ("instruct", "qwen35", "internvl3", "livestar_vllm") or engine.server_info["model"].get(
                "speculative_decoding", {}
            ).get("method"):
                raise ValueError("capture requires ordinary Qwen3-VL Instruct, Qwen3.5, InternVL3 or LiveStar-8B service")
            # B's prompt: syntax_detail on Qwen/InternVL, the native prompt on LiveStar
            # (user decisions 2026-09-28 / 10-08).
            expected_task = (
                driver.ROOT / "evaluate/prompts" / (
                    "qwen3vl_origin.txt" if engine.model_kind == "livestar_vllm"
                    else "qwen3vl_1s_syntax_detail.txt")
            ).read_text()
            if (
                config.gate.k != 1
                or ac.cot_mode != "off"
                or driver.TASK_PROMPT.strip() != expected_task.strip()
                or getattr(cli, "vllm_spec_decode", "off") != "off"
            ):
                raise ValueError(
                    "capture B requires top1 + syntax_detail, CoT/speculation off"
                )
            if not header_written:
                append(
                    stream,
                    {
                        "type": "header",
                        "schema": "temporal_replay_v1",
                        "server_info": engine.server_info,
                        "args": vars(cli),
                        "basis": "fixed ordinary top1 requests; system quality unmeasured",
                    },
                )
                header_written = True
            previous = []
            original_run = engine._run

            def recorded(prompt, params, kind):
                nonlocal previous
                body = engine._payload(prompt, params, force_bytes=True)
                output = original_run(prompt, params, kind)
                ids = list(output.outputs[0].token_ids)
                append(
                    stream,
                    {
                        "type": "request",
                        "video_id": video_id,
                        "kind": kind,
                        "request": body,
                        "expected_prompt_ids": list(prompt.expected_ids),
                        "baseline_output_ids": ids,
                        "temporal_draft_ids": previous if kind == "answer" else [],
                    },
                )
                if kind == "answer":
                    previous = ids[:512]
                return output

            engine._run = recorded
            try:
                return original_video(
                    engine, cli, config, ac, video_id, *rest, **kwargs
                )
            finally:
                engine._run = original_run

        old_argv = sys.argv
        driver.run_video = run_video
        forwarded = args.driver_args
        if forwarded[:1] == ["--"]:
            forwarded = forwarded[1:]
        sys.argv = ["capture-temporal-corpus", *forwarded]
        try:
            driver.main()
        finally:
            driver.run_video, sys.argv = original_video, old_argv
        append(stream, {"type": "complete"})


def load_corpus(path):
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (
        not rows
        or rows[0].get("schema") != "temporal_replay_v1"
        or rows[-1].get("type") != "complete"
    ):
        raise ValueError("corpus is incomplete or has an unsupported schema")
    requests = [r for r in rows if r.get("type") == "request"]
    if not requests or not any(r["temporal_draft_ids"] for r in requests):
        raise ValueError("corpus needs at least two real caption fires in one video")
    return rows[0], requests, hashlib.sha256(raw).hexdigest()


def request_body(row, arm):
    body = copy.deepcopy(row["request"])
    body["request_id"] = uuid.uuid4().hex
    body.pop("model", None)
    body.pop("temporal_draft_ids", None)
    draft = row["temporal_draft_ids"]
    if row["kind"] == "answer":
        if arm == "self-draft":
            draft = row["baseline_output_ids"][:512]
        elif arm == "first-mismatch" and draft:
            first = row["baseline_output_ids"][0]
            draft = [0 if first != 0 else 1, *draft[1:]]
        if draft and arm not in ("plain", "no-draft", "lookup"):
            body["temporal_draft_ids"] = list(draft)
    return body


@contextmanager
def arm_cache(engine, reason):
    engine.cache.clear("before:" + reason, multimodal=True)
    try:
        yield
    finally:
        engine.cache.clear("after:" + reason, multimodal=True)


def replay(engine, rows, arm, repetition, stream=None, *, reuse_mm_uuids=False):
    current_video = None
    sent_images = set()
    results = []
    for i, row in enumerate(rows):
        if current_video != row["video_id"]:
            engine.cache.clear("video:" + row["video_id"], multimodal=True)
            current_video = row["video_id"]
            sent_images.clear()
        body = request_body(row, arm)
        started = time.perf_counter()
        images = body.get("images", [])
        omitted = 0
        if reuse_mm_uuids:
            provided = set()
            wire_images = []
            for part in images:
                key = part.get("uuid")
                if not key:
                    raise ValueError("UUID reuse requires an image UUID")
                if key in sent_images or key in provided:
                    wire_images.append({"uuid": key})
                    omitted += 1
                else:
                    wire_images.append(part)
                    provided.add(key)
            body["images"] = wire_images
        fallback = False
        try:
            output = engine.transport.generate(body)
        except RuntimeError as exc:
            # Match the online adapter: an evicted image must be supplied again.
            if not (omitted and "Cache miss" in str(exc)
                    and "data is not provided" in str(exc)):
                raise
            fallback = True
            body = dict(body, request_id=uuid.uuid4().hex, images=images)
            output = engine.transport.generate(body)
        if reuse_mm_uuids:
            sent_images.update(part["uuid"] for part in images)
        elapsed = time.perf_counter() - started
        if output.prompt_token_ids != row["expected_prompt_ids"]:
            raise ValueError("multimodal prompt expansion changed")
        ids = output.outputs[0].token_ids
        metrics = output.speculative_decoding
        if "temporal_draft_ids" in body and metrics is None:
            raise ValueError("temporal response lacks native acceptance metrics")
        result = {
            "index": i,
            "repetition": repetition,
            "video_id": current_video,
            "kind": row["kind"],
            "seconds": elapsed,
            "output_ids": ids,
            "finish_reason": output.outputs[0].finish_reason,
            "prompt_tokens": len(output.prompt_token_ids),
            "cached_tokens": output.num_cached_tokens,
            "output_matches_B": ids == row["baseline_output_ids"],
            "speculative_decoding": metrics,
        }
        if reuse_mm_uuids:
            result.update(images_with_bytes=len(images) - (0 if fallback else omitted),
                          images_uuid_only=0 if fallback else omitted,
                          mm_cache_fallback=fallback)
        results.append(result)
        if stream:
            append(stream, result)
    return results


def summarize(rows):
    repetitions = sorted({r["repetition"] for r in rows})
    totals = [
        sum(r["seconds"] for r in rows if r["repetition"] == rep) for rep in repetitions
    ]
    answers = [r for r in rows if r["kind"] == "answer"]
    answer_seconds = [
        sum(r["seconds"] for r in answers if r["repetition"] == rep)
        for rep in repetitions
    ]
    metrics = [r["speculative_decoding"] for r in answers if r["speculative_decoding"]]
    return {
        "request_seconds_median": statistics.median(totals),
        "request_seconds_by_repeat": totals,
        "caption_seconds_median": statistics.median(answer_seconds),
        "caption_seconds_by_repeat": answer_seconds,
        "caption_tokens_per_repeat": [
            sum(len(r["output_ids"]) for r in answers if r["repetition"] == rep)
            for rep in repetitions
        ],
        "caption_output_mismatches": sum(not r["output_matches_B"] for r in answers),
        "caption_requests": len(answers),
        "proposed": sum(m["num_draft_tokens"] for m in metrics),
        "accepted": sum(m["num_accepted_draft_tokens"] for m in metrics),
    }


def run(args):
    if args.repetitions < 1:
        raise ValueError("repetitions must be positive")
    header, rows, digest = load_corpus(args.corpus)
    client = VLLMHttpClient(args.base_url, timeout=args.timeout)
    info = client.connect()
    if model_contract(info) != model_contract(header["server_info"]):
        raise ValueError(
            "service model/cache/sampling configuration differs from corpus"
        )
    capable = info.get("capabilities", {}).get("temporal_spec_v1", False)
    if capable != (args.arm != "plain"):
        raise ValueError(
            "plain requires speculation off; all other arms require temporal service"
        )
    lookup = bool(info["model"].get("speculative_decoding", {}).get("temporal_lookup"))
    if args.reuse_mm_uuids and not info.get("capabilities", {}).get("mm_uuid_only"):
        raise ValueError("server does not support UUID-only image references")
    if args.arm == "lookup" and not lookup:
        raise ValueError("lookup arm requires a temporal lookup service")
    if lookup and args.arm in ("self-draft", "first-mismatch"):
        raise ValueError("lookup ignores client drafts; prefix diagnostics require a prefix service")
    engine = SimpleNamespace(
        transport=client,
        cache=EngineCache(client),
        session_lock=ExperimentLock(info["server_instance_id"]),
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "arm": args.arm,
        "corpus_sha256": digest,
        "server_info": info,
        "repetitions": args.repetitions,
        "warmup": "one untimed corpus replay, then cache clear",
        "basis": "fixed B request replay; no online system benefit or quality claim",
        "diagnostic": args.arm in ("self-draft", "first-mismatch"),
        "lookup_enabled": lookup,
        "image_transport": "uuid_reuse" if args.reuse_mm_uuids else "paths",
    }
    write_json(out / "run_config.json", manifest)
    results = []
    with experiment(engine, "temporal-speed"):
        with arm_cache(engine, "warmup"):
            replay(engine, rows, args.arm, -1, reuse_mm_uuids=args.reuse_mm_uuids)
        with (out / "requests.jsonl").open("x") as stream:
            for rep in range(args.repetitions):
                with arm_cache(engine, f"repeat:{rep}"):
                    results.extend(replay(engine, rows, args.arm, rep, stream,
                                          reuse_mm_uuids=args.reuse_mm_uuids))
    summary = summarize(results)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def compare(args):
    baseline = Path(args.baseline)
    bm = json.loads((baseline / "run_config.json").read_text())
    bs = json.loads((baseline / "summary.json").read_text())
    if bm["arm"] != "plain":
        raise ValueError("B must be the ordinary, speculation-off arm")
    table = []
    for dirname in args.candidates:
        path = Path(dirname)
        cm = json.loads((path / "run_config.json").read_text())
        cs = json.loads((path / "summary.json").read_text())
        if cm.get("image_transport", "paths") != bm.get("image_transport", "paths"):
            raise ValueError("incompatible image transport policies")
        if cm["corpus_sha256"] != bm["corpus_sha256"] or model_contract(
            cm["server_info"]
        ) != model_contract(bm["server_info"]):
            raise ValueError("incompatible corpus or service configuration")
        for metric in (
            "request_seconds_median",
            "caption_seconds_median",
            "caption_tokens_per_repeat",
        ):
            b, c = bs[metric], cs[metric]
            if isinstance(b, list):
                b, c = statistics.mean(b), statistics.mean(c)
            table.append(
                {
                    "arm": cm["arm"],
                    "metric": metric,
                    "B": b,
                    "candidate": c,
                    "delta_B": c - b,
                    "ratio": c / b if b else None,
                    "output_mismatches": cs["caption_output_mismatches"],
                    "diagnostic": cm["diagnostic"],
                }
            )
    print(json.dumps(table, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser(
        "capture", help="forward arguments after -- to the ordinary online driver"
    )
    cap.add_argument("--corpus", required=True)
    cap.add_argument("driver_args", nargs=argparse.REMAINDER)
    cap.set_defaults(func=capture)
    runp = sub.add_parser("run")
    runp.add_argument("--corpus", required=True)
    runp.add_argument("--base-url", required=True)
    runp.add_argument("--out-dir", required=True)
    runp.add_argument(
        "--arm",
        required=True,
        choices=("plain", "no-draft", "temporal", "lookup", "first-mismatch", "self-draft"),
    )
    runp.add_argument("--repetitions", type=int, default=3)
    runp.add_argument("--timeout", type=float, default=600)
    runp.add_argument("--reuse-mm-uuids", action="store_true",
                      help="Reuse image UUIDs as online inference does; resend on cache miss")
    runp.set_defaults(func=run)
    comp = sub.add_parser("compare")
    comp.add_argument("--baseline", required=True)
    comp.add_argument("candidates", nargs="+")
    comp.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
