"""Qwen3-VL screenshot monitor, launched by Sentinel's native agent_subprocess.

Phase 1 supports conditions visible in the initial viewport. It has no DOM/OCR
observation channel, scenario loader, hidden-state API, or GUI navigation policy.
The only action is submission of the local benchmark contact form.
"""
import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

from evaluate import REPO_ROOT
from evaluate.sentinel.protocol import (
    PROMPTS, TranscriptView, decision_prompt, observer_prompt, parse_decision, task_and_contact,
)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append(path, value):
    with Path(path).open("a") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def parser():
    from streaming_config import add_streaming_arguments, add_arrival_arguments, StreamingProfile
    from evaluate.vllm_eval.eval_qwen3vl_vllm import engine_arguments
    p = argparse.ArgumentParser(description=__doc__)
    add_streaming_arguments(p, StreamingProfile.OMNISTAR)
    add_arrival_arguments(p)
    engine_arguments(p)
    p.set_defaults(backend="qwen3vl", model_kind="instruct", max_new_tokens=160,
                   kv=True, no_retrieval=True, gate_k=1, gate_exclude_special=True,
                   l_max=4096, clock="paced", max_pixels=1048576)
    p.add_argument("--url", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out-dir", default=".")
    p.add_argument("--duration-seconds", type=float, default=630)
    p.add_argument("--capture-fps", type=float, default=1)
    p.add_argument("--viewport-width", type=int, default=1280)
    p.add_argument("--viewport-height", type=int, default=800)
    p.add_argument("--browser-executable", default=os.environ.get("SENTINEL_CHROMIUM_EXECUTABLE"))
    p.add_argument("--headed", action="store_true", help="run under an externally managed Xvfb display")
    p.add_argument("--fold-ratio", type=float)
    p.add_argument("--decision-max-tokens", type=int, default=160)
    return p


async def monitor(args, engine, config, out, summary):
    from playwright.async_api import async_playwright
    from streaming_arrival import ServiceClock, ReleasedFrame
    from streaming_vllm import VLLMArrivalSession

    task, contact = task_and_contact(args.prompt)
    clock = ServiceClock("paced")

    class ScreenSession(VLLMArrivalSession):
        def _frame_marker(self, t):
            return "Screenshot captured at %.6f s: <image>\n" % self.frame_arrivals[t].sample_time

    session = ScreenSession(engine, args, config, clock, task_prompt=observer_prompt(task))
    session.video_id = "screen"
    view = TranscriptView(args.fold_ratio)
    queue = asyncio.Queue()  # FIFO; no silently dropped or replaced screenshots.
    stop = asyncio.Event()
    frames_dir = out / "frames"
    frames_dir.mkdir(exist_ok=True)

    def process(item):
        start = clock.now()
        row = {**item, "foreground_start": start, "backlog_at_start": queue.qsize()}
        session.current_trace = row
        frame = engine.load_frame(item["path"], item["sha256"])
        arrival = SimpleNamespace(video_id="screen", frame_id=str(item["frame_index"]),
            path=item["path"], image_sha256=item["sha256"], sample_time=item["capture_end"],
            evidence_source_time=item["capture_end"], scheduled_arrival_offset=item["scheduled_capture"])
        calls_start = len(engine.calls)
        fired = session.step_arrival(ReleasedFrame(arrival, item["release_time"]), frame, start)
        row.update(fire=fired, foreground_end=clock.now())
        for call in engine.calls[calls_start:]:
            append(out / "calls.jsonl", {**call, "role": "observer", "frame_index": item["frame_index"]})
        append(out / "frame_trace.jsonl", row)
        if not fired:
            return None
        caption = session.fires[-1].text
        patch = view.push(caption, row["delivery_time"], row.get("revise_evidence"))
        delivered = dict(frame_index=item["frame_index"], caption=caption,
                         capture_end=item["capture_end"], whole_caption_ready=row["whole_caption_ready"],
                         delivery_time=row["delivery_time"], revise_evidence=row.get("revise_evidence"), **patch)
        append(out / "delivered_wall.jsonl", delivered)
        summary["fires"] += 1
        summary["revisions"] += patch["operation"] == "replace"
        if clock.now() >= args.duration_seconds:
            return None  # A result ready after the deadline cannot trigger a contact.
        question = decision_prompt(task, patch["view"])
        prepared = engine.prepare([], question, [])
        before = len(engine.calls)
        decision_start = clock.now()
        result = engine.generate(prepared, args.decision_max_tokens)
        for call in engine.calls[before:]:
            append(out / "calls.jsonl", {**call, "role": "decision", "frame_index": item["frame_index"]})
        try:
            decision = parse_decision(result["text"])
            parse_error = None
        except (ValueError, TypeError) as exc:
            # An invalid action never reaches the environment. Record it as an
            # explicit model output failure instead of silently guessing.
            decision = {"action": "wait", "evidence": "Invalid decision JSON"}
            parse_error = str(exc)
            summary["invalid_decisions"] += 1
        append(out / "decisions.jsonl", dict(frame_index=item["frame_index"],
            start=decision_start, ready=clock.now(), prompt=question, raw=result["text"],
            finish_reason=result["finish_reason"], decision=decision, parse_error=parse_error))
        return decision

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=not args.headed,
            executable_path=args.browser_executable or pw.chromium.executable_path,
            ignore_default_args=["--enable-features=CDPScreenshotNewSurface"],
            args=["--disable-dev-shm-usage", "--disable-gpu", "--disable-features=CDPScreenshotNewSurface"])
        summary["browser_version"] = browser.version
        page = await browser.new_page(viewport={"width": args.viewport_width, "height": args.viewport_height},
                                      device_scale_factor=1)
        page.on("pageerror", lambda error: append(out / "browser_errors.jsonl", {"error": str(error)}))
        clock.origin = clock._anchor = time.perf_counter()
        summary["navigation_start_unix"] = time.time()
        await page.goto(args.url, wait_until="load", timeout=60000)
        summary["navigation_ready"] = clock.now()

        async def capture():
            index = 0
            scheduled = clock.now()
            period = 1 / args.capture_fps
            while not stop.is_set() and clock.now() < args.duration_seconds:
                await asyncio.sleep(max(0, scheduled - clock.now()))
                if stop.is_set() or clock.now() >= args.duration_seconds:
                    break
                start = clock.now()
                payload = await page.screenshot(type="png", full_page=False, timeout=30000)
                end = clock.now()
                sha = hashlib.sha256(payload).hexdigest()
                path = frames_dir / (sha + ".png")
                if not path.exists():
                    await asyncio.to_thread(path.write_bytes, payload)
                item = dict(frame_index=index, scheduled_capture=scheduled, capture_start=start,
                    capture_end=end, release_time=clock.now(), path=str(path.resolve()), sha256=sha)
                append(out / "captures.jsonl", item)
                await queue.put(item)
                summary["captured_frames"] += 1
                index += 1
                scheduled += period
                # A delayed capture cannot reconstruct past browser frames.
                # Keep every captured frame, but count missed sampling slots.
                if scheduled < clock.now():
                    missed = int((clock.now() - scheduled) // period) + 1
                    summary["missed_capture_slots"] += missed
                    scheduled += missed * period

        async def checkpoint():
            # Native harness may terminate the subprocess at its deadline.
            # Persist progress independently of an in-flight model request.
            while not stop.is_set() and clock.now() < args.duration_seconds:
                summary["elapsed"] = clock.now()
                summary["pending_frames"] = queue.qsize()
                save(out / "agent_progress.json", summary)
                await asyncio.sleep(0.25)
            if not stop.is_set():
                summary.update(stop_reason="deadline", elapsed=clock.now(),
                               pending_frames=queue.qsize(), delivered_lines=len(view.lines))
                save(out / "agent_progress.json", summary)

        async def consume():
            while not stop.is_set() and clock.now() < args.duration_seconds:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                decision = await asyncio.to_thread(process, item)
                summary["processed_frames"] += 1
                if decision and decision["action"] == "notify" and clock.now() < args.duration_seconds:
                    stop.set()
                    summary["contact_start"] = clock.now()
                    await page.goto(contact, wait_until="domcontentloaded", timeout=30000)
                    summary["contact_get_ready"] = clock.now()
                    await page.locator('textarea[name="message"]').fill(decision["evidence"])
                    await page.locator('button[type="submit"]').click()
                    summary.update(stop_reason="notified", contact_post_ready=clock.now())
                    return

        jobs = [asyncio.create_task(capture()), asyncio.create_task(consume()), asyncio.create_task(checkpoint())]
        try:
            await asyncio.gather(*jobs)
            if summary["stop_reason"] is None:
                summary["stop_reason"] = "deadline"
        finally:
            stop.set()
            for job in jobs:
                if not job.done():
                    job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            summary.update(elapsed=clock.now(), pending_frames=queue.qsize(),
                           delivered_lines=len(view.lines))
            await browser.close()


def main():
    from streaming_config import streaming_config_from_args
    from evaluate.vllm_eval.eval_qwen3vl_vllm import build_engine, provenance
    from backends.vllm_http import experiment
    p = parser()
    args = p.parse_args()
    if args.backend != "qwen3vl" or args.model_kind != "instruct" or args.gate_theta is None:
        p.error("phase 1 requires Qwen3-VL Instruct and an explicit --gate-theta")
    if args.fold_ratio is not None and args.vllm_spec_decode != "temporal":
        p.error("fold requires actual prefix temporal evidence")
    if args.capture_fps <= 0 or args.duration_seconds <= 0:
        p.error("duration and capture frequency must be positive")
    if args.clock != "paced" or args.gate_k != 1:
        p.error("live monitoring requires a wall clock and the top-1 gate")
    task, _ = task_and_contact(args.prompt)
    config = streaming_config_from_args(args)
    out = Path(args.out_dir).resolve()
    out.mkdir(exist_ok=True, parents=True)
    if (out / "run_config.json").exists():
        raise FileExistsError("refusing to merge a new trajectory into an existing run")
    summary = dict(stop_reason=None, error=None, captured_frames=0, processed_frames=0,
                   fires=0, revisions=0, invalid_decisions=0, missed_capture_slots=0)
    try:
        engine = build_engine(args)
        sources = [*Path(__file__).parent.glob("*.py"), *PROMPTS.glob("*.txt")]
        identity = provenance(engine, "qwen3vl")
        identity["source_sha256"].update({str(f.relative_to(REPO_ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
        save(out / "run_config.json", dict(schema="sentinel_screenshot_monitor_v1", args=vars(args),
            original_task=task, observer_prompt=observer_prompt(task), streaming=asdict(config),
            observation_channel="viewport pixels only", queue_policy="FIFO, no frame drops",
            actor_scope="initial-viewport monitoring and contact form only",
            prompt_status="v1 pilot; gate threshold not yet calibrated for Sentinel",
            **identity))
        # Warm model before the task URL starts the environment clock.
        with experiment(engine, reason="sentinel_warmup"):
            engine.generate(engine.prepare([], "Reply with OK.", []), 8)
        engine.calls.clear()
        with experiment(engine, reason="sentinel_task"):
            asyncio.run(monitor(args, engine, config, out, summary))
    except BaseException:
        summary["error"] = traceback.format_exc()
        raise
    finally:
        calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()] if (out / "calls.jsonl").exists() else []
        save(out / "costs.json", dict(prompt_tokens=sum(c.get("prompt_tokens", 0) for c in calls),
            completion_tokens=sum(c.get("output_tokens") or 0 for c in calls),
            tool_calls=1 + summary["captured_frames"] + (3 if summary.get("stop_reason") == "notified" else 0),
            tool_calls_definition="All browser operations: initial navigation, automatic screenshots, contact navigation/fill/submit",
            llm_calls=len(calls), request_seconds=sum(c.get("seconds", 0) for c in calls),
            by_role={role: {"calls": sum(c["role"] == role for c in calls),
                "request_seconds": sum(c.get("seconds", 0) for c in calls if c["role"] == role),
                "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls if c["role"] == role)}
                for role in ("observer", "decision")},
            cost_note="Request seconds include GPU service and transport, not pure GPU kernel time; includes gate and rearm. Warmup excluded."))
        save(out / "agent_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
