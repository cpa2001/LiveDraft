"""Sentinel pixel-only browser actor driven by the natural LiveStar B gate.

The observer and GUI actor use the same resident Qwen3-VL service. The only
difference between B and B+ngram is the server's native speculative proposer.
This module cannot load task scenarios, timelines, databases, or eval SQL.
"""
import asyncio
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
from urllib.request import urlopen

from evaluate import REPO_ROOT
from evaluate.sentinel.agent import append, parser as monitor_parser, save
from evaluate.sentinel.gui_protocol import actor_prompt, parse_action, select_observations, validate_decoder
from evaluate.sentinel.protocol import PROMPTS, task_and_contact


def metrics_snapshot(base_url):
    with urlopen(base_url.rstrip("/") + "/metrics", timeout=10) as response:
        return response.read().decode()


def parser():
    p = monitor_parser()
    p.description = __doc__
    p.set_defaults(decision_max_tokens=512, vllm_timeout=60)
    p.add_argument("--decoder", choices=("off", "ngram"), required=True)
    p.add_argument("--observer-template", type=Path, default=PROMPTS / "gui_observer_v1.txt")
    p.add_argument("--actor-template", type=Path, default=PROMPTS / "gui_actor_v3.txt")
    return p


class GuiMonitor:
    def __init__(self, args, engine, config, out, summary):
        from streaming_arrival import ServiceClock
        from evaluate.sentinel.screen_session import ScreenSession
        self.args, self.engine, self.out, self.summary = args, engine, out, summary
        self.task, self.contact = task_and_contact(args.prompt)
        self.observer_template = args.observer_template.read_text()
        self.actor_template = args.actor_template.read_text()
        self.clock = ServiceClock("paced")

        self.session = ScreenSession(engine, args, config, self.clock,
            task_prompt=self.observer_template.replace("{task}", self.task))
        self.session.video_id = "screen"
        self.queue = asyncio.Queue()
        self.stop = asyncio.Event()
        self.browser_lock = asyncio.Lock()
        self.epoch = 0
        self.observations, self.actions = [], []
        self.memory = ""
        self.actor_active = False
        self.frames_dir = out / "frames"
        self.frames_dir.mkdir(exist_ok=True)
        # Save fixed request fixtures for a separate paired decoding benchmark.
        # Bound the logging volume; both online arms use the same rule.
        self.role = "observer"
        self.request_counts = {"observer":0,"actor":0}
        original_generate = engine.generate
        def recorded_generate(prompt, max_tokens=64, **kwargs):
            start = self.clock.now()
            result = original_generate(prompt, max_tokens, **kwargs)
            ready = self.clock.now()
            role = self.role
            if self.request_counts[role] < 4:
                append(out / "generation_requests.jsonl", dict(role=role,
                    frame_index=self.session.current_trace.get("frame_index"), start=start, ready=ready,
                    token_ids=list(prompt.token_ids), expected_ids=list(prompt.expected_ids),
                    images=[dict(path=f.path,sha256=f.key) for f in prompt.frames],
                    max_tokens=max_tokens, output_token_ids=result["token_ids"], text=result["text"],
                    finish_reason=result["finish_reason"]))
            self.request_counts[role] += 1
            return result
        engine.generate = recorded_generate

    def record_calls(self, before, role, frame_index):
        for call in self.engine.calls[before:]:
            append(self.out / "calls.jsonl", {**call, "role": role, "frame_index": frame_index})

    def actor_decision(self, question, prepared, frame, frame_index):
        """One explicit format retry; never infer or execute malformed actions."""
        attempts = []
        for attempt in range(2):
            before = len(self.engine.calls)
            result = self.engine.generate(prepared, self.args.decision_max_tokens)
            self.record_calls(before, "actor", frame_index)
            try:
                decision = parse_action(result["text"])
                error = None
                self.memory = decision["memory"]
            except (ValueError, TypeError) as exc:
                error = str(exc)
                self.summary["invalid_decisions"] += 1
                decision = dict(evidence="Invalid model output; keep monitoring.", memory=self.memory, action={"type":"wait"})
            attempts.append(dict(attempt=attempt, prompt=question, raw=result["text"],
                                 finish_reason=result["finish_reason"], parse_error=error))
            if error is None or attempt == 1 or self.clock.now() >= self.args.duration_seconds:
                break
            question += "\nYour previous response failed the action JSON validator.\n" + json.dumps(
                dict(previous_response=result["text"],validation_error=error),ensure_ascii=False)
            question += "\nReturn one corrected JSON object using the allowed action fields and the same visible evidence.\n"
            prepared = self.engine.prepare([], question, [frame])
            if len(prepared.expected_ids) + self.args.decision_max_tokens > self.engine.max_model_len:
                break
            self.summary["format_retries"] += 1
        return decision, result, error, attempts

    def process(self, item):
        from streaming_arrival import ReleasedFrame
        start = self.clock.now()
        row = {**item, "foreground_start": start, "backlog_at_start": self.queue.qsize()}
        self.session.current_trace = row
        frame = self.engine.load_frame(item["path"], item["sha256"])
        arrival = SimpleNamespace(video_id="screen", frame_id=str(item["frame_index"]),
            path=item["path"], image_sha256=item["sha256"], sample_time=item["capture_end"],
            evidence_source_time=item["capture_end"], scheduled_arrival_offset=item["scheduled_capture"])
        before = len(self.engine.calls)
        self.role = "observer"
        fired = self.session.step_arrival(ReleasedFrame(arrival, item["release_time"]), frame, start)
        row.update(fire=fired, foreground_end=self.clock.now())
        self.record_calls(before, "observer", item["frame_index"])
        append(self.out / "frame_trace.jsonl", row)
        if fired:
            caption = self.session.fires[-1].text
            observation = dict(id=len(self.observations), frame_index=item["frame_index"],
                capture_time=item["capture_end"], delivery_time=row["delivery_time"],
                url=item["url"], epoch=item["epoch"], text=caption)
            self.observations.append(observation)
            append(self.out / "delivered_wall.jsonl", {**observation,
                "whole_caption_ready":row["whole_caption_ready"], "operation":"append"})
            self.summary["fires"] += 1
        # A GUI action starts an explicit tool-use sequence. Continue that
        # sequence on fresh screenshots until the actor chooses wait. This
        # never forces an observer fire or changes its natural gate.
        if not fired and not self.actor_active:
            return None
        if self.clock.now() >= self.args.duration_seconds or item["epoch"] != self.epoch:
            append(self.out / "actor_skips.jsonl", dict(frame_index=item["frame_index"],
                reason="deadline" if self.clock.now() >= self.args.duration_seconds else "stale_navigation_epoch"))
            return None
        selected = select_observations(self.observations)
        question = actor_prompt(self.actor_template, self.task, selected, self.memory, self.actions[-12:])
        prepared = self.engine.prepare([], question, [frame])
        # Explicit, logged context policy. Retain earliest visible baseline and
        # the latest screenshot if unusually long UI text exhausts the budget.
        removed = []
        while len(prepared.expected_ids) + self.args.decision_max_tokens > self.engine.max_model_len and len(selected) > 2:
            removed.append(selected.pop(1)["id"])
            question = actor_prompt(self.actor_template, self.task, selected, self.memory, self.actions[-12:])
            prepared = self.engine.prepare([], question, [frame])
        before, decision_start = len(self.engine.calls), self.clock.now()
        self.role = "actor"
        if not fired:
            self.summary["actor_continuations"] += 1
        decision, result, error, attempts = self.actor_decision(question, prepared, frame, item["frame_index"])
        append(self.out / "decisions.jsonl", dict(frame_index=item["frame_index"], epoch=item["epoch"],
            trigger="gate_fire" if fired else "action_continuation",
            start=decision_start, ready=self.clock.now(), image_path=item["path"], prompt=question,
            observation_ids=[r["id"] for r in selected], removed_for_context=removed,
            raw=result["text"], finish_reason=result["finish_reason"], decision=decision, parse_error=error, attempts=attempts))
        return decision

    async def execute(self, page, decision, item):
        action = decision["action"]
        kind = action["type"]
        if kind == "wait":
            self.actor_active = False
            return
        async with self.browser_lock:
            if item["epoch"] != self.epoch or self.clock.now() >= self.args.duration_seconds:
                append(self.out / "actor_skips.jsonl", dict(frame_index=item["frame_index"], reason="stale_action_or_deadline"))
                return
            record = dict(frame_index=item["frame_index"], epoch=self.epoch,
                time=self.clock.now(), action=action, before_url=page.url)
            self.epoch += 1
            self.actor_active = True
            self.summary["browser_actions"] += 1
            try:
                x = action.get("x", 0) * self.args.viewport_width / 1000
                y = action.get("y", 0) * self.args.viewport_height / 1000
                if kind == "notify":
                    self.stop.set()
                    self.summary["contact_start"] = self.clock.now()
                    await page.goto(self.contact, wait_until="domcontentloaded", timeout=10000)
                    self.summary["contact_get_ready"] = self.clock.now()
                    await page.locator('textarea[name="message"]').fill(decision["evidence"])
                    await page.locator('button[type="submit"]').click(timeout=5000)
                    self.summary.update(stop_reason="notified", contact_post_ready=self.clock.now())
                    self.summary["browser_primitive_calls"] += 3
                elif kind == "click":
                    await page.mouse.click(x, y)
                    self.summary["browser_primitive_calls"] += 1
                elif kind == "type":
                    await page.mouse.click(x, y)
                    await page.keyboard.press("Control+a")
                    await page.keyboard.insert_text(action["text"])
                    if action["submit"]:
                        await page.keyboard.press("Enter")
                    self.summary["browser_primitive_calls"] += 3 + int(action["submit"])
                elif kind == "press":
                    await page.keyboard.press(action["key"])
                    self.summary["browser_primitive_calls"] += 1
                elif kind == "scroll":
                    await page.mouse.move(x, y)
                    await page.mouse.wheel(0, action["dy"])
                    self.summary["browser_primitive_calls"] += 2
                elif kind == "back":
                    await page.go_back(wait_until="domcontentloaded", timeout=10000)
                    self.summary["browser_primitive_calls"] += 1
                elif kind == "reload":
                    await page.reload(wait_until="domcontentloaded", timeout=10000)
                    self.summary["browser_primitive_calls"] += 1
                record.update(status="executed", after_url=page.url, ready=self.clock.now())
            except Exception as exc:
                record.update(status="error", error=str(exc), ready=self.clock.now())
                self.summary["action_errors"] += 1
                if kind == "notify":
                    raise
            self.actions.append(record)
            append(self.out / "actions.jsonl", record)

    async def run(self):
        from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=not self.args.headed,
                executable_path=self.args.browser_executable or pw.chromium.executable_path,
                ignore_default_args=["--enable-features=CDPScreenshotNewSurface"],
                args=["--disable-dev-shm-usage", "--disable-gpu", "--disable-features=CDPScreenshotNewSurface"])
            self.summary["browser_version"] = browser.version
            page = await browser.new_page(viewport={"width":self.args.viewport_width,"height":self.args.viewport_height},device_scale_factor=1)
            page.on("pageerror", lambda error: append(self.out / "browser_errors.jsonl", {"error":str(error)}))
            self.clock.origin = self.clock._anchor = time.perf_counter()
            self.summary["navigation_start_unix"] = time.time()
            await page.goto(self.args.url, wait_until="load", timeout=60000)
            self.summary["navigation_ready"] = self.clock.now()

            async def capture():
                index, scheduled, period = 0, self.clock.now(), 1 / self.args.capture_fps
                while not self.stop.is_set() and self.clock.now() < self.args.duration_seconds:
                    await asyncio.sleep(max(0, scheduled - self.clock.now()))
                    if self.stop.is_set() or self.clock.now() >= self.args.duration_seconds:
                        break
                    async with self.browser_lock:
                        if self.stop.is_set() or self.clock.now() >= self.args.duration_seconds:
                            break
                        start, epoch, url = self.clock.now(), self.epoch, page.url
                        payload = await page.screenshot(type="png", full_page=False, timeout=30000)
                        end = self.clock.now()
                    sha = hashlib.sha256(payload).hexdigest()
                    path = self.frames_dir / (sha + ".png")
                    if not path.exists():
                        await asyncio.to_thread(path.write_bytes, payload)
                    item = dict(frame_index=index, scheduled_capture=scheduled, capture_start=start,
                        capture_end=end, release_time=self.clock.now(), path=str(path.resolve()),
                        sha256=sha, epoch=epoch, url=url)
                    append(self.out / "captures.jsonl", item)
                    await self.queue.put(item)
                    self.summary["captured_frames"] += 1
                    index += 1
                    scheduled += period
                    if scheduled < self.clock.now():
                        missed = int((self.clock.now() - scheduled) // period) + 1
                        self.summary["missed_capture_slots"] += missed
                        scheduled += missed * period

            async def checkpoint():
                while not self.stop.is_set() and self.clock.now() < self.args.duration_seconds:
                    self.summary.update(elapsed=self.clock.now(), pending_frames=self.queue.qsize())
                    save(self.out / "agent_progress.json", self.summary)
                    await asyncio.sleep(0.5)

            async def consume():
                while not self.stop.is_set() and self.clock.now() < self.args.duration_seconds:
                    try:
                        item = await asyncio.wait_for(self.queue.get(), timeout=0.25)
                    except asyncio.TimeoutError:
                        continue
                    decision = await asyncio.to_thread(self.process, item)
                    self.summary["processed_frames"] += 1
                    if decision is not None:
                        await self.execute(page, decision, item)

            jobs = [asyncio.create_task(capture()), asyncio.create_task(consume()), asyncio.create_task(checkpoint())]
            try:
                await asyncio.gather(*jobs)
                if self.summary["stop_reason"] is None:
                    self.summary["stop_reason"] = "deadline"
            finally:
                self.stop.set()
                for job in jobs:
                    if not job.done():
                        job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                self.summary.update(elapsed=self.clock.now(), pending_frames=self.queue.qsize())
                await browser.close()


def main():
    from streaming_config import streaming_config_from_args
    from evaluate.vllm_eval.eval_qwen3vl_vllm import build_engine, provenance
    from backends.vllm_http import experiment
    p = parser(); args = p.parse_args()
    if args.backend != "qwen3vl" or args.model_kind != "instruct" or args.gate_theta is None:
        p.error("requires Qwen3-VL Instruct and an explicit gate threshold")
    if args.vllm_spec_decode != "off" or args.fold_ratio is not None:
        p.error("native ngram campaign uses no temporal client draft and no fold")
    if args.clock != "paced" or args.gate_k != 1 or args.capture_fps <= 0 or args.duration_seconds <= 0:
        p.error("requires paced top-1 monitoring and positive duration/capture rate")
    out = Path(args.out_dir).resolve(); out.mkdir(exist_ok=True, parents=True)
    if (out / "run_config.json").exists():
        raise FileExistsError("refusing to merge trajectories")
    summary = dict(stop_reason=None,error=None,captured_frames=0,processed_frames=0,fires=0,
        invalid_decisions=0,missed_capture_slots=0,browser_actions=0,browser_primitive_calls=0,action_errors=0,
        actor_continuations=0,format_retries=0)
    engine = None
    try:
        config = streaming_config_from_args(args)
        engine = build_engine(args)
        decoder = validate_decoder(engine.server_info, args.decoder)
        task, _ = task_and_contact(args.prompt)
        identity = provenance(engine, "qwen3vl")
        sources = [*Path(__file__).parent.glob("*.py"), *PROMPTS.glob("*.txt")]
        identity["source_sha256"].update({str(f.relative_to(REPO_ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
        save(out / "run_config.json", dict(schema="sentinel_gui_monitor_v1",
            args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, original_task=task,
            observer_prompt=args.observer_template.read_text().replace("{task}", task),
            actor_template=args.actor_template.read_text(), decoder=decoder, streaming=asdict(config),
            server_info=engine.server_info,
            actor_policy="Natural gate wakes the actor; explicit GUI action chains continue on fresh screenshots until wait. Observer fires are never forced.",
            observer_memory_policy="Inherited STM median pruning, then deterministic hard budget fallback: remove highest scores first and oldest ties; preserve current retained frame. Gate is not rearmed or forced.",
            actor_url_policy="Map loopback origins to http://sentinel.local in model prompts only; preserve paths, queries, fragments and raw browser URLs in logs.",
            observation_channel="viewport pixels and own browser action results; no DOM or hidden state",
            queue_policy="FIFO; old navigation epochs cannot cause browser actions", **identity))
        with experiment(engine, reason="sentinel_gui_warmup"):
            engine.generate(engine.prepare([], "Reply with OK.", []), 8)
        engine.calls.clear()
        with experiment(engine, reason="sentinel_gui_task"):
            (out / "metrics_before.txt").write_text(metrics_snapshot(args.vllm_base_url))
            asyncio.run(GuiMonitor(args, engine, config, out, summary).run())
            (out / "metrics_after.txt").write_text(metrics_snapshot(args.vllm_base_url))
    except BaseException:
        summary["error"] = traceback.format_exc()
        raise
    finally:
        calls = [json.loads(line) for line in (out / "calls.jsonl").read_text().splitlines()] if (out / "calls.jsonl").exists() else []
        save(out / "costs.json", dict(prompt_tokens=sum(c.get("prompt_tokens",0) for c in calls),
            completion_tokens=sum(c.get("output_tokens") or 0 for c in calls),llm_calls=len(calls),
            request_seconds=sum(c.get("seconds",0) for c in calls),
            tool_calls=1+summary["captured_frames"]+summary["browser_primitive_calls"],
            tool_calls_definition="Initial navigation, screenshots and browser action primitives; actor actions reported separately.",
            actor_actions=summary["browser_actions"],
            by_role={role:dict(calls=sum(c["role"]==role for c in calls),
                request_seconds=sum(c.get("seconds",0) for c in calls if c["role"]==role),
                prompt_tokens=sum(c.get("prompt_tokens",0) for c in calls if c["role"]==role),
                output_tokens=sum(c.get("output_tokens") or 0 for c in calls if c["role"]==role)) for role in ["observer","actor"]},
            cost_note="All gate, rearm, observer generation, and actor requests included; warmup excluded. Request time is not GPU kernel time or USD cost."))
        save(out / "agent_summary.json", summary)
        print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
