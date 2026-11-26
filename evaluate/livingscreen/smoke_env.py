"""CPU smoke test of the LivingScreen harness, with a scripted model and no GPU.

Runs one episode through LivingScreen's own `main_threaded.worker` (Flask backend,
Playwright, `watch` recording, scoring), then records one more watch and freezes it
as a LiveStar frame manifest, which `inference.streaming_arrival.load_manifest`
must accept.

    python -m evaluate.livingscreen.smoke_env --livingscreen <LivingScreen copy with static/data> \
        --feed LiveBot/smoke/a LiveBot/smoke/b --out <dir>
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import sys

import cv2
import numpy as np

from evaluate.livingscreen.screen_manifest import write_screen_manifest
from inference.streaming_arrival import load_manifest

SCRIPT = [
    ("watch", {"seconds": 4, "fps": 1}),
    ("swipe", {"x1": 500, "y1": 800, "x2": 500, "y2": 200}),
    ("watch", {"seconds": 3, "fps": 1}),
    ("answer", {"text": "A"}),
    ("finish", {}),
]


def scripted_chat_class(llms):
    class ScriptedChat(llms.BaseModel):
        def __init__(self):
            self.step = 0

        def chat(self, messages, tools=None, **kwargs):
            name, args = SCRIPT[min(self.step, len(SCRIPT) - 1)]
            self.step += 1
            call = llms.ToolCall(id=f"call_{self.step}",
                                 function=llms.FunctionCall(name=name, arguments=json.dumps(args)))
            return llms.ChatResponse(content="", tool_calls=[call])
    return ScriptedChat


def patch_evaluate(env_module):
    """LivingScreen passes `timeout=` to `Page.evaluate`, which Playwright does not accept.

    This breaks `check_playback` (the gui_temporal_pause grader); drop the argument.
    """
    original = env_module.PlaywrightThread._execute_command

    def execute(self, cmd):
        if cmd.get("type") != "evaluate":
            return original(self, cmd)
        try:
            self.result_queue.put(("success", self.page.evaluate(cmd["script"])))
        except Exception as e:
            self.result_queue.put(("error", str(e)))
    env_module.PlaywrightThread._execute_command = execute


def frame_motion(frames_b64):
    """Mean absolute pixel change between consecutive screenshots (0 = frozen screen)."""
    imgs = [cv2.imdecode(np.frombuffer(base64.b64decode(f), np.uint8), cv2.IMREAD_GRAYSCALE)
            for f in frames_b64]
    return [float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) for a, b in zip(imgs, imgs[1:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--livingscreen", required=True)
    ap.add_argument("--feed", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5600)
    ap.add_argument("--browser-executable", type=Path,
                    help="use an existing Chrome executable when the default headless shell is absent")
    ap.add_argument("--lucide-script", type=Path,
                    help="serve an exact cached copy of the page's external lucide script")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    livingscreen = Path(args.livingscreen).resolve()
    lucide = args.lucide_script.resolve(strict=True) if args.lucide_script else None
    repo = Path.cwd()
    # LivingScreen resolves templates, static/ and data paths against its cwd, and
    # starts the backend with the bare `python` on PATH.
    if args.browser_executable:
        from playwright.sync_api import BrowserType
        executable = str(args.browser_executable.resolve(strict=True))
        original_launch = BrowserType.launch

        def launch(self, *launch_args, **kwargs):
            kwargs.setdefault("executable_path", executable)
            return original_launch(self, *launch_args, **kwargs)

        BrowserType.launch = launch
    if lucide:
        from playwright.sync_api import Browser
        original_context = Browser.new_context

        def new_context(self, *context_args, **kwargs):
            context = original_context(self, *context_args, **kwargs)
            context.route("https://unpkg.com/lucide@latest", lambda route:
                          route.fulfill(path=str(lucide), content_type="application/javascript"))
            return context

        Browser.new_context = new_context
    os.chdir(livingscreen)
    sys.path.insert(0, str(livingscreen))
    sys.path.insert(1, str(repo))
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    import env as env_module
    import llms
    import main_threaded as mt
    from env import VideoAgentEnv
    from utils import feed2data

    patch_evaluate(env_module)
    mt.ScriptedChat = scripted_chat_class(llms)
    item = {"task_id": "smoke_1", "instruction": "smoke", "video_feed": args.feed,
            "eval_type": "label", "eval_config": [{"answer": "A"}]}
    tasks, results = Queue(), Queue()
    tasks.put(item)
    mt.worker(tasks, results, 0, args.port, True, True, False, 1, len(SCRIPT), str(out / "logs"),
              "smoke", "ScriptedChat", "default")
    worker_result = results.get_nowait()
    print("worker:", worker_result)
    if not worker_result[1]:
        raise RuntimeError("Scripted worker failed: {}".format(worker_result))
    log = json.loads((out / "logs" / "smoke_1" / "log.json").read_text())
    calls = [c["function"] for m in log["history"] for c in (m.get("tool_calls") or [])]
    print("result:", log["result"], "| NS:", len(calls),
          "| watched s:", sum(json.loads(c["arguments"])["seconds"] for c in calls if c["name"] == "watch"))
    print("saved:", sorted(p.name for p in (out / "logs" / "smoke_1").iterdir()))
    cap = cv2.VideoCapture(str(out / "logs" / "smoke_1" / "step_1.mp4"))
    rec = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rec.append(base64.b64encode(cv2.imencode(".png", frame)[1].tobytes()).decode())
    print("step_1.mp4 frames:", len(rec), "| motion:", [round(x, 2) for x in frame_motion(rec)])
    cap.release()
    if not rec or not any(x > 0 for x in frame_motion(rec)):
        raise RuntimeError("Worker recording is empty or frozen")

    backend = mt.start_backend_server(args.port)
    env = None
    try:
        env = VideoAgentEnv(data=feed2data(args.feed), port=args.port)
        state = env.playwright_thread.send_command({"type": "evaluate", "script":
            "() => [...document.querySelectorAll('.main-video')].map(v => "
            "({t: v.currentTime, d: Number.isFinite(v.duration) ? v.duration : null, "
            "rs: v.readyState, err: v.error && v.error.code}))"})
        print("videos in page:", state)
        frames = env.get_recording(6, fps=1, use_video=False)["frames"]
        after_state = env.playwright_thread.send_command({"type": "evaluate", "script":
            "() => [...document.querySelectorAll('.main-video')].map(v => "
            "({t: v.currentTime, d: Number.isFinite(v.duration) ? v.duration : null, "
            "rs: v.readyState, err: v.error && v.error.code}))"})
        print("videos after watch:", after_state)
        if not after_state or not any(v["t"] > 0 and v["rs"] >= 2 and not v["err"] for v in after_state):
            raise RuntimeError("No video decoded and advanced during watch")
        print("watch frames:", len(frames), "| screen motion between frames:",
              [round(x, 2) for x in frame_motion(frames)])
        manifest = write_screen_manifest(frames, out / "screen_inputs", "smoke_1-w0", fps=1)
        videos, digest = load_manifest(manifest)
        first = next(iter(videos.values()))
        print("manifest ok:", manifest, "| frames:", len(first), "| sha:", digest[:12],
              "| image size:", cv2.imread(first[0].path).shape)
        motion = frame_motion(frames)
        if not frames or not any(x > 0 for x in motion):
            raise RuntimeError("Watch screenshots are empty or frozen")
        summary = {"feed": args.feed, "worker_result": worker_result, "result": log["result"],
                   "tool_calls": len(calls), "recorded_frames": len(rec),
                   "recording_motion": frame_motion(rec), "watch_frames": len(frames),
                   "watch_motion": motion, "video_state": state, "video_state_after_watch": after_state,
                   "manifest": str(manifest), "manifest_sha256": digest,
                   "browser_executable": str(args.browser_executable) if args.browser_executable else None,
                   "lucide_script": str(lucide) if lucide else None,
                   "lucide_sha256": hashlib.sha256(lucide.read_bytes()).hexdigest() if lucide else None,
                   "limits": "Scripted CPU/browser smoke; not a model benchmark result"}
        (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    finally:
        if env is not None:
            env.close()
        backend.terminate()
        backend.wait()


if __name__ == "__main__":
    main()
