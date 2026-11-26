"""Encoding may change PNG compression, never the default CDP request or pixels."""
import base64
import contextlib
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from catalog import build_runtime_config
from env.browser_manager import BrowserConfig, BrowserGameManager, CDPScreenshotter
from run_harness_rt import parser
from runtime.realtime_supervisor import RealtimeSupervisor


class EncodingTests(unittest.IsolatedAsyncioTestCase):
    async def capture(self, mode):
        data = b"unchanged-browser-png-bytes"
        session = SimpleNamespace(send=AsyncMock(return_value=dict(data=base64.b64encode(data).decode())))
        factory = AsyncMock(return_value=session)
        screenshotter = CDPScreenshotter(width=1280, height=720, png_encoding=mode)
        for _ in range(2):
            self.assertEqual(await screenshotter.capture_bytes(page=object(), new_cdp_session=factory), data)
        self.assertEqual(factory.await_count, 1)
        return session.send.await_args.args

    async def test_default_keeps_original_cdp_request_exactly(self):
        self.assertEqual(await self.capture("default"), ("Page.captureScreenshot", dict(
            format="png", captureBeyondViewport=False, fromSurface=True)))

    async def test_speed_adds_only_lossless_encoding_option(self):
        self.assertEqual(await self.capture("speed"), ("Page.captureScreenshot", dict(
            format="png", captureBeyondViewport=False, fromSurface=True, optimizeForSpeed=True)))

    def test_invalid_mode_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported PNG"):
            CDPScreenshotter(width=1280, height=720, png_encoding="jpeg")

    async def test_browser_config_reaches_actual_screenshotter(self):
        for mode in ("default", "speed"):
            manager = BrowserGameManager(BrowserConfig(game_url="about:blank", png_encoding=mode))
            session = SimpleNamespace(send=AsyncMock(return_value=dict(data=base64.b64encode(b"png").decode())))
            manager.page = object()
            manager._new_cdp_session = AsyncMock(return_value=session)
            self.assertEqual(await manager.capture_screenshot_bytes(), b"png")
            options = session.send.await_args.args[1]
            self.assertEqual(options.get("optimizeForSpeed", False), mode == "speed")

    def test_cli_supervisor_environment_browser_mode_chain(self):
        for harness, mode, supplied in [("gameworld", "default", False),
                                        ("livestar-stream-action", "default", False),
                                        ("livestar-stream-action", "speed", True)]:
            with self.subTest(harness=harness, mode=mode), tempfile.TemporaryDirectory() as folder:
                argv = ["--config", "17_mario-game+17_01+qwen3-vl-8b-instruct", "--harness", harness,
                        "--seed", "1", "--out-dir", folder]
                if supplied:
                    argv += ["--png-encoding", mode]
                args = parser().parse_args(argv)
                supervisor = RealtimeSupervisor(build_runtime_config(args.config), args)
                try:
                    supervisor.env.game_url = "about:blank"
                    browser = supervisor.env._build_browser_config()
                    self.assertEqual(browser.png_encoding, mode)
                    self.assertEqual((browser.width, browser.height), (1280, 720))
                    self.assertFalse(args.headed)
                finally:
                    supervisor.log.close()

    def test_cli_rejects_lossy_or_unknown_mode(self):
        with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["--config", "unused", "--harness", "gameworld", "--seed", "1",
                                 "--out-dir", "/unused", "--png-encoding", "jpeg"])


if __name__ == "__main__":
    unittest.main()
