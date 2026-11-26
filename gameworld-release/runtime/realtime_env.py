"""Wall-clock environment. Only individual input submissions hold the screen lock."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from env.action_executor import ActionExecutor
from .env import GameEnv


class LockedInput:
    def __init__(self, target, env, device):
        self.target, self.env, self.device = target, env, device

    def __getattr__(self, name):
        async def call(*args, **kwargs):
            async with self.env._browser_lock:
                if name != "up" and self.env.input_guard:
                    self.env.input_guard()
                if name == 'up':
                    try:
                        if self.env.input_callback:
                            self.env.input_callback(self.device, name, args, kwargs)
                    finally:
                        # A logging failure must never prevent cancellation cleanup.
                        result = await getattr(self.target, name)(*args, **kwargs)
                    return result
                if self.env.input_callback:
                    self.env.input_callback(self.device, name, args, kwargs)
                return await getattr(self.target, name)(*args, **kwargs)
        return call


class RealtimeExecutor(ActionExecutor):
    """Use the native action duration and validation, including cancellation cleanup."""

    async def _release(self, *calls):
        async def release_all():
            for function, args, kwargs in calls:
                await function(*args, **kwargs)
        # Cancellation may arrive while normal key-up is waiting for the
        # screenshot/browser lock, not only during the key-hold sleep. Keep
        # ownership until every release completes, including repeated cancels.
        release = asyncio.create_task(release_all())
        cancelled = False
        while not release.done():
            try:
                await asyncio.shield(release)
            except asyncio.CancelledError:
                cancelled = True
        release.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _execute_press_key(self, action):
        key = action["key"]
        try:
            await self.page.keyboard.down(key)
            await asyncio.sleep(self._resolve_key_hold_duration(action))
        finally:
            await self._release((self.page.keyboard.up, (key,), {}))

    async def _execute_press_keys(self, action):
        pressed = []
        try:
            for key in action["keys"]:
                pressed.append(key)
                await self.page.keyboard.down(key)
            await asyncio.sleep(self._resolve_key_hold_duration(action))
        finally:
            await self._release(*[(self.page.keyboard.up, (key,), {}) for key in reversed(pressed)])

    async def _execute_click_hold(self, action):
        button = action.get("button", "left")
        await self.page.mouse.move(action["x"], action["y"])
        try:
            await self.page.mouse.down(button=button)
            await asyncio.sleep(self._resolve_mouse_action_duration(action))
        finally:
            await self._release((self.page.mouse.up, (), {"button":button}))

    async def _execute_drag(self, action):
        # Native drag timing, with a release even on cancellation.
        try:
            await super()._execute_drag(action)
        finally:
            await self._release((self.page.mouse.up, (), {"button":action.get("button", "left")}))


class RealtimeEnv(GameEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_lock = asyncio.Lock()
        self.input_guard = None
        self.input_callback = None
        self.wait_callback = None

    async def capture_pixels(self, clock):
        manager = self._require_game_manager()
        async with self._browser_lock:
            started = clock()
            pixels = await manager.capture_screenshot_bytes()
            ended = clock()
        return pixels, started, ended

    def _get_executor(self, agent):
        if agent.agent_id not in self._executors:
            page = self._require_game_manager().page
            proxy = SimpleNamespace(
                keyboard=LockedInput(page.keyboard, self, "keyboard"),
                mouse=LockedInput(page.mouse, self, "mouse"),
            )
            self._executors[agent.agent_id] = RealtimeExecutor(proxy, agent.controls)
        return self._executors[agent.agent_id]

    async def execute_action(self, agent, action):
        async with self.action_lock:
            if self.input_guard:
                self.input_guard()
            if isinstance(action, dict) and action.get("action") == "wait" and self.wait_callback:
                self.wait_callback()
            await self._get_executor(agent).execute_actions(self._normalize_action_batch(action))

    async def reset_game(self):
        async with self.action_lock:
            return await super().reset_game()

    async def pause_game(self):
        raise RuntimeError("Pausing is forbidden by the real-time protocol")
