"""Shared, auditable browser startup for Native and streaming evaluations."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

from .recorded import recorded_path
import threading
import time
from urllib.parse import quote, urlparse
import xml.etree.ElementTree as ET

import requests

from .native_model import write_json


HOLD_PLAYBACK = r"""(() => {
    const play = HTMLMediaElement.prototype.play;
    const pending = new Map();
    let holding = true;
    HTMLMediaElement.prototype.play = function(...args) {
        if (!holding) return play.apply(this, args);
        return new Promise((resolve, reject) => {
            const entries = pending.get(this) || [];
            entries.push({resolve, reject, args});
            pending.set(this, entries);
        });
    };
    window.__livingScreenStartup = {
        release() {
            holding = false;
            HTMLMediaElement.prototype.play = play;
            for (const [video, entries] of pending) {
                // Preserve the page's original play promise/catch handlers,
                // including its own muted-autoplay fallback.
                play.apply(video, entries[0].args).then(
                    () => entries.forEach(e => e.resolve()),
                    error => entries.forEach(e => e.reject(error)));
            }
            pending.clear();
        }
    };
})();"""

READY = r"""() => {
    const video = document.querySelector('.main-video');
    const visible = e => {
        const r = e.getBoundingClientRect(), s = getComputedStyle(e);
        return r.width > 0 && r.height > 0 && r.bottom > 0 && r.right > 0 &&
            r.top < innerHeight && r.left < innerWidth &&
            s.display !== 'none' && s.visibility !== 'hidden';
    };
    if (video && video.error) throw Error('Initial video failed: ' + video.error.code);
    for (const image of [...document.images].filter(visible)) {
        if (image.complete && image.naturalWidth === 0)
            throw Error('Visible image failed: ' + image.currentSrc);
    }
    return video && !video.error && video.readyState >= 2 && !video.seeking &&
        Number.isFinite(video.duration) && video.duration > 0 &&
        [...document.images].filter(visible).every(i => i.complete && i.naturalWidth > 0) &&
        ![...document.querySelectorAll('i[data-lucide]')].some(visible);
}"""

PAINT = r"""async timeout => {
    let timer;
    try {
        return await Promise.race([new Promise((_, reject) => {
            timer = setTimeout(() => reject(Error('Startup paint timed out')), timeout);
        }), (async () => {
            if (document.fonts) await document.fonts.ready;
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
            const v = document.querySelector('.main-video');
            return {current_time: v.currentTime, duration: v.duration,
                ready_state: v.readyState, paused: v.paused, video_src: v.currentSrc};
        })()]);
    } finally { clearTimeout(timer); }
}"""


def add_browser_arguments(parser):
    parser.add_argument('--browser-startup', choices=('stable', 'legacy'), default='stable',
        help='stable waits for resources and captures a decoded frame at t=0; legacy reproduces old startup')
    parser.add_argument('--browser-asset-cache', type=Path,
        help='shared immutable URL/content cache for DiceBear avatars')
    parser.add_argument('--browser-ready-timeout', type=float, default=60,
        help='browser readiness deadline in seconds (default:60)')


class AvatarCache:
    """Fetch each original URL once; verify cached bytes on every use."""

    def __init__(self, directory, fetch=None):
        self.directory = recorded_path(directory)
        self.fetch = fetch or requests.get

    def get(self, url):
        parsed = urlparse(url)
        if parsed.scheme != 'https' or parsed.netloc != 'api.dicebear.com' or parsed.path != '/7.x/avataaars/svg':
            raise ValueError('Unsupported avatar URL: ' + url)
        self.directory.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(url.encode()).hexdigest()
        metadata, content = self.directory / (key + '.json'), self.directory / (key + '.svg')
        with (self.directory / (key + '.lock')).open('a') as lock:
            # The shared evaluation volume is FUSE: even blocking flock can
            # return EAGAIN under contention. Wait for the asset lock here;
            # never turn a concurrent cache read into a failed page resource.
            deadline = time.monotonic() + 60
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as error:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Avatar cache lock timed out: ' + url) from error
                    time.sleep(.01)
                except InterruptedError:
                    continue
            if metadata.exists():
                record = json.loads(metadata.read_text())
                raw = content.read_bytes()
                if record['url'] != url or hashlib.sha256(raw).hexdigest() != record['sha256']:
                    raise ValueError('Cached avatar changed: ' + str(content))
            else:
                response = self.fetch(url, timeout=(5, 15))
                response.raise_for_status()
                raw = response.content
                mime = response.headers.get('Content-Type', '').split(';')[0].strip()
                if mime != 'image/svg+xml' or ET.fromstring(raw).tag != '{http://www.w3.org/2000/svg}svg':
                    raise ValueError('Avatar response is not SVG: ' + url)
                record = dict(url=url, sha256=hashlib.sha256(raw).hexdigest(),
                    bytes=len(raw), content_type=mime, artifact=str(content.resolve()))
                content.write_bytes(raw)
                write_json(metadata, record)
        return raw, record


class BrowserStartup:
    def __init__(self, mode, lucide, cache, out, timeout=60):
        if mode not in ('stable', 'legacy') or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Invalid browser startup policy/deadline')
        self.mode, self.lucide, self.out = mode, recorded_path(lucide), Path(out)
        self.timeout = timeout
        self.cache = AvatarCache(cache)
        self.lucide_sha256 = hashlib.sha256(self.lucide.read_bytes()).hexdigest()
        self.lock = threading.Lock()
        self.assets, self.failures = {}, []

    @classmethod
    def from_args(cls, args, repo, out):
        cache = args.browser_asset_cache or repo / 'eval_result/livingscreen/livingscreen_browser_assets_v1'
        return cls(args.browser_startup, recorded_path(args.lucide_script).resolve(strict=True),
            recorded_path(cache).resolve(), out, args.browser_ready_timeout)

    def protocol(self):
        return dict(policy='livingscreen_browser_startup_v1' if self.mode == 'stable' else 'legacy',
            ready_timeout_seconds=self.timeout, asset_cache=str(self.cache.directory),
            avatars='original DiceBear7 SVG; first fetch pinned by URL/SHA256; no placeholder fallback' if self.mode == 'stable' else 'live network',
            asset_warmup='task authors, comments/replies and Agent_User before browser launch' if self.mode == 'stable' else None,
            first_observation='decoded t=0 PNG; playback resumes before first screenshot returns' if self.mode == 'stable' else 'DOM content loaded',
            playback_during_inference='original realtime playback',
            timing='warmup/readiness remain included in existing episode timer and are logged separately')

    def pin_asset(self, url):
        raw, record = self.cache.get(url)
        with self.lock:
            self.assets[url] = record
            self.save_resources()
        return raw

    def warm_assets(self, data, directory):
        urls = set()
        prefix = 'https://api.dicebear.com/7.x/avataaars/svg?seed='
        def visit(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in ('author', 'user') and isinstance(item, str):
                        # Authors are literal HTML URLs; comment users use the
                        # page's encodeURIComponent. Preserve both semantics.
                        seed = quote(item, safe="~()*!.'-_") if key == 'user' else item
                        urls.add(requests.Request('GET', prefix + seed).prepare().url.split('#', 1)[0])
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
        visit(data)
        urls.add(prefix + 'Agent_User')
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(self.pin_asset, sorted(urls)):
                pass
        write_json(Path(directory) / 'browser_asset_warmup.json',
            dict(urls=sorted(urls), seconds=time.monotonic() - started))

    def verify_resources(self):
        return (hashlib.sha256(self.lucide.read_bytes()).hexdigest() == self.lucide_sha256
            and all(hashlib.sha256(recorded_path(record['artifact']).read_bytes()).hexdigest() == record['sha256']
                    for record in self.assets.values()))

    def configure_context(self, context):
        context.route('https://unpkg.com/lucide@latest', lambda route:
            route.fulfill(path=str(self.lucide), content_type='application/javascript'))
        if self.mode == 'legacy':
            return
        context.add_init_script(HOLD_PLAYBACK)
        failures = []
        context._livingscreen_resource_failures = failures

        def avatar(route):
            url = route.request.url
            try:
                raw = self.pin_asset(url)
                route.fulfill(body=raw, content_type='image/svg+xml')
            except Exception as error:
                failure = dict(url=url, error=str(error))
                failures.append(failure)
                with self.lock:
                    self.failures.append(failure)
                    self.save_resources()
                route.abort('failed')

        context.route('https://api.dicebear.com/**', avatar)

    def save_resources(self):
        write_json(self.out / 'browser_resources.json', dict(policy=self.protocol(),
            assets=self.assets, failures=self.failures))

    def prepare(self, page, directory):
        started = time.monotonic()
        def remaining_ms():
            remaining = self.timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('Browser readiness deadline exceeded')
            return remaining * 1000
        page.wait_for_function(READY, timeout=remaining_ms())
        page.evaluate("() => { const v = document.querySelector('.main-video'); v.pause(); v.currentTime = 0; }")
        page.wait_for_function(READY, timeout=remaining_ms())
        state = page.evaluate(PAINT, remaining_ms())
        if state['current_time'] != 0 or not state['paused']:
            raise RuntimeError('Initial video is not held at t=0')
        failures = page.context._livingscreen_resource_failures
        if failures:
            raise RuntimeError('Browser resources failed: ' + json.dumps(failures))
        png = page.screenshot(type='png', timeout=remaining_ms())
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'initial_observation.png').write_bytes(png)
        evidence = dict(policy=self.protocol(), video=state,
            png_sha256=hashlib.sha256(png).hexdigest(), readiness_seconds=time.monotonic() - started,
            playback_released=False)
        write_json(directory / 'browser_startup.json', evidence)
        return png, evidence

    def release(self, page, directory, evidence):
        page.evaluate('() => window.__livingScreenStartup.release()')
        # Await the original observer's play/catch path, not a synthetic play.
        page.wait_for_function("() => !document.querySelector('.main-video').paused",
            timeout=self.timeout * 1000)
        evidence.update(playback_released=True, released_unix=time.time())
        write_json(Path(directory) / 'browser_startup.json', evidence)

    def record_failure(self, directory, error, started=None):
        directory = Path(directory)
        write_json(directory / 'browser_startup_error.json', dict(error=str(error)))
        if started is not None:
            ended = time.time()
            write_json(directory / 'timing.json', dict(task_started_unix=started,
                agent_loop_ended_unix=ended, episode_to_agent_end_seconds=ended-started))

    def install(self, env_module, task_directory, task_started=None):
        """Patch only wrapper-owned startup; commands retain one queue result."""
        if self.mode == 'legacy':
            return lambda: None
        cls = env_module.PlaywrightThread
        initialize, execute, send = cls.__init__, cls._execute_command, cls.send_command
        env_cls = getattr(env_module, 'VideoAgentEnv', None)
        env_initialize = env_cls.__init__ if env_cls else None
        policy = self

        def init(thread, *args, **kwargs):
            initialize(thread, *args, **kwargs)
            thread._startup_directory = Path(task_directory())
            thread._startup_observation = None
            thread._startup_task_started = task_started() if task_started else None

        def command(thread, cmd):
            if cmd.get('type') == 'goto':
                try:
                    thread.page.goto(cmd['url'], wait_until='domcontentloaded', timeout=policy.timeout * 1000)
                    thread._startup_observation = policy.prepare(thread.page, thread._startup_directory)
                    thread.result_queue.put(('success', None))
                except Exception as error:
                    policy.record_failure(thread._startup_directory, error, thread._startup_task_started)
                    thread.result_queue.put(('error', str(error)))
                return
            if cmd.get('type') == 'screenshot' and thread._startup_observation is not None:
                try:
                    png, evidence = thread._startup_observation
                    policy.release(thread.page, thread._startup_directory, evidence)
                    thread._startup_observation = None
                    thread.result_queue.put(('success', png))
                except Exception as error:
                    policy.record_failure(thread._startup_directory, error, thread._startup_task_started)
                    thread.result_queue.put(('error', str(error)))
                return
            return execute(thread, cmd)

        def send_command(thread, cmd, timeout=30):
            if cmd.get('type') == 'goto' or (cmd.get('type') == 'screenshot' and thread._startup_observation is not None):
                timeout = max(timeout, policy.timeout * 3 + 30)
            return send(thread, cmd, timeout=timeout)

        cls.__init__, cls._execute_command, cls.send_command = init, command, send_command

        if env_cls:
            def init_env(env, *args, **kwargs):
                directory = Path(task_directory())
                try:
                    data = kwargs.get('data', args[0] if args else [])
                    policy.warm_assets(data, directory)
                    env_initialize(env, *args, **kwargs)
                except Exception as error:
                    policy.record_failure(directory, error, task_started() if task_started else None)
                    if hasattr(env, 'playwright_thread'):
                        env.playwright_thread.stop()
                    raise
            env_cls.__init__ = init_env

        def restore():
            cls.__init__, cls._execute_command, cls.send_command = initialize, execute, send
            if env_cls:
                env_cls.__init__ = env_initialize

        return restore
