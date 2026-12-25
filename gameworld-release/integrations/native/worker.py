"""Run original General and Coordinator in an isolated Native process."""

import argparse
import asyncio
import dataclasses
import importlib
import json
import pathlib
import sys
import time
from typing import Any


def save(path: pathlib.Path, value: dict[str, Any]) -> None:
    """Writes a new run artifact."""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=str, allow_nan=False)


def load_profile(path: pathlib.Path) -> dict[str, Any]:
    """Checks the Native-only profile before importing a client."""
    profile = json.loads(path.read_text(encoding="utf-8"))
    if (
        profile.get("schema_version") != 1
        or profile.get("kind") != "native_baseline"
        or profile.get("runtime") != "upstream"
        or profile.get("max_steps") != 400
        or profile.get("max_tokens") != 2048
        or profile.get("memory_rounds") != 2
        or profile.get("wall_deadline") is not None
    ):
        raise ValueError("Unsupported Native baseline profile")
    return profile


def verify_service(
    registry_path: pathlib.Path,
    endpoint: str,
    profile: dict[str, Any],
) -> None:
    """Requires an audited upstream registry and a live process identity."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if (
        registry.get("runtime") != "upstream"
        or registry.get("state") != "ready"
        or registry.get("model_id") != profile["model_id"]
        or registry.get("clean_upstream") is not True
        or registry.get("plugins") != []
        or not registry.get("upstream_commit")
    ):
        raise ValueError("Native requires a recorded clean upstream service")
    if "image_budget" in profile and (
        registry.get("image_budget") != profile["image_budget"]
    ):
        raise ValueError("Native image budget differs from its service")
    matches = [
        service
        for service in registry["services"]
        if service["endpoint"].rstrip("/") == endpoint.rstrip("/")
    ]
    if len(matches) != 1:
        raise ValueError("Endpoint missing or duplicated in Native registry")
    service = matches[0]
    stat = (
        pathlib.Path("/proc") / str(int(service["pid"])) / "stat"
    ).read_text(encoding="utf-8")
    if stat[stat.rfind(")") + 2 :].split()[19] != str(service["start_ticks"]):
        raise ValueError("Native service process identity changed")


async def run(args: argparse.Namespace, profile: dict[str, Any]) -> None:
    """Constructs original objects explicitly, without patching native modules."""
    root = pathlib.Path(__file__).resolve().parent
    if not (root / "main.py").is_file():
        raise FileNotFoundError(
            "Upstream GameWorld sources are not prepared; run "
            "prepare_gameworld.py --mode native --target <dir> first."
        )
    if any(name in sys.modules for name in ("agents", "runtime", "catalog")):
        raise RuntimeError("Native worker must run in an isolated process")
    sys.path.insert(0, str(root))
    native = importlib.import_module("main")
    native_env = importlib.import_module("runtime.env")
    summary_module = importlib.import_module("native_baseline.summary")
    if pathlib.Path(native.__file__).resolve() != root / "main.py":
        raise RuntimeError("Native source identity mismatch")
    config = native.build_runtime_config(
        f"{args.game}+{args.task}+{profile['model_id']}"
    )
    config.pause_during_inference = False
    config.random_seed = args.seed
    if config.max_steps != 400 or config.speed_multiplier != 1:
        raise ValueError("Native runtime budgets differ from the profile")
    native.prepare_run_artifacts(
        config,
        config_preset=f"{args.game}+{args.task}+{profile['model_id']}",
        port=args.port,
        log_root=str(args.out),
    )
    clients = native.build_agent_clients(
        config,
        agent_ids=["agent_0"],
        model_endpoint_override=args.endpoint.rstrip("/")
        + "/v1/chat/completions",
    )
    client = clients[0]
    if profile["model_id"].startswith("qwen3.5-"):
        client.config.enable_thinking = profile["thinking"]
    if client.config.max_tokens != 2048:
        raise ValueError("Native output token budget mismatch")
    timing: dict[str, Any] = {"wall_budget_sec": 0}

    class NativeEnvironment(native.GameEnv):
        """Changes only external asset location and timing observation."""

        def _build_game_url(self) -> str:
            self.game_launcher = native_env.GameLauncher(
                self.config.game_id,
                port=args.port,
                base_dir=args.games_root / "benchmark",
            )
            url = self.game_launcher.start()
            return (
                native_env.append_url_suffix(url, self.config.game_url_suffix)
                if self.config.game_url_suffix
                else url
            )

        async def start(self) -> None:
            await super().start()
            timing.update(
                started_wall=time.time(), started_mono=time.monotonic()
            )

    environment = NativeEnvironment(config, headless=True, port=args.port)
    agent = native.Agent(
        agent_id="agent_0",
        agent_type=client.config.model_type,
        client=client,
        controls=config.role_controls_maps[0],
        semantic_controls_map=config.semantic_controls_maps[0],
    )
    save(
        args.out / "native_config.json",
        {
            "runtime_config": dataclasses.asdict(config),
            "client_config": dataclasses.asdict(client.config),
            "entrypoint": "original General -> Coordinator.run",
            "profile": profile,
            "fast_png": False,
            "livestar_loop": False,
        },
    )
    coordinator = native.Coordinator(
        env=environment, agents=[agent], evaluator=native.Evaluator(config)
    )
    try:
        await coordinator.run()
    except BaseException:
        native.finalize_run_metadata(config, status="error", return_code=1)
        raise
    native.finalize_run_metadata(config, status="completed", return_code=0)
    timing["cleanup_finished_seconds"] = (
        time.monotonic() - timing["started_mono"]
    )
    save(args.out / "timing.json", timing)
    save(args.out / "summary.json", summary_module.summarize(args.out, timing))


def main() -> int:
    """Executes only when explicitly invoked with external resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=pathlib.Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--game")
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--games-root", type=pathlib.Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--registry", type=pathlib.Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.validate_only:
        print(json.dumps(profile, indent=2))
        return 0
    if any(
        getattr(args, name) is None
        for name in (
            "game",
            "task",
            "seed",
            "games_root",
            "endpoint",
            "registry",
            "port",
            "out",
        )
    ):
        parser.error(
            "Execution requires game, task, seed and all external resources"
        )
    args.out = args.out.resolve()
    if args.out.exists():
        raise FileExistsError("Refusing to reuse an experiment directory")
    verify_service(args.registry, args.endpoint, profile)
    asyncio.run(run(args, profile))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
