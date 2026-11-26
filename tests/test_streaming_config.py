"""Contracts for Phase 1's typed streaming configuration."""

import argparse
import ast
import dataclasses
import math
import os
import sys

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "inference"))

import streaming_config as C  # noqa: E402


def _resolved(argv):
    """Parse streaming arguments and resolve backend-conditional defaults."""
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args(list(argv))
    C.resolve_backend_args(parser, args, stage1_base_driver=True)
    return args


def _args(profile, argv=()):
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, profile)
    args = parser.parse_args(list(argv))
    C.apply_pro_preset(args)
    C.validate_config(args)
    return args, C.streaming_config_from_args(args)


@pytest.mark.parametrize(
    ("profile", "alpha", "num_runs", "max_new_tokens"),
    [
        (C.StreamingProfile.DEMO, 1.06, 3, 384),
        (C.StreamingProfile.OMNISTAR, 1.03, 1, 1024),
    ],
)
def test_profile_defaults_are_explicit(profile, alpha, num_runs, max_new_tokens):
    args, config = _args(profile)
    assert args.alpha == config.gate.alpha == alpha
    assert args.num_runs == config.gate.num_runs == num_runs
    assert args.max_new_tokens == max_new_tokens


def test_typed_config_owns_final_pro_values():
    args, config = _args(
        C.StreamingProfile.OMNISTAR,
        ["--pro", "--recall-min-gap", "5", "--gate-k", "1", "--gate-alpha", "3"],
    )
    assert args.no_retrieval is False and args.kv is True and args.recall_min_gap == 5
    assert config.memory.retrieval_enabled is True
    assert config.memory.kv_enabled is True
    assert config.memory.recall_min_gap == 5
    assert config.gate.theta == pytest.approx(math.log(3.0))
    # Default backend (livestar) must resolve l_max to 160.
    assert args.l_max == 160 and config.memory.l_max == 160


def test_base_preset_disables_retrieval_without_changing_other_memory_defaults():
    _, config = _args(C.StreamingProfile.DEMO)
    assert config.memory.retrieval_enabled is False
    assert config.memory.kv_enabled is False
    assert config.memory.tshm_enabled is True
    assert config.memory.viscache_enabled is True
    assert config.memory.l_max == 160


def test_config_groups_are_frozen_and_namespace_stays_flat():
    args, config = _args(C.StreamingProfile.DEMO)
    for value in (
        config,
        config.memory,
        config.gate,
        config.spec_oracle,
        config.spec_decode,
    ):
        assert dataclasses.is_dataclass(value)
        with pytest.raises(dataclasses.FrozenInstanceError):
            value.trace = True
    assert "streaming_config" not in vars(args)
    assert all(not dataclasses.is_dataclass(value) for value in vars(args).values())


def test_gate_theta_preserves_explicit_value_bit_exactly():
    _, config = _args(
        C.StreamingProfile.OMNISTAR,
        ["--gate-k", "1", "--gate-theta", "1.1314"],
    )
    assert config.gate.theta == 1.1314


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--gate-k", "1", "--num-runs", "2"], "needs --num-runs 1"),
        (["--gate-alpha", "3", "--gate-theta", "1"], "not both"),
        (["--gate-alpha", "0"], "must be > 0"),
    ],
)
def test_invalid_combinations_fail_before_runtime(argv, message):
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args(argv)
    C.apply_pro_preset(args)
    with pytest.raises(SystemExit, match=message):
        C.validate_config(args)


def test_unknown_profile_is_refused():
    with pytest.raises(ValueError, match="streaming profile"):
        C.add_streaming_arguments(argparse.ArgumentParser(), "unknown")


def test_phase0_oracle_has_an_explicit_typed_config():
    _, config = _args(
        C.StreamingProfile.OMNISTAR,
        ["--pro", "--gate-k", "1", "--gate-alpha", "3",
         "--dump-spec-oracle", "oracle.jsonl"],
    )
    assert config.spec_oracle.enabled is True
    assert config.spec_oracle.path == "oracle.jsonl"
    assert config.memory.kv_enabled is True


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--dump-spec-oracle", "o"], "needs --gate-k"),
        (["--dump-spec-oracle", "o", "--gate-k", "1"], "needs --kv"),
        (["--dump-spec-oracle", "o", "--gate-k", "1", "--kv",
          "--no-viscache"], "visual-feature cache"),
        (["--dump-spec-oracle", "same", "--dump-rise", "same",
          "--gate-k", "1", "--kv"], "path separate"),
    ],
)
def test_phase0_oracle_rejects_non_baseline_combinations(argv, message):
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args(argv)
    C.apply_pro_preset(args)
    with pytest.raises(SystemExit, match=message):
        C.validate_config(args)


def test_phase1_temporal_decode_has_an_explicit_typed_config():
    _, config = _args(
        C.StreamingProfile.OMNISTAR,
        ["--pro", "--gate-k", "1", "--gate-alpha", "3",
         "--spec-decode", "temporal"],
    )
    assert config.spec_decode.enabled is True
    assert config.spec_decode.mode == "temporal"
    assert config.spec_oracle.enabled is False
    assert config.memory.kv_enabled is True
    assert config.memory.viscache_enabled is True


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--spec-decode", "temporal", "--kv"], "needs --gate-k"),
        (["--spec-decode", "temporal", "--gate-k", "1"], "needs --kv"),
        (["--spec-decode", "temporal", "--gate-k", "1", "--kv",
          "--no-viscache"], "visual-feature cache"),
        (["--spec-decode", "temporal", "--gate-k", "1", "--kv",
          "--dump-spec-oracle", "o"], "cannot run with --dump-spec-oracle"),
    ],
)
def test_phase1_temporal_decode_rejects_unsupported_combinations(argv, message):
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args(argv)
    C.apply_pro_preset(args)
    with pytest.raises(SystemExit, match=message):
        C.validate_config(args)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("do_sample", True, "does not support sampling"),
        ("num_beams", 2, "num-beams 1"),
        ("stage_breakdown", True, "stage-breakdown"),
    ],
)
def test_phase1_temporal_decode_rejects_non_greedy_runtime_flags(
    field, value, message
):
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args([
        "--spec-decode", "temporal", "--gate-k", "1", "--kv"
    ])
    C.apply_pro_preset(args)
    setattr(args, field, value)
    with pytest.raises(SystemExit, match=message):
        C.validate_config(args)


def _streaming_session_node():
    path = os.path.join(REPO_ROOT, "inference", "streaming_infer.py")
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "StreamingSession"
    )


def test_legacy_session_args_read_allowlist_cannot_expand():
    """Phase 2 routes every runtime choice through ``StreamingConfig``."""
    direct = set()
    dynamic = set()
    for node in ast.walk(_streaming_session_node()):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
            and node.value.attr == "args"
        ):
            direct.add(node.attr)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Attribute)
            and isinstance(node.args[0].value, ast.Name)
            and node.args[0].value.id == "self"
            and node.args[0].attr == "args"
            and isinstance(node.args[1], ast.Constant)
        ):
            dynamic.add(node.args[1].value)
    assert direct | dynamic == set()


def _defined_options(path):
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    options = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            options.append(first.value)
    return options


def test_shared_streaming_flags_have_one_active_definition():
    config_path = os.path.join(REPO_ROOT, "inference", "streaming_config.py")
    demo_path = os.path.join(REPO_ROOT, "inference", "streaming_infer.py")
    eval_path = os.path.join(REPO_ROOT, "evaluate", "omnistar", "eval_omnistar_rng_pro.py")
    shared = set(_defined_options(config_path))
    assert "--alpha" in shared and "--pro" in shared and "--spec-decode" in shared
    assert shared.isdisjoint(_defined_options(demo_path))
    assert shared.isdisjoint(_defined_options(eval_path))


def test_gate_recall_in_context_defaults_off_and_lands_in_gate_config():
    args, config = _args(C.StreamingProfile.OMNISTAR, ["--pro"])
    assert args.gate_recall_in_context is False
    assert config.gate.recall_in_context is False

    args, config = _args(
        C.StreamingProfile.OMNISTAR, ["--pro", "--gate-recall-in-context"]
    )
    assert args.gate_recall_in_context is True
    assert config.gate.recall_in_context is True


def test_gate_recall_in_context_is_refused_without_retrieval():
    parser = argparse.ArgumentParser()
    C.add_streaming_arguments(parser, C.StreamingProfile.OMNISTAR)
    args = parser.parse_args(["--gate-recall-in-context", "--no-retrieval"])
    with pytest.raises(SystemExit) as excinfo:
        C.validate_config(args)
    assert "retrieval" in str(excinfo.value)


def test_max_silence_configuration_is_finite_plain_commit_only():
    argv = ["--gate-k", "1", "--no-retrieval", "--gate-max-silence-seconds", "6"]
    _unused, config = _args(C.StreamingProfile.OMNISTAR, argv)
    assert config.gate.max_silence_seconds == 6.
    for value in ("nan", "inf", "-1"):
        with pytest.raises(SystemExit, match="finite and nonnegative"):
            _args(C.StreamingProfile.OMNISTAR, argv[:-1] + [value])


def test_stm_depth_is_ten_frames_which_is_what_livestar_always_had():
    # 160 tokens / 16 tokens per frame. The constant exists so the depth is a
    # controlled variable across backbones rather than an accidental one.
    assert C.STM_FRAMES * C.BACKEND_TOKENS_PER_FRAME["livestar"] == 160


@pytest.mark.parametrize("argv,expected", [
    ([], 160),                                                    # livestar
    (["--backend", "qwen3vl"], 2520),                             # 10 * 252
    (["--backend", "internvl3"], 2560),                           # native 256
    (["--backend", "internvl3", "--tokens-per-frame", "16"], 160),  # ToMe
    (["--backend", "internvl3", "--tokens-per-frame", "64"], 640),
])
def test_l_max_holds_the_same_frame_count_on_every_arm(argv, expected):
    # Carrying LiveStar's 160 onto a 256-token arm would put compress() over
    # budget on the FIRST frame, and its two guards (len(clips) > 1, and
    # oldest is _cur) make it stop silently in a degenerate state -- no crash,
    # no error, Pro's short-term memory simply off while the run directory
    # looks normal.
    assert _resolved(argv).l_max == expected


def test_an_explicit_l_max_beats_the_backend_default():
    args = _resolved(["--backend", "internvl3", "--l-max", "999"])
    assert args.l_max == 999


def test_livestar_default_is_unchanged_end_to_end():
    # The whole point: every reading already committed under eval_result/ must
    # still be reproducible by the default invocation.
    _, config = _args(C.StreamingProfile.OMNISTAR)
    assert config.memory.l_max == 160
