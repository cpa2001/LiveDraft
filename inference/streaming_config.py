"""Typed configuration and the single active streaming CLI definition.

The CLI still returns a flat ``argparse.Namespace`` for compatibility with run
manifests and older callers.  Runtime ownership moves through the frozen
dataclasses returned by :func:`streaming_config_from_args`.
"""

import argparse
import math
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union


class StreamingProfile(str, Enum):
    DEMO = "demo"
    OMNISTAR = "omnistar"


DEFAULT_MAX_PIXELS = 262144
DEFAULT_COT_THINK_TOKENS = 32


@dataclass(frozen=True)
class ArrivalConfig:
    """Research arrival path; old entry points never enable it implicitly."""
    clock: str = "off"
    input_fps: float = 1.0
    playback_rate: float = 1.0
    manifest: Optional[str] = None
    planner_mode: str = "off"
    cot_mode: str = "off"
    cost_profile: Optional[str] = None
    think_max_new_tokens: int = 128
    plan_max_new_tokens: int = 64
    planner_ttl_seconds: float = 4.0
    guard_seconds: float = 0.05
    planner_cache_limit_mib: float = 1024.0


def add_arrival_arguments(parser):
    """Opt-in CLI group used only by the causal research driver."""
    parser.add_argument("--clock", choices=("off", "virtual", "paced", "unpaced"), default="off")
    parser.add_argument("--frame-manifest")
    parser.add_argument("--input-fps", type=float, default=1.0)
    parser.add_argument("--playback-rate", type=float, default=1.0)
    parser.add_argument("--planner-mode", choices=("off", "shadow"), default="off")
    parser.add_argument("--cot-mode", choices=("off", "shadow", "consume"), default="off")
    parser.add_argument("--cost-profile")
    parser.add_argument("--think-max-new-tokens", type=int, default=None,
                        help="cumulative thinking cap (default: 32 for direct CoT, 128 for JSON planner)")
    parser.add_argument("--plan-max-new-tokens", type=int, default=64)
    parser.add_argument("--planner-ttl-seconds", type=float, default=4.0)
    parser.add_argument("--deadline-guard-ms", type=float, default=50.0)
    parser.add_argument("--planner-cache-limit-mib", type=float, default=1024.0)


def arrival_config_from_args(args):
    config = ArrivalConfig(
        clock=args.clock, input_fps=args.input_fps, playback_rate=args.playback_rate,
        manifest=args.frame_manifest, planner_mode=args.planner_mode, cost_profile=args.cost_profile,
        cot_mode=args.cot_mode,
        think_max_new_tokens=(args.think_max_new_tokens if args.think_max_new_tokens is not None else
                             DEFAULT_COT_THINK_TOKENS if args.cot_mode != "off" else 128),
        plan_max_new_tokens=args.plan_max_new_tokens,
        planner_ttl_seconds=args.planner_ttl_seconds, guard_seconds=args.deadline_guard_ms / 1000,
        planner_cache_limit_mib=args.planner_cache_limit_mib)
    for value in (config.input_fps, config.playback_rate, config.planner_ttl_seconds,
                  config.planner_cache_limit_mib):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("arrival rates, TTL and cache limit must be finite and positive")
    if not math.isfinite(config.guard_seconds) or config.guard_seconds < 0:
        raise ValueError("deadline guard must be finite and non-negative")
    if min(config.think_max_new_tokens, config.plan_max_new_tokens) < 1:
        raise ValueError("planner token caps must be positive")
    if config.clock != "off" and not config.manifest:
        raise ValueError("arrival execution requires --frame-manifest")
    if config.planner_mode != "off" and config.cot_mode != "off":
        raise ValueError("select JSON planner or direct CoT, not both")
    if (config.planner_mode != "off" or config.cot_mode != "off") and (config.clock == "off" or not config.cost_profile):
        raise ValueError("planner requires an enabled clock and a frozen cost profile")
    return config

#: Flags structurally unsupported on --backend qwen3vl. `timing`,
#: `stage_breakdown`, and `max_num` are rejected explicitly because
#: Qwen3VLChatModel defines no `streaming_infer` for STAGES.install to wrap,
#: and Qwen3VLBackend.load_frames_list ignores `max_num`. This table is
#: shared by every driver opting into `--backend qwen3vl`.
#: Each entry is (attr, flag, off_value, why). off_value is what the attr
#: reads when the run would not actually exercise it -- False for the
#: store_true flags, 1 for --max-num (its own default).
_QWEN3VL_UNSUPPORTED = (
    ("timing", "--timing", None,
     "STAGES.install(backend.model) reads model.streaming_infer, which "
     "Qwen3VLChatModel does not define; a backend that cannot be timed "
     "should say so rather than fail with an AttributeError after the "
     "weight load"),
    ("stage_breakdown", "--stage-breakdown", False,
     "the Pro driver's own name for the same STAGES.install(backend.model) "
     "call --timing above guards on the base driver; Qwen3VLChatModel still "
     "has no model.streaming_infer for it to wrap"),
    ("max_num", "--max-num", 1,
     "Qwen3VLBackend.load_frames_list(self, image_paths, root_dir, **kwargs) "
     "discards max_num -- only LiveStar's dynamic_preprocess tiling honours "
     "it, so a non-default value would silently have no effect rather than "
     "the tiling budget it looks like it is asking for"),
)
#: Native per-frame visual token counts used to default --l-max to STM_FRAMES frames.
BACKEND_TOKENS_PER_FRAME = {
    "livestar": 16, "qwen3vl": 252, "internvl3": 256, "internvl35": 256,
    "qwen35": 252, "livestar_vllm": 16,
}

#: pixel_shuffle(scale_factor=0.5) over the 448/14 = 32x32 patch grid yields 256 tokens.
MAX_TOKENS_PER_FRAME = 256

#: Default short-term memory depth in frames (10 frames across backbones).
STM_FRAMES = 10


def resolve_l_max(args):
    """--l-max, defaulted to STM_FRAMES frames of whatever this arm's frames cost.

    An explicit --l-max always wins; the default is None precisely so "was it
    passed" stays answerable here.
    """
    l_max = getattr(args, "l_max", None)
    if l_max is not None:
        return int(l_max)
    tokens_per_frame = getattr(args, "tokens_per_frame", None)
    if tokens_per_frame is None:
        tokens_per_frame = BACKEND_TOKENS_PER_FRAME[
            getattr(args, "backend", "livestar")]
    return STM_FRAMES * int(tokens_per_frame)


def add_backend_arguments(parser):
    parser.add_argument(
        "--backend", choices=("livestar", "qwen3vl", "internvl3", "internvl35", "qwen35",
                              "livestar_vllm"),
        default="livestar",
        help="which backbone runs behind the unchanged SVeD gate. livestar is "
             "the default and reproduces every reading under eval_result/. "
             "qwen35, internvl35 and livestar_vllm (LiveStar-8B served by vllm, "
             "integrations/vllm_livestar_model) are the vLLM HTTP path only.")
    parser.add_argument(
        "--max-pixels", type=int, default=DEFAULT_MAX_PIXELS,
        help="qwen3vl only: per-frame pixel budget handed to smart_resize, "
             "which preserves each frame's native aspect ratio. The default "
             "262144 puts 196 of the 200 eval videos on exactly 252 tokens per "
             "frame; the processor default instead lets a video's source "
             "resolution swing tokens/frame between 880 and 2040.")
    parser.add_argument(
        "--tokens-per-frame", type=int, default=None,
        help="internvl3 only: visual tokens each frame contributes. Default "
             "None means the backend's native value: 16 for livestar (its "
             "ToMe target), 256 for internvl3 (no merge). Passing 16 on "
             "internvl3 turns ToMe on for a backbone that was never trained "
             "with it -- that is a deliberate second arm, not a default.")


def resolve_backend_args(parser, args, stage1_base_driver=False):
    """Validate backend-specific flags and resolve the backend-conditional --l-max default.

    ``--max-pixels`` applies to Qwen3-VL / Qwen3.5; ``--tokens-per-frame`` applies
    to InternVL3. ``stage1_base_driver=True`` opts drivers with backend-aware frame
    loading (``eval_omnistar_rng`` and ``eval_omnistar_rng_pro``) into ``--backend qwen3vl``.
    """
    backend = getattr(args, "backend", "livestar")
    if backend in ("qwen35", "livestar_vllm"):
        raise SystemExit(
            "--backend %s is the vLLM HTTP path only; run "
            "evaluate/vllm_eval/eval_qwen3vl_vllm.py. %s"
            % (backend, "There is no HF KV backend." if backend == "qwen35"
               else "The HF path for these weights is --backend livestar."))
    max_pixels = getattr(args, "max_pixels", DEFAULT_MAX_PIXELS)
    if backend not in ("qwen3vl", "qwen35") and max_pixels != DEFAULT_MAX_PIXELS:
        raise SystemExit(
            "--max-pixels %d has no effect on --backend %s: that stack tiles "
            "to 448x448 and its per-frame token count is %s. Pass --backend "
            "qwen3vl, or drop the flag."
            % (max_pixels, backend,
               "ToMe-merged to 16" if backend == "livestar"
               else "--tokens-per-frame (256 native)"))
    n = getattr(args, "tokens_per_frame", None)
    if n is not None:
        if n < 1 or n > MAX_TOKENS_PER_FRAME:
            raise SystemExit(
                "--tokens-per-frame %d is outside 1..%d: %d is what "
                "pixel_shuffle(0.5) leaves of a 448x448 tile, and nothing can ask "
                "for more visual tokens than the ViT produced."
                % (n, MAX_TOKENS_PER_FRAME, MAX_TOKENS_PER_FRAME))
        if backend == "qwen3vl":
            raise SystemExit(
                "--tokens-per-frame %d has no meaning on --backend qwen3vl: its "
                "per-frame count is the frame grid smart_resize leaves under "
                "--max-pixels, not a knob. Pass --max-pixels, or drop the flag."
                % n)
        native = BACKEND_TOKENS_PER_FRAME[backend]
        if backend == "livestar" and n != native:
            raise SystemExit(
                "--tokens-per-frame %d has no meaning on --backend livestar: its "
                "%d is the ToMe target it was SFT'd with, not a knob. Pass "
                "--backend internvl3, or drop the flag." % (n, native))
    if backend == "qwen3vl":
        if not stage1_base_driver:
            raise SystemExit(
                "--backend qwen3vl needs an explicit opt-in: only "
                "evaluate/omnistar/eval_omnistar_rng.py (the base online driver) and "
                "evaluate/omnistar/eval_omnistar_rng_pro.py (the Pro driver) call "
                "resolve_backend_args with stage1_base_driver=True. The demo "
                "driver (streaming_infer.py) uses InternVL-specific frame "
                "loading and --max-num/--vit-cache handling. Run "
                "evaluate/omnistar/eval_omnistar_rng.py --stage online or "
                "evaluate/omnistar/eval_omnistar_rng_pro.py --pro, or "
                "drop --backend qwen3vl.")
        for attr, flag, off, why in _QWEN3VL_UNSUPPORTED:
            if getattr(args, attr, off) != off:
                raise SystemExit(
                    "%s is not supported on --backend qwen3vl: %s. "
                    "Drop the flag." % (flag, why))
        # Not a flag in _QWEN3VL_UNSUPPORTED above: --stage has no single "off"
        # value, only eval_omnistar_rng.py's parser defines it at all (streaming_
        # infer.py, eval_omnistar_rng_pro.py and this function's own tests have
        # no concept of stages, so a missing --stage must not be treated as "all"
        # here or every one of those callers would be refused unconditionally).
        # Where it does exist, the default is "all", which is exactly the case
        # that must be caught: offline_inference_evaluate's per-turn pixel_values
        # slice assumes one pixel_values row per frame -- the same assumption
        # online's streaming loop needed pixel_rows_per_frame to fix -- and it
        # has not been given that fix or a parity check of its own. Refusing
        # here, before online_inference_evaluate runs, means an operator never
        # pays for the (expensive) online stage only to have the default
        # --stage all die in offline afterward.
        stage = getattr(args, "stage", None)
        if stage in ("offline", "all", "ppl"):
            raise SystemExit(
                "--stage %s is not supported on --backend qwen3vl: %s. "
                "Pass --stage online." % (
                    stage,
                    "the offline path slices pixel_values by <image>-marker count "
                    "directly rather than using pixel_rows_per_frame"))
    _resolve_l_max_into(args)


def _resolve_l_max_into(args):
    args.l_max = resolve_l_max(args)


@dataclass(frozen=True)
class MemoryConfig:
    l_max: int
    sigma: float
    beta: float
    beam_k: int
    max_recall: int
    recall_min_gap: int
    tshm_enabled: bool
    retrieval_enabled: bool
    kv_enabled: bool
    viscache_enabled: bool
    recall_verbatim: bool


@dataclass(frozen=True)
class GateConfig:
    alpha: float
    k: int
    theta: float
    exclude_special: bool
    num_runs: int
    recall_in_context: bool
    # Optional per-video standardisation of the token-rise statistic. When
    # norm_z is None, theta is used directly as an absolute nats threshold.
    norm_z: Optional[float] = None
    norm_prior_n: float = 5.0
    norm_min_sigma: float = 0.0
    # Corpus-level scale of the same statistic, measured once off a --dump-rise
    # trace. Set together, these REPLACE theta as what the threshold shrinks
    # towards while a video's own evidence is thin, so `z` becomes the only knob
    # that moves with the operating point and `theta` drops out of the run
    # entirely. Unset, the shrinkage target stays the absolute theta.
    norm_prior_mean: Optional[float] = None
    norm_prior_sd: Optional[float] = None
    max_silence_seconds: float = 0.0

    @property
    def prior_is_corpus_scale(self) -> bool:
        return self.norm_prior_mean is not None and self.norm_prior_sd is not None

    @property
    def normalised(self) -> bool:
        return self.norm_z is not None


@dataclass(frozen=True)
class SpecOracleConfig:
    path: Optional[str]

    @property
    def enabled(self) -> bool:
        return bool(self.path)


@dataclass(frozen=True)
class SpecDecodeConfig:
    mode: str

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def recall_verify(self) -> bool:
        """Paid second verification on retrieval-mismatch fired frames."""
        return self.mode == "temporal-recall"


@dataclass(frozen=True)
class StreamingConfig:
    memory: MemoryConfig
    gate: GateConfig
    spec_oracle: SpecOracleConfig
    spec_decode: SpecDecodeConfig
    trace: bool
    dump_rise: Optional[str]


_PROFILE_DEFAULTS = {
    StreamingProfile.DEMO: {
        "alpha": 1.06,
        "num_runs": 3,
        "max_new_tokens": 384,
    },
    StreamingProfile.OMNISTAR: {
        "alpha": 1.03,
        "num_runs": 1,
        "max_new_tokens": 1024,
    },
}


def _profile(value: Union[StreamingProfile, str]) -> StreamingProfile:
    try:
        return StreamingProfile(value)
    except ValueError:
        raise ValueError("unknown streaming profile: %r" % (value,))


def add_streaming_arguments(parser, profile: Union[StreamingProfile, str]):
    """Register every flag shared by the demo and OmniStar Pro drivers."""
    defaults = _PROFILE_DEFAULTS[_profile(profile)]
    add_backend_arguments(parser)
    parser.add_argument("--alpha", type=float, default=defaults["alpha"])
    # None, not 160: the effective default is backend-conditional (LiveStar
    # 160, qwen3vl 2520, internvl3 STM_FRAMES frames of --tokens-per-frame --
    # see resolve_l_max) and only code that runs after --backend and
    # --tokens-per-frame are known can tell "not passed" apart from "passed
    # 160". An explicitly-passed value survives untouched.
    parser.add_argument("--l-max", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=0.75)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--beam-k", type=int, default=3)
    parser.add_argument("--max-recall", type=int, default=2)
    parser.add_argument("--max-num", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=defaults["max_new_tokens"])
    parser.add_argument("--num-runs", type=int, default=defaults["num_runs"])
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--no-tshm", action="store_true")
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--no-viscache", action="store_true")
    parser.add_argument("--kv", action="store_true")
    parser.add_argument("--no-kv", action="store_true",
                        help="disable KV caching even when --pro is set")
    parser.add_argument("--recall-verbatim", action="store_true")
    parser.add_argument("--recall-min-gap", type=int, default=0)
    parser.add_argument("--pro", action="store_true",
                        help="LiveStarPro: long-term Recursive Event Tree + gated "
                             "retrieval + KV cache")

    parser.add_argument(
        "--gate-k",
        type=int,
        default=0,
        help="aggregation width of the top-k-ppl rise gate: mean of the k "
             "largest per-token NLL rises. 0 keeps LiveStar's own "
             "mean-ppl-rise gate against --alpha.",
    )
    parser.add_argument(
        "--gate-alpha",
        type=float,
        default=None,
        help="the reported knob: the factor by which the k most-surprised "
             "tokens' perplexity must rise. theta = log(alpha_k).",
    )
    parser.add_argument(
        "--gate-theta",
        type=float,
        default=None,
        help="implementation-level knob in nats; prefer --gate-alpha.",
    )
    parser.add_argument(
        "--gate-exclude-special",
        action="store_true",
        help="hide the caption's own end token from the statistic and argmax.",
    )
    parser.add_argument(
        "--no-gate-exclude-special",
        dest="gate_exclude_special",
        action="store_false",
        default=argparse.SUPPRESS,
        help="disable the generic end-token mask when the route already supplies body-only scores.",
    )
    parser.add_argument(
        "--gate-norm-z",
        type=float,
        default=None,
        help="standardise the token-rise statistic within each video: fire on "
             "(stat - mean_v) / sd_v > this, instead of stat > --gate-theta. "
             "Unset keeps the absolute threshold. Only affects --gate-k > 0.",
    )
    parser.add_argument(
        "--gate-norm-prior-n",
        type=float,
        default=5.0,
        help="shrinkage strength for --gate-norm-z: the threshold is a blend of "
             "the absolute --gate-theta and the video's own standardised one, "
             "weighted n / (n + this). 0 uses the video's scale from its first "
             "frame; large values approach the absolute threshold.",
    )
    parser.add_argument(
        "--gate-norm-prior-mean",
        type=float,
        default=None,
        help="corpus mean of the gate statistic, measured once off a --dump-rise "
             "trace. With --gate-norm-prior-sd it replaces --gate-theta as the "
             "shrinkage target, leaving --gate-norm-z the only knob that moves "
             "with the operating point.",
    )
    parser.add_argument(
        "--gate-norm-prior-sd",
        type=float,
        default=None,
        help="corpus sd of the gate statistic; see --gate-norm-prior-mean.",
    )
    parser.add_argument(
        "--gate-norm-min-sigma",
        type=float,
        default=0.0,
        help="floor on the per-video sd used by --gate-norm-z. A video whose "
             "statistic barely moves would otherwise get a threshold at its own "
             "mean and fire on half its frames.",
    )
    parser.add_argument(
        "--gate-recall-in-context",
        action="store_true",
        help="retrieve once when a caption is born and carry that recall block "
             "in the gate's scoring context as well as the speak context, so "
             "the two prompts are byte-identical. Off keeps today's behaviour: "
             "retrieval happens at fire time and the gate never sees it.",
    )
    parser.add_argument(
        "--dump-rise",
        default=None,
        help="append one JSON record per scored frame: rise vector, gate "
             "statistic, and TSHM context counters.",
    )
    parser.add_argument(
        "--dump-spec-oracle",
        default=None,
        help="append one observational oracle row per fired top-1-ppl rise "
             "gate frame; generation remains vanilla and all timing becomes "
             "non-reportable.",
    )
    parser.add_argument(
        "--spec-decode",
        choices=["off", "temporal", "temporal-recall"],
        default="off",
        help="experimental temporal cache-fusion decode. 'temporal' reuses "
             "the fired gate's verification of the previous caption; "
             "'temporal-recall' additionally pays one block forward to "
             "re-verify the caption on retrieval-mismatch frames instead of "
             "falling back to vanilla. bf16 kernel-path differences may "
             "change greedy tokens, so quality must be validated against "
             "vanilla. Default 'off' keeps vanilla generation.",
    )
    parser.add_argument(
        "--gate-max-silence-seconds", type=float, default=0.0,
        help="experimental plain Qwen3.5 arrival commit: also fire once source "
             "time since the last delivered caption reaches this limit; "
             "0 disables.",
    )
    return parser


def apply_pro_preset(args):
    """Apply the base/Pro preset and resolve the backend-conditional --l-max default."""
    if getattr(args, "kv", False) and getattr(args, "no_kv", False):
        raise SystemExit(
            "pass --kv or --no-kv, not both -- together they resolve "
            "silently, in opposite directions depending on --pro"
        )
    if getattr(args, "l_max", None) is None:
        args.l_max = resolve_l_max(args)
    if getattr(args, "pro", False):
        args.no_retrieval = False
        args.kv = not getattr(args, "no_kv", False)
        if args.recall_min_gap == 0:
            args.recall_min_gap = 8
    else:
        args.no_retrieval = True
    return args


def resolve_gate_theta(args) -> float:
    """Resolve theta without mutating the flat CLI namespace."""
    theta = getattr(args, "gate_theta", None)
    alpha_k = getattr(args, "gate_alpha", None)
    if alpha_k is None:
        return theta if theta is not None else math.log(getattr(args, "alpha", 1.06))
    if theta is not None:
        raise SystemExit(
            "pass --gate-alpha or --gate-theta, not both "
            "(theta = log(alpha_k); giving both can only disagree)"
        )
    if alpha_k <= 0:
        raise SystemExit("--gate-alpha is a perplexity ratio and must be > 0")
    return math.log(alpha_k)


def _fail(message, parser=None):
    if parser is not None:
        parser.error(message)
    raise SystemExit(message)


def validate_config(args, parser=None):
    """Reject combinations that otherwise become silent no-ops at runtime."""
    if getattr(args, "gate_recall_in_context", False) and getattr(
        args, "no_retrieval", False
    ):
        _fail(
            "--gate-recall-in-context needs retrieval: with --no-retrieval "
            "there is no recall block to put in the gate context",
            parser,
        )
    if getattr(args, "gate_k", 0) > 0 and getattr(args, "num_runs", 1) != 1:
        _fail(
            "--gate-k > 0 needs --num-runs 1 (the gate compares per-token "
            "vectors; averaging passes would mix a mean ppl with one pass's vector)",
            parser,
        )
    oracle_path = getattr(args, "dump_spec_oracle", None)
    spec_mode = getattr(args, "spec_decode", "off")
    if spec_mode not in ("off", "temporal", "temporal-recall"):
        _fail("unknown --spec-decode mode: %s" % spec_mode, parser)
    if spec_mode != "off":
        if oracle_path:
            _fail(
                "--spec-decode cannot run with --dump-spec-oracle; the oracle "
                "must remain observational",
                parser,
            )
        if getattr(args, "gate_k", 0) <= 0:
            _fail("--spec-decode temporal needs --gate-k > 0", parser)
        if getattr(args, "num_runs", 1) != 1:
            _fail("--spec-decode temporal needs --num-runs 1", parser)
        if not getattr(args, "kv", False):
            _fail(
                "--spec-decode temporal needs --kv so the fired gate supplies "
                "verification cache",
                parser,
            )
        if getattr(args, "no_viscache", False):
            _fail(
                "--spec-decode temporal needs visual-feature cache provenance; "
                "do not pass --no-viscache",
                parser,
            )
        if int(getattr(args, "num_beams", 1) or 1) != 1:
            _fail("--spec-decode temporal supports only --num-beams 1", parser)
        if bool(getattr(args, "do_sample", False)):
            _fail("--spec-decode temporal does not support sampling", parser)
        if getattr(args, "stage_breakdown", False):
            _fail(
                "--spec-decode temporal cannot run with --stage-breakdown: its "
                "stateful timing processor is not part of the supported policy",
                parser,
            )
    max_silence = float(getattr(args, "gate_max_silence_seconds", 0.0))
    if not math.isfinite(max_silence) or max_silence < 0:
        _fail("--gate-max-silence-seconds must be finite and nonnegative", parser)
    if max_silence:
        if int(getattr(args, "gate_k", 0) or 0) != 1:
            _fail("--gate-max-silence-seconds needs --gate-k 1", parser)
        if spec_mode != "off" or oracle_path or not getattr(args, "no_retrieval", False) or getattr(args, "gate_recall_in_context", False):
            _fail("--gate-max-silence-seconds needs retrieval/spec/oracle off", parser)
    if oracle_path:
        if getattr(args, "gate_k", 0) <= 0:
            _fail("--dump-spec-oracle needs --gate-k > 0", parser)
        if getattr(args, "num_runs", 1) != 1:
            _fail("--dump-spec-oracle needs --num-runs 1", parser)
        if not getattr(args, "kv", False):
            _fail(
                "--dump-spec-oracle needs --kv so Phase-1 eligibility is real",
                parser,
            )
        if getattr(args, "no_viscache", False):
            _fail(
                "--dump-spec-oracle needs visual-feature cache provenance; "
                "do not pass --no-viscache",
                parser,
            )
        if getattr(args, "stage_breakdown", False):
            _fail(
                "--dump-spec-oracle cannot run with --stage-breakdown: its "
                "stateful timing processor is not part of decode policy",
                parser,
            )
        rise_path = getattr(args, "dump_rise", None)
        if rise_path and os.path.abspath(rise_path) == os.path.abspath(oracle_path):
            _fail(
                "--dump-spec-oracle must use a path separate from --dump-rise",
                parser,
            )
    try:
        resolve_gate_theta(args)
    except SystemExit as exc:
        _fail(str(exc), parser)
    return args


def streaming_config_from_args(args) -> StreamingConfig:
    """Build the immutable runtime view from final, preset-applied CLI args."""
    validate_config(args)
    memory = MemoryConfig(
        l_max=resolve_l_max(args),
        sigma=float(getattr(args, "sigma", 0.75)),
        beta=float(getattr(args, "beta", 0.3)),
        beam_k=int(getattr(args, "beam_k", 3)),
        max_recall=int(getattr(args, "max_recall", 2)),
        recall_min_gap=int(getattr(args, "recall_min_gap", 0)),
        tshm_enabled=not bool(getattr(args, "no_tshm", False)),
        retrieval_enabled=not bool(getattr(args, "no_retrieval", False)),
        kv_enabled=bool(getattr(args, "kv", False)),
        viscache_enabled=not bool(getattr(args, "no_viscache", False)),
        recall_verbatim=bool(getattr(args, "recall_verbatim", False)),
    )
    gate_alpha = getattr(args, "gate_alpha", None)
    gate = GateConfig(
        alpha=float(gate_alpha if gate_alpha is not None else getattr(args, "alpha", 1.06)),
        k=int(getattr(args, "gate_k", 0) or 0),
        theta=resolve_gate_theta(args),
        exclude_special=bool(getattr(args, "gate_exclude_special", False)),
        num_runs=int(getattr(args, "num_runs", 1)),
        recall_in_context=bool(getattr(args, "gate_recall_in_context", False)),
        norm_z=(None if getattr(args, "gate_norm_z", None) is None
                else float(args.gate_norm_z)),
        norm_prior_n=float(getattr(args, "gate_norm_prior_n", 5.0) or 0.0),
        norm_min_sigma=float(getattr(args, "gate_norm_min_sigma", 0.0) or 0.0),
        norm_prior_mean=(None if getattr(args, "gate_norm_prior_mean", None) is None
                         else float(args.gate_norm_prior_mean)),
        norm_prior_sd=(None if getattr(args, "gate_norm_prior_sd", None) is None
                       else float(args.gate_norm_prior_sd)),
        max_silence_seconds=float(getattr(args, "gate_max_silence_seconds", 0.0)),
    )
    spec_oracle = SpecOracleConfig(
        path=getattr(args, "dump_spec_oracle", None),
    )
    spec_decode = SpecDecodeConfig(
        mode=str(getattr(args, "spec_decode", "off")),
    )
    return StreamingConfig(
        memory=memory,
        gate=gate,
        spec_oracle=spec_oracle,
        spec_decode=spec_decode,
        trace=bool(getattr(args, "trace", False)),
        dump_rise=getattr(args, "dump_rise", None),
    )


__all__ = [
    "DEFAULT_MAX_PIXELS",
    "BACKEND_TOKENS_PER_FRAME",
    "GateConfig",
    "MAX_TOKENS_PER_FRAME",
    "STM_FRAMES",
    "MemoryConfig",
    "SpecOracleConfig",
    "SpecDecodeConfig",
    "StreamingConfig",
    "StreamingProfile",
    "add_backend_arguments",
    "add_streaming_arguments",
    "apply_pro_preset",
    "resolve_backend_args",
    "resolve_gate_theta",
    "resolve_l_max",
    "streaming_config_from_args",
    "validate_config",
]
