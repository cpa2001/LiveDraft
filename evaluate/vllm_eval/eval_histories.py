"""OmniStar history ablation on an existing Qwen3-VL lookup service.

Run with the ordinary arrival driver's arguments plus --history-mode and
--revision-ratio. Raw fires/costs keep their existing schema; derive the final
transcript with derive_revise using the recorded revision ratio.
No services are started or stopped here. Driver hooks are restored on exit.
"""

from contextlib import contextmanager
import hashlib
from pathlib import Path

from evaluate import REPO_ROOT
from evaluate.vllm_eval import eval_qwen3vl_vllm as driver
from evaluate.vllm_eval.derive_revise import events_of
from revise import fold, is_revise
from public_history_session import PublicHistorySession, validate_revision_ratio
from streaming_vllm import VLLMArrivalSession


SOURCES = ("inference/public_history_session.py", "inference/tshm.py",
           "evaluate/vllm_eval/eval_histories.py",
           "evaluate/vllm_eval/derive_revise.py")


def history_protocol(args):
    return dict(schema="omnistar_history_ablation_v1",
                history_mode=args.history_mode, revision_ratio=args.revision_ratio,
                memory_accounting="raw_clips", timing_view="raw_fires",
                quality_view="folded_transcript",
                video_boundary_cache_reset="prefix_and_multimodal")


def make_session(engine, args, *rest, **kwargs):
    if args.history_mode not in ("inference", "public"):
        raise ValueError("unknown history mode")
    cls = PublicHistorySession if args.history_mode == "public" else VLLMArrivalSession
    return cls(engine, args, *rest, **kwargs)


def annotate_result(record, summary, artifacts, args):
    """Audit online decisions against the existing token-evidenced offline fold.

    Runs after the measured video loop. Raw lines/fires and their kinds stay
    intact; public line/revision counts are explicitly separate diagnostics.
    """
    events = events_of(record)
    lines = fold(events, args.revision_ratio)
    if args.history_mode == "public":
        traces = [r for r in artifacts["frame_trace.jsonl"] if r["fire"]]
        if len(traces) != len(events):
            raise ValueError("public history fire trace is incomplete")
        line_id = -1
        for fire, event, trace in zip(record["fires"], events, traces):
            revise = line_id >= 0 and is_revise(event, args.revision_ratio)
            if not revise:
                line_id += 1
            if (trace["frame_id"] != fire["frame_id"]
                    or trace.get("public_line_id") != line_id
                    or trace.get("public_revision") is not revise):
                raise ValueError("online public history disagrees with evidenced fold")
    record["history_ablation"] = history_protocol(args)
    summary.update(public_lines=len(lines),
                   public_revisions=sum(line.n_revisions for line in lines))
    return record, summary, artifacts


@contextmanager
def history_driver():
    """Install process-local hooks; preserve the shared entry point on exit.

    Each worker runs this CLI in its own process, as with the original driver.
    The context is not intended for concurrent threads using the driver module.
    """
    names = ("engine_arguments", "require_vllm_eval_identity", "build_engine",
             "provenance", "run_video", "VLLMArrivalSession")
    original = {name: getattr(driver, name) for name in names}
    selected = {}

    def arguments(parser):
        original["engine_arguments"](parser)
        parser.add_argument("--history-mode", choices=("inference", "public"),
                            default="inference")
        parser.set_defaults(history_session="inference")

    def identity(parser, args, config, ac):
        original["require_vllm_eval_identity"](parser, args, config, ac)
        try:
            validate_revision_ratio(args.revision_ratio)
        except ValueError as exc:
            parser.error(str(exc))
        if (args.backend != "qwen3vl" or args.model_kind != "instruct"
                or args.vllm_spec_decode != "temporal" or config.gate.k != 1
                or args.replay_fires or config.gate.max_silence_seconds):
            parser.error("histories requires Qwen3-VL Instruct, temporal lookup, "
                         "top-1 gate and no replay or max-silence override")
        selected.update(history_protocol(args))

    def build_engine(args):
        engine = original["build_engine"](args)
        spec = engine.server_info.get("model", {}).get("speculative_decoding") or {}
        if (spec.get("method") != "temporal_gpu"
                or spec.get("num_speculative_tokens") != 4
                or spec.get("temporal_lookup") != [1, 4]):
            raise ValueError("histories requires an existing lookup K4/n1..4 service")
        return engine

    def provenance(engine, backend="qwen3vl"):
        result = original["provenance"](engine, backend)
        result["source_sha256"].update({
            name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
            for name in SOURCES})
        result["history_ablation"] = dict(selected)
        return result

    def run_video(engine, args, *rest, **kwargs):
        # Match the historical ngram full200 campaign's video boundary policy.
        # There are no cache resets inside a video or at individual revisions.
        engine.reset_cache(multimodal=True)
        result = original["run_video"](engine, args, *rest, **kwargs)
        try:
            return annotate_result(*result, args)
        except ValueError as exc:
            # The shared loop has already returned, so its partial-output
            # handler cannot preserve a failed post-run audit's trajectory.
            record, summary, artifacts = result
            partial = Path(args.out_dir) / (record["video_id"] + "_history_audit_failed")
            partial.mkdir(exist_ok=False)
            driver.write_json(partial / "audit_error.json", dict(error=str(exc)))
            driver.append_rows(partial / "online_eval_result.jsonl", [record])
            driver.append_rows(partial / "video_summary.jsonl", [summary])
            for name, rows in artifacts.items():
                driver.append_rows(partial / name, rows)
            raise

    replacements = dict(engine_arguments=arguments, require_vllm_eval_identity=identity,
                        build_engine=build_engine, provenance=provenance,
                        run_video=run_video, VLLMArrivalSession=make_session)
    try:
        for name, value in replacements.items():
            setattr(driver, name, value)
        yield driver
    finally:
        for name, value in original.items():
            setattr(driver, name, value)


def main():
    with history_driver() as configured:
        configured.main()


if __name__ == "__main__":
    main()
