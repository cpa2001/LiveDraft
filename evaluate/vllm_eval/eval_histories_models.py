"""Extend the frozen Qwen histories runner to LiveStar and InternVL3.

The public-history session, memory policy, audit and video-boundary cache reset
are shared unchanged. This entry point only adds backend validation/provenance.
"""
from contextlib import contextmanager
import hashlib

from evaluate.vllm_eval import eval_histories as base


@contextmanager
def history_driver():
    driver = base.driver
    original_identity = driver.require_vllm_eval_identity
    selected = {}
    with base.history_driver() as configured:
        inherited_provenance = configured.provenance

        def identity(parser, args, config, ac):
            original_identity(parser, args, config, ac)
            try:
                base.validate_revision_ratio(args.revision_ratio)
            except ValueError as exc:
                parser.error(str(exc))
            if (args.backend not in ("livestar_vllm", "internvl3")
                    or args.model_kind != "instruct"
                    or args.vllm_spec_decode != "temporal" or config.gate.k != 1
                    or args.replay_fires or config.gate.max_silence_seconds):
                parser.error("histories models requires LiveStar or InternVL3, "
                             "temporal lookup, top-1 gate and no replay or "
                             "max-silence override")
            selected.update(base.history_protocol(args))

        def provenance(engine, backend="qwen3vl"):
            result = inherited_provenance(engine, backend)
            relative = "evaluate/vllm_eval/eval_histories_models.py"
            result["source_sha256"][relative] = hashlib.sha256(
                (base.REPO_ROOT / relative).read_bytes()).hexdigest()
            result["history_ablation"] = dict(selected)
            return result

        configured.require_vllm_eval_identity = identity
        configured.provenance = provenance
        # The enclosing context restores all original hooks even on failure.
        yield configured


def main():
    with history_driver() as configured:
        configured.main()


if __name__ == "__main__":
    main()
