"""Paper pairing refuses model/threshold substitutions and infra failures."""

import pytest

from tools import result_summary


def test_paired_identity_and_infrastructure() -> None:
    row = dict(
        game="g",
        task="t",
        seed=0,
        model_id="m",
        theta=0.1,
        processed_frames=5,
        summary=dict(
            status="completed", success=False, progress=0, elapsed_seconds=1
        ),
    )
    identity = {"a": {"model_id": "m", "theta": 0.1}}
    assert (
        result_summary.paired_summary({"a": [row]}, expected=identity)["a"]["n"]
        == 1
    )
    for change in (
        {"model_id": "wrong"},
        {"theta": 0.2},
        {"summary": {**row["summary"], "status": "error"}},
    ):
        with pytest.raises(ValueError):
            result_summary.paired_summary(
                {"a": [{**row, **change}]}, expected=identity
            )
