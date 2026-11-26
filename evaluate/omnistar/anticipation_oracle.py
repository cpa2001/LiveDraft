"""Next-event oracle helper for diagnostic upper-bound ablations.

At frame ``t``, supplies the ground-truth caption of the segment following the
current segment so metrics can be evaluated at fixed fire times.

Segments follow the released matcher (`eval_infer_result.py`): the first is
zero-width ``(ts0, ts0)``, the rest ``(ts_{i-1}+1, ts_i)``, contiguous.  Frame
``t`` belongs to the first segment whose end is ``>= t``; frames before ``ts0``
(five videos start at 1 or 2 s) fall into segment 0, frames after the last
annotation have no segment and no next event.
"""

import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from evaluate.common.eval_infer_result import (  # noqa: E402
    _load_ground_truth_segments,
    parse_timestamp_to_seconds,
)

Segment = Tuple[int, int, str]


def load_gt_segments(gt_path: str) -> Dict[str, List[Segment]]:
    """``{video_id: [(start, end, caption), ...]}`` in annotation order."""
    return dict(_load_ground_truth_segments(gt_path))


def current_segment_index(segments: Sequence[Segment], t: int) -> Optional[int]:
    """Index of the segment frame ``t`` falls in, or None past the last one."""
    for i, (_start, end, _caption) in enumerate(segments):
        if t <= end:
            return i
    return None


def next_event_caption(segments: Sequence[Segment], t: int) -> Optional[str]:
    """GT caption of the segment after the one containing ``t``; None at the end."""
    i = current_segment_index(segments, t)
    if i is None or i + 1 >= len(segments):
        return None
    return segments[i + 1][2]


def load_fire_schedule(result_path: str) -> Dict[str, List[int]]:
    """Fire seconds per video from a commit-only ``online_eval_result.jsonl``.

    Commit-only means every delivered line is one fire and its timestamp is the
    fire frame, so the ``result`` column IS the schedule.  Rows that carry a
    ``fires`` list are read from that list instead, which is the same thing
    stated directly.
    """
    schedule: Dict[str, List[int]] = {}
    with open(result_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("fires"):
                seconds = [int(f["t"]) for f in row["fires"]]
            else:
                seconds = [parse_timestamp_to_seconds(ts) for ts, _ in row["result"]]
            if not seconds or seconds[0] != 0:
                raise ValueError(
                    "%s: a fire schedule must start with the birth fire at t=0"
                    % row.get("video_id")
                )
            if seconds != sorted(set(seconds)):
                raise ValueError(
                    "%s: fire seconds must be strictly increasing" % row.get("video_id")
                )
            schedule[row["video_id"]] = seconds
    return schedule
