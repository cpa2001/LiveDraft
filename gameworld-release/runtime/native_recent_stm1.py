"""One protected completed round and one image-bounded STM round.

The older-image pool uses the existing ShortTermMemory low-PPL pruning rule.
Its budget unit is one image, not a fictitious one-token image. Tied scores
are resolved in favor of the more recent completed round. Associated Native
parsed-action entries travel with the selected image; silent frames do not.
"""

import copy
import math

from agents.harness import memory
from typing import Any
from runtime import history_policy
from runtime import native_recent_history
import tshm


class NativeRecentStm1History(native_recent_history.NativeRecentHistory):
    """Protect one completed round and select one older low-PPL round."""

    def __init__(self, client: Any) -> None:
        super().__init__(client)
        self.entries_by_proposal = {}

    def stage(
        self,
        frame: dict[str, Any],
        text: str,
        *,
        client: Any,
        proposal: int,
        selection_score: float,
    ) -> "NativeRecentStm1History":
        if not math.isfinite(selection_score) or selection_score <= 0:
            raise ValueError(
                "STM selection requires a finite positive admitting-frame PPL"
            )
        staged = copy.copy(self)
        staged.client = copy.copy(client)
        selected = []
        if self.rounds:
            pool = tshm.ShortTermMemory(1)
            pool.start_clip()
            for item in self.rounds:
                pool.add_frame(item["proposal"], item["selection_score"], 1)
            pool.compress()
            # The original median rule retains ties. Enforce the explicit
            # one-image ceiling, with a deterministic recency tie-break.
            chosen = min(pool.clips[0].frames, key=lambda f: (f.score, -f.t))
            selected = [
                copy.deepcopy(
                    next(r for r in self.rounds if r["proposal"] == chosen.t)
                )
            ]
        current = dict(
            proposal=proposal,
            frame_index=frame["frame_index"],
            path=str(frame["path"]),
            text=text,
            selection_score=float(selection_score),
        )
        staged.rounds = selected + [current]
        latest_entries = copy.deepcopy(
            list(client.memory_store.snapshot_rounds()[-1])
        )
        if sum(e.type == "image" for e in latest_entries) != 1:
            raise ValueError(
                "A completed Native round must contain exactly one screenshot"
            )
        staged.entries_by_proposal = {
            r["proposal"]: copy.deepcopy(
                self.entries_by_proposal[r["proposal"]]
            )
            for r in selected
        }
        staged.entries_by_proposal[proposal] = latest_entries
        staged.client.memory_store = memory.MemoryStore(2)
        for item in staged.rounds:
            staged.client.memory_store.add_memory_round(
                staged.entries_by_proposal[item["proposal"]]
            )
        return staged

    def payload(
        self, frame: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        payload, paths = super().payload(frame)
        if len(paths) > 3 or paths[:-1] != [r["path"] for r in self.rounds]:
            raise ValueError(
                "STM violated the three-image chronological history contract"
            )
        return payload, paths

    def stage_candidate(
        self, candidate: history_policy.HistoryCandidate
    ) -> "NativeRecentStm1History":
        """Stages the same bounded selection for generation and self-check."""
        if candidate.selection_score is None:
            raise ValueError("STM1 requires an admitting gate score")
        return self.stage(
            candidate.frame,
            candidate.text,
            client=candidate.client,
            proposal=candidate.proposal,
            selection_score=candidate.selection_score,
        )

    def trace(self) -> dict[str, Any]:
        return dict(
            mode="native_recent_stm1",
            memory_rounds=2,
            protected_rounds=1,
            stm_enabled=True,
            stm_max_images=1,
            max_input_images=3,
            stm_budget_unit="images",
            stm_rule="original_low_ppl_pruning_newest_tie",
            score_source="admitting_gate_wait_reference_ppl",
            silent_frames_in_memory=False,
            rounds=copy.deepcopy(self.rounds),
        )


# Historical import compatibility; new code uses the descriptive class name.
NativeRecentSTM1 = NativeRecentStm1History
