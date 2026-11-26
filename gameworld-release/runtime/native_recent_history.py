"""Native General's two-round memory, without visual STM."""

import copy
from pathlib import Path


from typing import Any

from runtime import history_policy
from runtime import model_capabilities


def native_history_layout(model_key: str) -> str:
    """Returns the registered native prompt layout."""
    return model_capabilities.get_model(model_key).history_layout


def native_history_update(model_key: str) -> str:
    """Returns the legacy acceptance behavior, not a profile default."""
    return model_capabilities.get_model(model_key).legacy_history_update


class NativeRecentHistory:
    """Two native interaction rounds with deferred acceptance."""

    log_name = "ours_history"
    trace_key = "history"

    def __init__(self, client: Any) -> None:
        if (
            not client.config.enable_memory
            or client.config.memory_rounds != 2
            or client.config.memory_format != "vtvtvt"
            or client.memory_store is None
            or client.memory_store.capacity != 2
        ):
            raise ValueError(
                "Native recent history requires the original two multimodal rounds"
            )
        self.client = copy.copy(client)
        self.client.memory_store = copy.deepcopy(client.memory_store)
        self.rounds = []

    def payload(
        self, frame: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        path = Path(frame["path"])
        system, user, entries = self.client.prepare_prompt(path)
        payload = self.client.build_request_payload(
            system_prompt=system,
            user_prompt=user,
            memory_entries=entries,
            tools=self.client.action_tools(),
            screenshot_path=path,
        )
        paths = [
            str(e.image_file())
            for e in entries
            if e.type == "image" and e.image_file() is not None
        ] + [str(path)]
        # Keep the native builder's template options: Qwen3.5 supplies its switch,
        # while Qwen3-VL Instruct omits it. Injecting a switch breaks payload parity.
        return payload, paths

    def stage(
        self, frame: dict[str, Any], text: str, *, client: Any, proposal: int
    ) -> "NativeRecentHistory":
        # get_action already recorded the candidate through native MemoryStore.
        # Install only after the supervisor accepts the current decision: actual
        # input submission, or a rejected Qwen3-VL decision (never an expiry).
        staged = copy.copy(self)
        staged.client = copy.copy(client)
        staged.client.memory_store = copy.deepcopy(client.memory_store)
        staged.rounds = (
            self.rounds
            + [
                dict(
                    proposal=proposal,
                    frame_index=frame["frame_index"],
                    path=str(frame["path"]),
                    text=text,
                )
            ]
        )[-2:]
        return staged

    def stage_candidate(
        self, candidate: history_policy.HistoryCandidate
    ) -> "NativeRecentHistory":
        """Stages native entries without committing them."""
        return self.stage(
            candidate.frame,
            candidate.text,
            client=candidate.client,
            proposal=candidate.proposal,
        )

    def trace(self) -> dict[str, Any]:
        return dict(
            mode="native_recent",
            memory_rounds=2,
            rounds=copy.deepcopy(self.rounds),
        )
