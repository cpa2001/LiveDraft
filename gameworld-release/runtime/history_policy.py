"""Typed transactional history with explicitly accepted candidates."""

import dataclasses
from typing import Any, Protocol


@dataclasses.dataclass(frozen=True)
class HistoryCandidate:
    """A parsed native interaction before supervisor acceptance."""

    frame: dict[str, Any]
    text: str
    client: Any
    proposal: int
    selection_score: float | None = None


class HistoryPolicy(Protocol):
    """The request builder and candidate stage do not mutate accepted state."""

    def payload(
        self, frame: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        """Returns the native request and ordered image paths."""
        ...

    def stage_candidate(self, candidate: HistoryCandidate) -> "HistoryPolicy":
        """Returns an unaccepted snapshot for this candidate."""
        ...

    def trace(self) -> dict[str, Any]:
        """Returns existing audit fields."""
        ...
