"""Online transcript fold for delivered fires.

Pure Python, zero IO, no torch.

Every fire carries its kind, decided by the session when it generated the text:

- ``birth``  -- the caption generated at frame 0.
- ``commit`` -- the previous caption stays in the history as its own turn and a
  new caption is generated from an empty assistant turn at the fire frame.
- ``revise`` -- the fire frame joins the last clip's user turn and the caption
  is regenerated from the previous caption's first ``locate_j`` tokens
  (historical ``--revise-min-frac``); the new text replaces the previous caption.

Sessions emit birth and commit events. Online revision (``public-clip``) is
recorded per fire as ``public_line_id`` and ``public_revision`` instead, see
:mod:`public_history_session`; the ``revise`` kind is read from older records.

``fires`` keeps every delivered event (Tim* reads all of them); ``fold`` gives
the lines a viewer is left with once each revise has replaced its line.

This module handles the online fire lifecycle and viewer-facing transcript.
The paper's Revise rule (normalized prefix agreement) lives in :mod:`revise`.
"""

from dataclasses import dataclass
from typing import List, Sequence, Tuple

BIRTH = "birth"
COMMIT = "commit"
REVISE = "revise"

KINDS = (BIRTH, COMMIT, REVISE)

TIMESTAMP_READINGS = ("start", "final")


@dataclass(frozen=True)
class FireEvent:
    """One delivered event: frame index, the caption text, and its kind."""

    t: int
    text: str
    kind: str
    committed_prefix: str = ""


@dataclass
class Utterance:
    """One line as a viewer sees it, after its revisions replaced it."""

    t_start: int
    t_final: int
    text: str
    n_revisions: int = 0


def check_event(event: FireEvent) -> None:
    if event.kind not in KINDS:
        raise ValueError("unknown fire kind: %r" % (event.kind,))
    if event.committed_prefix and event.kind != REVISE:
        raise ValueError("a sentence split must accompany a revise event")


def fold(events: Sequence[FireEvent]) -> List[Utterance]:
    """Turn the fire stream into the lines a viewer is left with."""
    if not events:
        return []
    if events[0].kind != BIRTH:
        raise ValueError("a fire stream must open with a birth")
    utterances = []  # type: List[Utterance]
    for event in events:
        check_event(event)
        if event.kind == BIRTH and utterances:
            raise ValueError("a birth after the first fire at t=%d" % event.t)
        if event.kind == REVISE:
            last = utterances[-1]
            last.text = event.committed_prefix or event.text
            last.t_final = event.t
            last.n_revisions += 1
            if event.committed_prefix:
                utterances.append(Utterance(t_start=event.t, t_final=event.t, text=event.text))
        else:
            utterances.append(
                Utterance(t_start=event.t, t_final=event.t, text=event.text)
            )
    return utterances


def to_result(
    utterances: Sequence[Utterance], timestamp: str = "start"
) -> List[Tuple[int, str]]:
    """Project to the (frame, caption) pairs the scorers consume.

    "start" is when the line first appeared on screen, "final" is when its last
    rewrite landed.
    """
    if timestamp not in TIMESTAMP_READINGS:
        raise ValueError(
            "timestamp reading must be one of %r, got %r"
            % (TIMESTAMP_READINGS, timestamp)
        )
    key = "t_start" if timestamp == "start" else "t_final"
    return [(getattr(u, key), u.text) for u in utterances]


def as_dicts(utterances: Sequence[Utterance]) -> List[dict]:
    return [
        {
            "t_start": u.t_start,
            "t_final": u.t_final,
            "text": u.text,
            "n_revisions": u.n_revisions,
        }
        for u in utterances
    ]
