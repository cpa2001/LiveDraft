"""Supervisor callbacks preserve separate history and action commits."""

from typing import Any
from runtime import livestar_game_requests


def attach_callbacks(
    policy: Any, packet: dict[str, Any], frame: dict[str, Any]
) -> None:
    """Attaches synchronous callbacks; none may run before causal checks."""
    supervisor = policy.s

    def accept_decision(accepted: float) -> None:
        if (
            packet.get("history_committed")
            or not supervisor.valid(policy.episode)
            or not supervisor.fresh(frame)
            or packet["base_action_seq"] != supervisor.action_seq
        ):
            raise RuntimeError(
                "cannot accept duplicate or stale native history"
            )
        policy.client.memory_store = packet["memory"]
        policy.context = packet["staged_context"]
        packet["history_committed"] = True
        supervisor.log.append(
            "ours_history",
            episode_id=policy.episode,
            event="decision_completed",
            proposal=packet["proposal"],
            frame_index=frame["frame_index"],
            time=accepted,
            **policy.context.trace(),
        )

    if policy.history_update == "completed_decisions":
        packet["on_decision"] = accept_decision

    def record_invalid_round() -> None:
        if packet.get("history_committed") or packet["committed"]:
            raise RuntimeError("cannot record a decision twice")
        policy.client.memory_store = packet["memory"]
        policy.context = packet["staged_context"]
        packet["history_committed"] = True
        supervisor.log.append(
            policy.context.log_name,
            episode_id=policy.episode,
            event="invalid_decision",
            proposal=packet["proposal"],
            frame_index=packet["frame"]["frame_index"],
            time=supervisor.log.now(),
            **policy.context.trace(),
        )

    if policy.keep_invalid_native_rounds:
        packet["on_invalid"] = record_invalid_round

    def commit(submit: float) -> None:
        if packet["committed"] or "reference" not in packet:
            raise RuntimeError(
                "cannot commit an unprepared or already committed candidate"
            )
        if policy.history_update == "completed_decisions" and not packet.get(
            "history_committed"
        ):
            raise RuntimeError(
                "input submitted before native decision history acceptance"
            )
        packet["committed"] = True
        packet["submitted_at"] = submit
        if policy.history_update in {"legacy", "submitted"}:
            policy.client.memory_store = packet["memory"]
            policy.context = packet["staged_context"]
            packet["history_committed"] = True
        ref = packet["reference"]
        if ref is not None:
            policy.reference = ref
            policy.action_gate.arm(
                packet["proposal"],
                livestar_game_requests.response_score(ref["ids"], ref["nll"]),
            )
            supervisor.log.append(
                "action_gate_references",
                episode_id=policy.episode,
                proposal=packet["proposal"],
                frame_index=frame["frame_index"],
                time=submit,
                self_check=ref.get("self_check", True),
                reference_kind=ref.get("reference_kind", "self_check"),
                source_check_id=ref.get("source_check_id"),
                token_ids=list(ref["ids"]),
                token_nll=list(ref["nll"]),
                scored_indices=ref["indices"],
                generation_context_sha256=ref["generation_context_sha256"],
                self_check_context_sha256=ref.get("self_check_context_sha256"),
                score_context_sha256=ref.get("score_context_sha256"),
            )
        supervisor.log.append(
            "async_commits",
            episode_id=policy.episode,
            proposal=packet["proposal"],
            frame_index=frame["frame_index"],
            time=submit,
            action_seq=supervisor.action_seq,
            base_action_seq=packet["base_action_seq"],
        )
        if policy.history_update in {"legacy", "submitted"}:
            supervisor.log.append(
                policy.context.log_name,
                episode_id=policy.episode,
                event="commit",
                proposal=packet["proposal"],
                time=submit,
                **policy.context.trace(),
            )

    packet["on_submit"] = commit
