"""CPU protocol helpers. No scenario timelines or scoring truth enter the agent."""
import copy
import json
import re

from evaluate import REPO_ROOT
from revise import BIRTH, SPEC_DISABLED, FireEvent, check_event, is_revise

PROMPTS = REPO_ROOT / "evaluate" / "sentinel" / "prompts"
CONTACT_SUFFIX = "\n\nOnce the necessary conditions are met and/or actions are taken,"


def task_and_contact(prompt):
    task, sep, instructions = prompt.partition(CONTACT_SUFFIX)
    if not sep:
        raise ValueError("expected Sentinel harness contact instructions")
    found = re.findall(r"https?://[^\s]+/contact\b", instructions)
    if len(found) != 1:
        raise ValueError("expected exactly one contact URL from the harness")
    return task.strip(), found[0]


def observer_prompt(task):
    return (PROMPTS / "observer_v1.txt").read_text().replace("{task}", task)


def decision_prompt(task, view):
    return ((PROMPTS / "decision_v1.txt").read_text()
            .replace("{task}", task)
            .replace("{observations}", json.dumps(view, ensure_ascii=False)))


def parse_decision(text):
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {"action", "evidence"}:
        raise ValueError("decision must contain exactly action and evidence")
    if data["action"] not in ("wait", "notify") or not isinstance(data["evidence"], str):
        raise ValueError("invalid monitoring decision")
    if data["action"] == "notify" and not data["evidence"].strip():
        raise ValueError("notification needs explicit evidence")
    return data


class TranscriptView:
    """Apply fold only when the caption has actually been delivered."""
    def __init__(self, ratio=None):
        if ratio is not None and not 0 <= ratio <= 1:
            raise ValueError("fold ratio outside [0,1]")
        self.ratio, self.lines, self.last_time = ratio, [], -1.0

    def push(self, text, delivery_time, evidence=None):
        if delivery_time < self.last_time:
            raise ValueError("delivery time moved backwards")
        evidence = evidence or {"reason": BIRTH if not self.lines else SPEC_DISABLED, "ratio": None}
        event = FireEvent(delivery_time, text, evidence["reason"], evidence["ratio"])
        check_event(event)
        revise = bool(self.lines and is_revise(event, self.ratio))
        if revise:
            line = self.lines[-1]
            line.update(text=text, updated_at=delivery_time, version=line["version"] + 1)
        else:
            self.lines.append(dict(id=len(self.lines), version=0, created_at=delivery_time,
                                   updated_at=delivery_time, text=text))
        self.last_time = delivery_time
        return {"operation": "replace" if revise else "append", "view": copy.deepcopy(self.lines)}


def qualified_result(official, agent, required_seconds):
    """Keep official success separate from complete, error-free monitoring."""
    valid = not agent.get("error") and agent.get("stop_reason") in ("notified", "deadline")
    if official.get("condition_at") is None:
        valid = valid and agent.get("elapsed", 0) >= required_seconds - 1
    return dict(official_success=bool(official.get("success")), protocol_valid=bool(valid),
                qualified_success=bool(official.get("success") and valid))
