"""Pixel-only browser policy contracts. No scenario or evaluator imports."""
import json
import math
from urllib.parse import urlsplit, urlunsplit


ACTION_FIELDS = {
    "wait": set(), "notify": set(), "back": set(), "reload": set(),
    "click": {"x", "y"}, "scroll": {"x", "y", "dy"},
    "type": {"x", "y", "text", "submit"}, "press": {"key"},
}
KEYS = {"Enter", "Escape", "Tab", "Shift+Tab", "ArrowDown", "ArrowUp", "PageDown", "PageUp", "Control+a"}


def parse_action(text):
    text = text.strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    obj = json.loads(text)
    if not isinstance(obj, dict) or not {"evidence", "memory", "action"} <= set(obj):
        raise ValueError("expected evidence, memory, action")
    if not isinstance(obj["evidence"], str) or not obj["evidence"].strip() or len(obj["evidence"]) > 2500:
        raise ValueError("missing or excessive evidence")
    if not isinstance(obj["memory"], str) or len(obj["memory"]) > 4000:
        raise ValueError("invalid bounded task memory")
    action = obj["action"]
    if isinstance(action, str):
        if action not in ACTION_FIELDS or set(obj) != {"evidence", "memory", "action"} | ACTION_FIELDS[action]:
            raise ValueError("wrong flat action fields")
        action = {"type":action, **{key:obj[key] for key in ACTION_FIELDS[action]}}
    elif set(obj) != {"evidence", "memory", "action"}:
        raise ValueError("wrong nested action fields")
    if not isinstance(action, dict) or action.get("type") not in ACTION_FIELDS:
        raise ValueError("unknown action")
    kind = action["type"]
    if set(action) != {"type"} | ACTION_FIELDS[kind]:
        raise ValueError("wrong action fields")
    for key in ("x", "y"):
        if key in action and (type(action[key]) not in (int, float) or not math.isfinite(action[key]) or not 0 <= action[key] <= 1000):
            raise ValueError("coordinates must be finite normalized values in [0,1000]")
    if kind == "scroll" and (type(action["dy"]) is not int or not -900 <= action["dy"] <= 900 or action["dy"] == 0):
        raise ValueError("invalid scroll delta")
    if kind == "type" and (not isinstance(action["text"], str) or len(action["text"]) > 1000 or type(action["submit"]) is not bool):
        raise ValueError("invalid typing action")
    if kind == "press" and action["key"] not in KEYS:
        raise ValueError("unsupported key")
    return dict(evidence=obj["evidence"], memory=obj["memory"], action=action)


def select_observations(observations, recent=8, anchors=8):
    """Keep the earliest state per visited URL and recent states, in source order.

    This is an explicit bounded context rule, not a hidden oracle. URLs are the
    browser's visible current address, never extracted from scenario JSON.
    """
    first, seen = [], set()
    for row in observations:
        key = row["url"]
        if key not in seen:
            seen.add(key)
            first.append(row)
    chosen = {row["id"]: row for row in first[:anchors] + observations[-recent:]}
    return [chosen[key] for key in sorted(chosen)]


def actor_prompt(template, task, observations, memory, actions):
    def stable_browser_address(row):
        result=dict(row)
        for key in ['url','before_url','after_url']:
            value=result.get(key)
            if not isinstance(value,str):continue
            parts=urlsplit(value)
            if parts.hostname in {'127.0.0.1','localhost','::1'}:
                result[key]=urlunsplit(('http','sentinel.local',parts.path,parts.query,parts.fragment))
        return result
    return (template.replace("{task}", task)
        .replace("{observations}", json.dumps([stable_browser_address(r) for r in observations], ensure_ascii=False))
        .replace("{memory}", json.dumps(memory, ensure_ascii=False))
        .replace("{actions}", json.dumps([stable_browser_address(r) for r in actions], ensure_ascii=False)))


def validate_decoder(info, expected):
    spec = info["model"]["speculative_decoding"]
    actual = spec["method"]
    if expected == "off" and actual is not None:
        raise ValueError("ordinary B requires speculation disabled on the server")
    if expected == "ngram" and actual != "ngram_gpu":
        raise ValueError("B+ngram requires the native ngram_gpu server, not temporal lookup")
    if info.get("capabilities", {}).get("temporal_spec_v1"):
        raise ValueError("this campaign does not use temporal decoding")
    return spec
