"""Non-thinking task states, their score spans, and prefix draft provenance."""
import copy
from dataclasses import dataclass
import math
import re

import numpy as np

from streaming_gate import GateDecision, GateReference, ScoreResult

POLICY_VERSION = 'livingscreen_state_v3_native'
STATE_PREFIX = '<state>\nTarget: '
_V3_BODY = '''You are receiving page observations in chronological order and directly deciding the next tool call. Do not output thinking/reasoning steps.
Begin each reply with a concise state block, then call a tool using the fixed format:
<state>
Target: currently visible task-relevant object or page state
Progress: task facts or cumulative observations confirmed so far
Pending: specific visible evidence still missing; write "None" if sufficient
</state>
Use one short phrase per field; do not repeat the full task, write analysis plans, or describe irrelevant background. Write "Uncertain" for unknown details and never fabricate unseen frames.
The state block is a required observation record, not a thinking process; never omit it even when calling only watch or finish.
Keep field order and concise wording; update immediately when facts change rather than keeping stale state.
When labeled "Observation ongoing", the screenshots are only a prefix of the current watch so far and later frames are not yet visible.
Calling watch alone continues the current observation rather than starting a separate recording; if evidence is already sufficient, call a concrete action to finish observing early.
When labeled "Observation complete", decide from all observed frames and request a new watch only if specific evidence is still missing.
Use 0 to 1000 integers for coordinates as specified by the tools; call finish when the task is complete.'''
_NATIVE_TOOLS = ('\nAfter the state block, strictly follow the model tool-calling format and provided tool definitions. '
                 'Use the answer tool to submit choices rather than custom tags like <answer>.')
STATE_PROMPT = _V3_BODY + _NATIVE_TOOLS
# Keep the historical prompt available for fixed-input ablations. Never edit
# frozen artifacts or interpret the experimental v4 as a calibrated policy.
STATE_PROMPTS = {
    'livingscreen_state_v3': _V3_BODY + (
        '\nAfter the state block, strictly use the <tool_call><function=...> tool-call format specified by the tool definitions. '
        'Use the answer tool to submit choices rather than custom tags like <answer>.'),
    POLICY_VERSION: STATE_PROMPT,
    'livingscreen_state_v4_wait': '''You are receiving page observations in chronological order and directly deciding the next tool call. Do not output thinking/reasoning steps.
Begin each reply with a concise observation record, then call a tool using the fixed format:
<state>
Target: current task-relevant object; current playback or page state with visible evidence
Progress: task facts confirmed from frames; explicitly note when action outcomes are unconfirmed
Pending: specific evidence or events not yet observed; write "None" if sufficient
</state>
Use one short phrase per field stating only verifiable facts and missing evidence, without reasoning steps, action plans, or full task restatements.
Judge current state from the latest received frame and cumulative progress from earlier frames; write "Uncertain" when unsure.
Playback state may be playing, paused, ended, or uncertain. A single frame cannot prove playback; check player controls, media timestamp, and consecutive frames.
Capture time is not media playback progress, frame count is not the number of new videos, and a static shot alone does not prove pause or end.
Tool calls like click, swipe, or like only record attempted actions; confirm outcomes only after a new title, author, content, or control change appears.
Without evidence of switching, preserve the prior video identity and cumulative count; do not count another swipe as another watched video.
For Pending, state the specific missing visible event rather than writing "keep watching" or "more info". Once the event appears, update Progress and re-decide the tool.
"Observation ongoing" means only a prefix of the current watch has arrived; calling watch alone continues capture, and you may act early once evidence suffices.
watch only captures the page and does not start, resume, or replay media. If subsequent content is needed while playback is clearly paused or ended, use an appropriate tool to resume or seek and verify.
When labeled "Observation complete", re-decide based on all frames; call watch again only if specific missing evidence can be obtained by waiting.
If an observation brings no new evidence, handle pause, end, or ineffective actions from visible controls and feedback first instead of repeatedly claiming progress.
Do not claim an unfinished video is fully counted; screen changes do not always indicate a new video, and irrelevant visual changes do not alter task facts.
Use 0 to 1000 integers for coordinates as specified by the tools; call finish when the task is complete.''' + _NATIVE_TOOLS,
}
FIELDS = ('Target', 'Progress', 'Pending')
STATE_REMINDER = ('Required output format for this turn: first write a <state> block containing the three lines '
                  '"Target: ", "Progress: ", and "Pending: " in order, then close with </state> and call a tool. '
                  'Record only observed facts and missing evidence, with no reasoning.')


def state_fields(content):
    blocks = list(re.finditer(r'<state>\s*(.*?)\s*</state>', content or '', re.S))
    if len(blocks) != 1:
        raise ValueError('expected one state block')
    block = blocks[0]
    rows = list(re.finditer(r'(?m)^\s*(Target|Progress|Pending):\s*([^\n]+)', block.group(1)))
    if tuple(row.group(1) for row in rows) != FIELDS:
        raise ValueError('state requires target, progress and missing evidence in order')
    fields = []
    for row in rows:
        value = row.group(2)
        left, right = len(value) - len(value.lstrip()), len(value.rstrip())
        if right <= left:
            raise ValueError('state value must be nonempty')
        fields.append((row.group(1), block.start(1) + row.start(2) + left,
                       block.start(1) + row.start(2) + right))
    return fields


def state_messages(messages, observation=None, policy_version=POLICY_VERSION,
                   observation_style='detailed'):
    if policy_version not in STATE_PROMPTS:
        raise ValueError('unknown state policy: ' + policy_version)
    if observation_style not in ('detailed', 'phase'):
        raise ValueError('unknown observation style: ' + observation_style)
    result = copy.deepcopy(messages)
    if not result or result[0]['role'] != 'system':
        raise ValueError('state policy requires the official system message')
    original = result[0]['content']
    original = re.sub(r'(?i)after reasoning in each response[^\n]*', '', original).rstrip()
    result[0]['content'] = original + '\n\n' + STATE_PROMPTS[policy_version]
    if observation is not None:
        if result[-1]['role'] != 'tool' or not isinstance(result[-1]['content'], list):
            raise ValueError('watch state must accompany an official tool observation')
        if observation['phase'] not in ('ongoing', 'complete'):
            raise ValueError('unknown observation phase')
        phase = 'Observation complete' if observation['phase'] == 'complete' else 'Observation ongoing'
        label = (
            '[%s; received %d frames; capture span %.3f s; max %d frames.]'
            % (phase, observation['frames'], observation['elapsed_seconds'],
               observation['max_frames'])) if observation_style == 'detailed' else '[%s.]' % phase
        result[-1]['content'].insert(0, dict(type='text', text=label))
    last = result[-1]
    if last['role'] not in ('user', 'tool'):
        raise ValueError('state decision must follow an observation')
    if isinstance(last['content'], list):
        last['content'].append(dict(type='text', text=STATE_REMINDER))
    else:
        last['content'] += '\n\n' + STATE_REMINDER
    return result


def native_stream_messages(messages, observation):
    """Keep native decisions intact; clarify only an in-flight watch prefix."""
    result = copy.deepcopy(messages)
    if not observation or observation.get('phase') != 'ongoing':
        raise ValueError('native confirmation requires an ongoing observation')
    if not result or result[-1]['role'] != 'tool' or not isinstance(result[-1]['content'], list):
        raise ValueError('native confirmation requires official tool feedback')
    result[-1]['content'].insert(0, dict(type='text', text=(
        'This watch is still ongoing; the frames below are only those captured so far, '
        'and subsequent content has not been seen yet. If further evidence is needed, '
        'call watch only to continue this observation; if evidence is already sufficient '
        'for a concrete action, call that action to end observation early.')))
    return result


def observation_metadata(frames, max_frames, phase='ongoing'):
    return dict(phase=phase, frames=len(frames), max_frames=max_frames,
                elapsed_seconds=frames[-1]['captured_unix'] - frames[0]['captured_unix'])


def state_token_groups(tokenizer, prompt_ids):
    start_id = tokenizer.convert_tokens_to_ids('<|im_start|>')
    begin = len(prompt_ids) - 1 - list(reversed(prompt_ids)).index(start_id)
    tail_ids = prompt_ids[begin:]
    text = tokenizer.decode(tail_ids, skip_special_tokens=False)
    if not text.startswith('<|im_start|>assistant\n'):
        raise ValueError('state score must end in an assistant turn')
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != list(tail_ids):
        raise ValueError('state tokenization does not round-trip')
    special = set(tokenizer.all_special_ids)
    groups = []
    for _, start, end in state_fields(text):
        positions = [begin + i for i, ((left, right), token) in enumerate(
            zip(encoded['offset_mapping'], tail_ids)) if token not in special
            and right > left and left < end and right > start]
        if not positions:
            raise ValueError('state field has no scoreable tokens')
        groups.append(positions)
    return groups


@dataclass(frozen=True)
class StateScore(ScoreResult):
    group_sizes: tuple = ()


class StateGate:
    def __init__(self, theta):
        if not math.isfinite(theta) or theta < 0:
            raise ValueError('invalid state gate threshold')
        self.theta, self.reference, self.group_sizes = theta, None, ()

    def arm(self, t, score):
        if len(score.group_sizes) != 3 or any(n <= 0 for n in score.group_sizes) \
                or sum(score.group_sizes) != len(score.token_ids) \
                or len(score.token_nll) != len(score.token_ids) \
                or not all(math.isfinite(n) for n in score.token_nll):
            raise ValueError('invalid grouped state score')
        self.group_sizes = score.group_sizes
        self.reference = GateReference(t, score.ppl, score.token_ids, score.token_nll)

    def field_rises(self, score):
        if self.reference is None:
            raise ValueError('state gate is not armed')
        if score.token_ids != self.reference.token_ids or score.group_sizes != self.group_sizes:
            raise ValueError('state score identity changed')
        if len(score.token_nll) != len(score.token_ids) or not all(math.isfinite(n) for n in score.token_nll):
            raise ValueError('invalid state token NLL')
        rises = np.asarray(score.token_nll) - np.asarray(self.reference.token_nll)
        groups = np.split(rises, np.cumsum(self.group_sizes)[:-1])
        return tuple(float(np.mean(group)) for group in groups)

    def decide(self, score):
        statistic = max(self.field_rises(score))
        return GateDecision(statistic > self.theta, score.ppl, statistic,
                            score.token_ids, theta_eff=self.theta)


def prefix_draft(response):
    choice = response['choices'][0]
    ids = choice.get('token_ids')
    if choice.get('finish_reason') not in ('stop', 'tool_calls'):
        raise ValueError('incomplete candidate cannot supply a temporal draft')
    if not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError('temporal prefix requires raw generated token IDs')
    return ids[:512]
