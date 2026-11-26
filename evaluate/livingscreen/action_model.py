"""Direct GUI actions with LiveStar's mean-PPL or top-1 gate.

One pending action batch is revised over a returned watch clip's causal frame
prefixes. Only its final version is returned to the official executor. There
is no captioner, no extra screen capture, and no reuse of executed actions.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import requests

from streaming_config import GateConfig
from streaming_gate import ScoreResult, StreamingGate

from .livestar_model import decode_recording
from .native_model import archive_media, write_json
from .sampling import (greedy_sampling, validate_greedy_request, nonthinking_request,
                       nonthinking_messages, validate_nonthinking_response)
from .state_policy import (StateScore, STATE_PREFIX, POLICY_VERSION, STATE_PROMPTS,
                          prefix_draft, state_messages, state_token_groups, native_stream_messages)
from .watch_media import frame_timestamp


def candidate_message(response):
    """Preserve server-parsed tool arguments and the candidate's reasoning."""
    message = response['choices'][0]['message']
    return dict(role='assistant', content=message.get('content') or '',
                reasoning_content=message.get('reasoning') or message.get('reasoning_content') or '',
                tool_calls=copy.deepcopy(message.get('tool_calls') or []))


def json_action_spans(body):
    """Locate Hermes tool semantics in the original JSON, without reserializing.

    Keep function names and argument keys/scalars. JSON punctuation and the
    envelope's name/arguments keys do not contribute to the action gate.
    """
    parsed = json.loads(body)
    if not isinstance(parsed, dict) or not isinstance(parsed.get('name'), str):
        raise ValueError('invalid native JSON tool call')
    decoder = json.JSONDecoder()
    scalar = re.compile(r'"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null')
    spans, pos = [], body.index('{') + 1
    while True:
        while pos < len(body) and body[pos].isspace(): pos += 1
        if body[pos] == '}': break
        key, end = decoder.raw_decode(body, pos)
        pos = end
        while body[pos].isspace(): pos += 1
        if body[pos] != ':': raise ValueError('invalid JSON tool key')
        pos += 1
        while body[pos].isspace(): pos += 1
        value, end = decoder.raw_decode(body, pos)
        if key == 'name':
            spans.append((pos + 1, end - 1))
        elif key in ('arguments', 'parameters'):
            if not isinstance(value, dict): raise ValueError('native tool arguments must be an object')
            for match in scalar.finditer(body, pos, end):
                left, right = match.span()
                if body[left] == '"': left, right = left + 1, right - 1
                if left < right: spans.append((left, right))
        pos = end
        while body[pos].isspace(): pos += 1
        if body[pos] == '}': break
        if body[pos] != ',': raise ValueError('invalid JSON tool separator')
        pos += 1
    return spans


def _action_decode(tokenizer, ids):
    if tokenizer.__class__.__name__ == 'InternLM2Tokenizer' and hasattr(tokenizer, 'sp_model'):
        # This checkpoint's remote-code decoder inserts spaces around special
        # symbols even with spaces_between_special_tokens=False. Reconstruct its
        # SentencePiece surfaces directly so scoring preserves the prompt IDs.
        raw = bytearray()
        for piece in tokenizer.convert_ids_to_tokens(list(ids)):
            if re.fullmatch(r'<0x[0-9A-Fa-f]{2}>', piece):
                raw.append(int(piece[3:5], 16))
            else:
                raw.extend(piece.replace('\u2581', ' ').encode('utf-8'))
        return raw.decode('utf-8', errors='replace')
    return tokenizer.decode(ids, skip_special_tokens=False, spaces_between_special_tokens=False)


def action_token_positions(tokenizer, prompt_ids):
    """Score tool names, parameter names and values in the FINAL assistant turn.

    Template delimiters and reasoning are conditioning, not gate targets.
    Tokenization must round-trip exactly; offsets select overlapping tokens.
    """
    start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    begin = len(prompt_ids) - 1 - list(reversed(prompt_ids)).index(start_id)
    tail_ids = prompt_ids[begin:]
    tail = _action_decode(tokenizer, tail_ids)
    # InternLM's multimodal expansion can retain a space before the role.
    # Keep the decoded text intact for token round-trip and offset checks.
    if re.match(r"<\|im_start\|>[ \t]*assistant\n", tail) is None:
        raise ValueError("action score does not end in an assistant turn")
    encoded = tokenizer(
        tail, add_special_tokens=False, return_offsets_mapping=True
    )
    if encoded["input_ids"] != list(tail_ids):
        raise ValueError("action score tokenization does not round-trip")
    if 'offset_mapping' not in encoded:
        # InternLM remote-code tokenizers do not expose character offsets.
        # Recover stable decoded-prefix boundaries, retaining ALL byte-fallback
        # tokens for a character that only becomes complete after several IDs.
        boundaries = [0]
        for end in range(1, len(tail_ids)+1):
            prefix = _action_decode(tokenizer, tail_ids[:end])
            stable = 0
            for a, b in zip(prefix, tail):
                if a != b: break
                stable += 1
            if stable < boundaries[-1]:
                raise ValueError('nonmonotonic action token decoding')
            boundaries.append(stable)
        offsets = []
        for i, left in enumerate(boundaries[:-1]):
            right = next((v for v in boundaries[i+1:] if v > left), left)
            offsets.append((left, right))
        encoded['offset_mapping'] = offsets
    # A thought can discuss tool syntax. Only parse after the final think close.
    body_start = tail.rfind('</think>') + len('</think>') if '</think>' in tail else 0
    spans = []
    for block in re.finditer(r'<tool_call>(.*?)</tool_call>', tail, re.S):
        if block.start() < body_start:
            continue
        body = block.group(1)
        offset = block.start(1)
        if body.lstrip().startswith('{'):
            spans.extend((offset + left, offset + right) for left, right in json_action_spans(body))
            continue
        for match in re.finditer(r'<function=([^>]+)>', body):
            spans.append((offset + match.start(1), offset + match.end(1)))
        for match in re.finditer(r'<parameter=([^>]+)>(.*?)</parameter>', body, re.S):
            spans.append((offset + match.start(1), offset + match.end(1)))
            value = match.group(2)
            left = len(value) - len(value.lstrip())
            right = len(value.rstrip())
            if right > left:
                spans.append((offset + match.start(2) + left, offset + match.start(2) + right))
    for block in re.finditer(r'<\|action_start\|><\|plugin\|>(.*?)<\|action_end\|>', tail, re.S):
        if block.start() >= body_start:
            spans.extend((block.start(1) + left, block.start(1) + right)
                         for left, right in json_action_spans(block.group(1)))
    special = set(tokenizer.all_special_ids)
    selected = [begin + i for i, ((left, right), token) in enumerate(
                zip(encoded['offset_mapping'], tail_ids))
                if token not in special and right > left
                and any(left < end and right > start for start, end in spans)]
    if not selected:
        raise ValueError('no scoreable action tokens')
    return selected


def score_from_response(tokenizer, response, state=False):
    ids = response['prompt_token_ids']
    rows = response['prompt_logprobs']
    if rows is None or len(rows) != len(ids):
        raise ValueError('missing aligned action prompt logprobs')
    groups = state_token_groups(tokenizer, ids) if state else None
    positions = [p for group in groups for p in group] if state else action_token_positions(tokenizer, ids)
    nll = []
    for pos in positions:
        row = rows[pos]
        value = None if row is None else row.get(str(ids[pos]), row.get(ids[pos]))
        if value is None or not math.isfinite(value['logprob']):
            raise ValueError('missing/nonfinite action prompt logprob at %d' % pos)
        nll.append(-float(value['logprob']))
    ppl = math.exp(float(np.mean(nll)))
    if not math.isfinite(ppl):
        raise ValueError('nonfinite action perplexity')
    values = dict(ppl=ppl, token_ids=tuple(ids[p] for p in positions), token_nll=tuple(nll))
    return StateScore(**values, group_sizes=tuple(map(len, groups))) if state else ScoreResult(**values)


def watch_video_input(messages, observation):
    """Render only the current causal watch as a lossless frame-sequence video."""
    current = messages[-1]
    if current['role'] != 'tool':
        raise ValueError('watch video requires a current tool observation')
    call = next((c for m in reversed(messages[:-1]) for c in m.get('tool_calls', [])
                 if c['id'] == current.get('tool_call_id')), None)
    if call is None or call['function']['name'] != 'watch':
        raise ValueError('watch video observation must match its issued watch call')
    fps = float(json.loads(call['function']['arguments']).get('fps', 1))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('watch video needs positive fps')
    images = [p['image_url']['url'] for p in current['content'] if p['type'] == 'image_url']
    if not images or len(images) != observation['frames']:
        raise ValueError('watch video must contain exactly the observed causal prefix')
    if not all(u.startswith('data:image/png;base64,') for u in images):
        raise ValueError('watch video preserves original captured PNG bytes')
    frames = [u.split(',', 1)[1] for u in images]
    indices = list(range(len(frames)))
    # Qwen's resize step requires temporal_factor=2 even before its own padding.
    # Repeat the same evidence at the same timestamp, never invent a later frame.
    if len(frames) == 1:
        frames *= 2
        indices = [0, 0]
    result = copy.deepcopy(messages)
    parts, inserted, frame_index = [], False, 0
    content = result[-1]['content']
    for i, part in enumerate(content):
        # The video processor provides its own temporal-patch timestamps.
        # Remove only our label immediately attached to the corresponding PNG.
        if (part == frame_timestamp(frame_index, fps) and i + 1 < len(content)
                and content[i + 1]['type'] == 'image_url'):
            continue
        if part['type'] == 'image_url':
            frame_index += 1
            if not inserted:
                parts.append(dict(type='video_url', video_url=dict(
                    url='data:video/jpeg;base64,' + ','.join(frames))))
                inserted = True
        else:
            if part['type'] == 'text':
                part['text'] = part['text'].replace(
                    'Screenshots of the screen recording are shown below.',
                    'The screen recording is shown below.',
                    1,
                )
            parts.append(part)
    result[-1]['content'] = parts
    media = dict(video=dict(video_backend='opencv', num_frames=-1, fps=fps,
                           frames_indices=indices, total_num_frames=len(frames),
                           duration=len(images)/fps, do_sample_frames=False))
    evidence = dict(observed_frames=len(images), encoded_frames=len(frames), frame_indices=indices,
                    fps=fps, padding_frames=len(frames)-len(images), frame_encoding='lossless PNG',
                    container='video/jpeg sequence loader', reencoded=False)
    return result, media, evidence


class ActionBackend:
    def __init__(self, base_url, model, tokenizer, max_tokens=512, seed=0,
                 session=None, timeout=600, state_policy=False, temporal=False, gate_kind='action',
                 state_policy_version=POLICY_VERSION, observation_style='detailed',
                 native_decisions=False, tool_dialect='hermes', watch_transport='images',
                 gate_context='native'):
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model, self.tokenizer = model, tokenizer
        self.max_tokens, self.seed, self.timeout = max_tokens, seed, timeout
        greedy_sampling(seed)
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.records = []
        self._local_prompt_logprobs: bool | None = None
        self.state_policy, self.temporal, self.gate_kind = state_policy, temporal, gate_kind
        self.native_decisions = native_decisions
        if gate_context not in ('native', 'tools_only'):
            raise ValueError('unknown gate context')
        if gate_context != 'native' and (state_policy or native_decisions):
            raise ValueError('tools-only scoring requires the native action policy')
        self.gate_context = gate_context
        if tool_dialect not in ('hermes', 'internlm'):
            raise ValueError('unsupported native tool dialect')
        self.tool_dialect = tool_dialect
        if watch_transport not in ('images', 'video_frames'):
            raise ValueError('unknown watch transport')
        if watch_transport == 'video_frames' and (tool_dialect != 'hermes' or state_policy or native_decisions):
            raise ValueError('video frame transport requires the native Qwen policy')
        self.watch_transport = watch_transport
        self.last_generation_input = None
        if native_decisions and not state_policy:
            raise ValueError('native stream integration requires the state watch observer')
        if state_policy_version not in STATE_PROMPTS or observation_style not in ('detailed', 'phase'):
            raise ValueError('invalid state prompt configuration')
        self.state_policy_version, self.observation_style = state_policy_version, observation_style

    def reset_generation_input(self):
        self.last_generation_input = None

    def _prepare_local_score(self, payload: dict[str, Any]) -> list[int] | None:
        """Resolve task targets against the service's expanded prompt tokens.

        Args:
            payload: Chat request updated in place with the score range.

        Returns:
            Expected input IDs, or None for a legacy service.
        """
        if self._local_prompt_logprobs is None:
            if not callable(getattr(self.session, "get", None)):
                self._local_prompt_logprobs = False
            else:
                info_url: str = self.url.rsplit("/chat/completions", 1)[0]
                info = self.session.get(
                    info_url + "/livestar/info", timeout=self.timeout
                )
                if info.status_code in (404, 405):
                    self._local_prompt_logprobs = False
                else:
                    info.raise_for_status()
                    self._local_prompt_logprobs = (
                        info.json()
                        .get("capabilities", {})
                        .get("local_prompt_logprobs_v1")
                        is True
                    )
        if not self._local_prompt_logprobs:
            return None

        tokenization_keys: tuple[str, ...] = (
            "model",
            "messages",
            "tools",
            "add_generation_prompt",
            "continue_final_message",
            "chat_template",
            "chat_template_kwargs",
            "add_special_tokens",
            "media_io_kwargs",
            "mm_processor_kwargs",
        )
        tokenization = {
            key: payload[key] for key in tokenization_keys if key in payload
        }
        response = self.session.post(
            self.url.rsplit("/v1/", 1)[0] + "/tokenize",
            json=tokenization,
            timeout=self.timeout,
        )
        response.raise_for_status()
        token_ids: list[int] = response.json()["tokens"]
        positions: list[int]
        if self.gate_kind == "state":
            positions = [
                position
                for group in state_token_groups(self.tokenizer, token_ids)
                for position in group
            ]
        else:
            positions = action_token_positions(self.tokenizer, token_ids)
        if not positions:
            raise ValueError("no scoreable action tokens")
        payload.update(
            prompt_logprobs_start=min(positions),
            prompt_logprobs_end=max(positions) + 1,
            skip_reading_prefix_cache=False,
        )
        return token_ids

    def request(self, messages, tools, directory, kind, frame_index=None, candidate=None,
                draft=None, observation=None, native_confirmation=False, tool_choice='auto',
                model_input_override=None):
        if kind == 'generate':
            self.reset_generation_input()
        if model_input_override is not None and (candidate is None or kind != 'rearm'
                or frame_index != -1 or observation is not None or self.state_policy or draft is not None):
            raise ValueError('model input override is only for pre-watch birth scoring')
        if tool_choice not in ('auto', 'required'):
            raise ValueError('unsupported tool choice')
        if tool_choice == 'required' and (kind != 'generate' or candidate is not None or self.state_policy):
            raise ValueError('required tools are only supported for native generation')
        if tool_choice == 'required' and draft is not None:
            raise ValueError('required-tool grammar is incompatible with temporal drafts in this runtime')
        if native_confirmation and (not self.native_decisions or candidate is not None or draft is not None):
            raise ValueError('native confirmation is a fresh, non-speculative decision')
        use_state = self.state_policy and not native_confirmation and (
            not self.native_decisions or observation is not None)
        if native_confirmation:
            messages = native_stream_messages(messages, observation)
        elif use_state:
            messages = state_messages(messages, observation, self.state_policy_version, self.observation_style)
        payload = dict(model=self.model, messages=copy.deepcopy(messages), tools=tools,
                       tool_choice=tool_choice, **greedy_sampling(self.seed), max_tokens=self.max_tokens,
                       return_token_ids=True, return_prompt_text=True,
                       media_io_kwargs={'video': {'video_backend': 'opencv', 'num_frames': -1, 'fps': -1}},
                       mm_processor_kwargs={'do_sample_frames': False},
                       cache_salt=hashlib.sha256(str(Path(directory).parents[3]).encode()).hexdigest())
        transport = None
        if model_input_override is not None:
            if set(model_input_override) != {'messages', 'media_io_kwargs', 'mm_processor_kwargs'}:
                raise ValueError('invalid saved model input context')
            payload.update(copy.deepcopy(model_input_override))
        elif self.watch_transport == 'video_frames' and observation is not None:
            payload['messages'], payload['media_io_kwargs'], transport = watch_video_input(messages, observation)
        if self.tool_dialect == 'internlm':
            # Match the native baseline's special-token rendering. Harness
            # observations are PNGs, so Qwen-specific video options do not apply.
            payload['spaces_between_special_tokens'] = False
            payload.pop('media_io_kwargs')
            payload.pop('mm_processor_kwargs')
        if candidate is not None:
            scored_message = candidate_message(candidate)
            if self.gate_context == 'tools_only':
                # Re-evaluate the tools against current observations. An old
                # explanation such as "more evidence is needed" must not force
                # the same action after that evidence has arrived. This is a
                # private scoring view; output/history/draft remain untouched.
                scored_message['content'] = ''
            payload['messages'].append(scored_message)
            payload.update(add_generation_prompt=False, continue_final_message=False,
                           max_tokens=1, temperature=0, top_p=1, top_k=-1,
                           prompt_logprobs=0)
        elif use_state:
            payload['messages'].append(dict(role='assistant', content=STATE_PREFIX))
            payload.update(add_generation_prompt=False, continue_final_message=True)
        payload = nonthinking_request(payload)
        if draft is not None:
            if not self.temporal or candidate is not None or kind != 'generate':
                raise ValueError('drafts are only allowed for temporal generation')
            payload['vllm_xargs'] = {'livestar_temporal_draft': prefix_draft(draft)}
        validate_greedy_request(payload)
        index = len(self.records)
        record = dict(index=index, kind=kind, frame_index=frame_index,
                      endpoint=self.url, request_started_unix=time.time(),
                      request=archive_media(payload, Path(directory).parents[1]))
        if observation is not None:
            record['observation'] = observation
        if transport is not None:
            record['watch_transport'] = transport
        if model_input_override is not None:
            record['birth_model_input_reused'] = True
        if candidate is not None:
            record['gate_context'] = self.gate_context
        if native_confirmation:
            record['native_confirmation'] = True
        if use_state:
            record.update(state_policy_version=self.state_policy_version, observation_style=self.observation_style)
        self.records.append(record)
        start = time.perf_counter()
        try:
            expected_score_ids: list[int] | None = None
            if candidate is not None:
                expected_score_ids = self._prepare_local_score(payload)
                record["score_prepare_seconds"] = time.perf_counter() - start
                record["request"] = archive_media(
                    payload, Path(directory).parents[1]
                )
            response = self.session.post(
                self.url, json=payload, timeout=self.timeout
            )
            record["http_status"] = response.status_code
            data = response.json()
            record["response"] = data
            response.raise_for_status()
            if candidate is None:
                validate_nonthinking_response(data)
                if self.watch_transport == "video_frames":
                    self.last_generation_input = {
                        k: copy.deepcopy(payload[k])
                        for k in (
                            "messages",
                            "media_io_kwargs",
                            "mm_processor_kwargs",
                        )
                    }
                if use_state:
                    record["raw_message"] = copy.deepcopy(
                        data["choices"][0]["message"]
                    )
                    data["choices"][0]["message"]["content"] = STATE_PREFIX + (
                        record["raw_message"].get("content") or ""
                    )
                    record["response_content_prefix"] = STATE_PREFIX
            if candidate is not None:
                if (
                    expected_score_ids is not None
                    and data["prompt_token_ids"] != expected_score_ids
                ):
                    raise ValueError("tokenize and score prompt IDs differ")
                try:
                    score = (
                        score_from_response(self.tokenizer, data, state=True)
                        if self.gate_kind == "state"
                        else score_from_response(self.tokenizer, data)
                    )
                except ValueError as error:
                    if expected_score_ids is None:
                        raise
                    record["score_fallback_reason"] = str(error)
                    payload.pop("prompt_logprobs_start")
                    payload.pop("prompt_logprobs_end")
                    payload["skip_reading_prefix_cache"] = True
                    record["score_fallback_request"] = archive_media(
                        payload, Path(directory).parents[1]
                    )
                    response = self.session.post(
                        self.url, json=payload, timeout=self.timeout
                    )
                    response.raise_for_status()
                    data = response.json()
                    if data["prompt_token_ids"] != expected_score_ids:
                        raise ValueError("fresh score prompt IDs differ")
                    score = score_from_response(
                        self.tokenizer, data, state=self.gate_kind == "state"
                    )
                    record["response"] = data
                record["score"] = dict(
                    ppl=score.ppl,
                    token_ids=list(score.token_ids),
                    token_nll=list(score.token_nll),
                )
                if self.gate_kind == "state":
                    record["score"]["group_sizes"] = list(score.group_sizes)
                # Retain scored-token evidence, not every vocabulary logprob
                # dictionary for the full GUI context at every frame.
                record['response'] = dict(data)
                record['response'].pop('prompt_logprobs', None)
                return score
            return data
        except Exception as exc:
            record['error'] = '%s: %s' % (type(exc).__name__, exc)
            raise
        finally:
            record['request_seconds'] = time.perf_counter() - start
            record['ended_unix'] = time.time()
            write_json(Path(directory) / 'internal_requests' / ('%04d.json' % index), record)


def recording_in_messages(messages):
    videos = [(mi, ci, part['video_url']['url'])
              for mi, message in enumerate(messages) if message.get('role') == 'tool'
              and isinstance(message.get('content'), list)
              for ci, part in enumerate(message['content']) if part.get('type') == 'video_url']
    if len(videos) > 1:
        raise ValueError('direct actor expects at most one retained tool recording')
    return videos[0] if videos else None


def frame_prefix_messages(messages, location, frames):
    """Replace just the current video with its observed image prefix."""
    mi, ci, _ = location
    result = copy.deepcopy(messages)
    content = []
    for frame in frames:
        content.extend([dict(type='text', text='[Recording frame %d, t=%.3fs]' % (frame['index'], frame['pts'])),
                        dict(type='image_url', image_url={'url': frame['data_url']})])
    result[mi]['content'][ci:ci + 1] = content
    return result


class DirectActionChat:
    def __init__(self, backend, context, response_types, method, alpha=1.03, theta=4.0,
                 decoder=decode_recording):
        if method not in ('actor_A', 'actor_lookup'):
            raise ValueError('direct actor campaign only supports A and lookup')
        self.backend, self.context, self.types = backend, context, response_types
        self.method, self.alpha, self.theta, self.decoder = method, alpha, theta, decoder
        self.counts = {}

    def chat(self, messages, tools=None, **kwargs):
        messages = nonthinking_messages(messages)
        task = Path(self.context.task_dir)
        index = self.counts.get(str(task), 0)
        self.counts[str(task)] = index + 1
        directory = task / 'actor_steps' / ('%03d' % index)
        directory.mkdir(parents=True, exist_ok=True)
        self.backend.records = []
        record = dict(index=index, method=self.method, request_started_unix=time.time(),
                      request=dict(messages=archive_media(messages, task), tools=tools,
                                   **greedy_sampling(), max_tokens=self.backend.max_tokens),
                      frames=[], candidate_generations=0, gate_scores=0, rearm_scores=0,
                      complete=False, committed=False)
        write_json(directory / 'input.json', record['request'])
        started = time.perf_counter()
        final = None
        try:
            location = recording_in_messages(messages)
            if location is None:
                final = self.backend.request(messages, tools, directory, 'generate')
                record['candidate_generations'] += 1
            else:
                if not location[2].startswith('data:video/mp4;base64,'):
                    raise ValueError('expected official inline recording')
                raw = base64.b64decode(location[2].split(',', 1)[1], validate=True)
                recording = self.decoder(raw, directory / 'recording')
                frames = []
                for frame in recording['frames']:
                    payload = Path(frame['path']).read_bytes()
                    if hashlib.sha256(payload).hexdigest() != frame['sha256']:
                        raise ValueError('decoded frame changed')
                    frames.append(dict(frame, data_url='data:image/png;base64,' + base64.b64encode(payload).decode()))
                record.update(mp4_sha256=hashlib.sha256(raw).hexdigest(), frame_count=len(frames),
                              watch_tool_call_id=messages[location[0]].get('tool_call_id'))
                gate = StreamingGate(GateConfig(alpha=self.alpha, k=0 if self.method == 'actor_A' else 1,
                                     theta=self.theta, exclude_special=False, num_runs=1, recall_in_context=False))
                reference_ids = None
                for i, frame in enumerate(frames):
                    prefix = frame_prefix_messages(messages, location, frames[:i + 1])
                    trace = dict(frame_index=i, pts=frame['pts'], observed_frames=i + 1,
                                 started_unix=time.time(), fired=final is None, reason='birth' if final is None else 'gate')
                    if final is not None and gate.reference is not None:
                        score = self.backend.request(prefix, tools, directory, 'gate', i, final)
                        record['gate_scores'] += 1
                        if score.token_ids != reference_ids:
                            raise ValueError('action token identity changed across observations')
                        decision = gate.decide(score)
                        trace.update(fired=decision.fired, ppl=score.ppl, statistic=decision.statistic,
                                     reference_ppl=gate.reference.reference_ppl,
                                     threshold=self.alpha if self.method == 'actor_A' else self.theta)
                    elif final is not None:
                        trace.update(fired=True, reason='previous_response_has_no_tool_calls')
                    if trace['fired']:
                        final = self.backend.request(prefix, tools, directory, 'generate', i)
                        record['candidate_generations'] += 1
                        trace['candidate_request_index'] = len(self.backend.records) - 1
                        # Every official decision owns a NEW pending batch. No
                        # candidate survives return to the official executor.
                        gate.reference = None
                        if candidate_message(final)['tool_calls'] and i < len(frames) - 1:
                            score = self.backend.request(prefix, tools, directory, 'rearm', i, final)
                            record['rearm_scores'] += 1
                            reference_ids = score.token_ids
                            gate.arm(i, score)
                    trace['ended_unix'] = time.time()
                    record['frames'].append(trace)
                    write_json(directory / 'trace.json', record)
            message = candidate_message(final)
            calls = [self.types.ToolCall(id=c['id'], type=c.get('type', 'function'),
                     function=self.types.FunctionCall(**c['function'])) for c in message['tool_calls']]
            result = self.types.ChatResponse(role='assistant', content=message['content'], tool_calls=calls,
                       reasoning_content=message['reasoning_content'],
                       reasoning_details=final['choices'][0]['message'].get('reasoning_details'))
            record.update(complete=True, committed=True,
                          committed_tool_calls=copy.deepcopy(message['tool_calls']))
            record['response'] = copy.deepcopy(final)
            # Outer request accounting includes ALL actor work, not only the
            # last candidate. Internal requests retain original usage details.
            usage = {}
            for inner in self.backend.records:
                for key, value in inner.get('response', {}).get('usage', {}).items():
                    if isinstance(value, (int, float)):
                        usage[key] = usage.get(key, 0) + value
            record['response']['usage'] = usage
            return result
        except Exception as exc:
            record['error'] = '%s: %s' % (type(exc).__name__, exc)
            raise
        finally:
            record.update(request_seconds=time.perf_counter() - started, ended_unix=time.time(),
                          internal_requests=len(self.backend.records),
                          internal_request_seconds=sum(r['request_seconds'] for r in self.backend.records))
            write_json(directory / 'trace.json', record)
            write_json(task / 'requests' / ('%03d.json' % index), record)
