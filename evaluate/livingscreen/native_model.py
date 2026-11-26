"""Transport-only adapter for LivingScreen's released model.chat contract."""

import base64
import hashlib
import json
import time
from pathlib import Path

import requests

from .sampling import greedy_sampling, validate_greedy_request, nonthinking_request, validate_nonthinking_response


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def archive_media(value, root):
    """Externalize log copies only; never mutate the model's message objects."""
    if isinstance(value, dict):
        return {k: archive_media(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [archive_media(v, root) for v in value]
    if isinstance(value, str) and value.startswith('data:') and ';base64,' in value:
        header, encoded = value.split(';base64,', 1)
        if header == 'data:video/jpeg':
            # This wire format is a comma-separated sequence of image base64s,
            # not a single base64 blob. Retain frame order and duplicate padding.
            return dict(data_url_header=header+';base64,', frame_sequence=[
                archive_media('data:image/%s;base64,%s' %
                              ('png' if part.startswith('iVBORw0KGgo') else 'jpeg', part), root)
                for part in encoded.split(',')])
        data = base64.b64decode(encoded, validate=True)
        digest = hashlib.sha256(data).hexdigest()
        ext = {'data:image/png': 'png', 'data:video/mp4': 'mp4',
               'data:image/jpeg': 'jpg'}.get(header, 'bin')
        path = Path(root) / 'media' / (digest + '.' + ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        return {'artifact': str(path), 'sha256': digest, 'bytes': len(data),
                'data_url_header': header + ';base64,'}
    return value


class NativeChat:
    def __init__(self, base_url, model, context, response_types, max_tokens=512,
                 seed=0, timeout=600, session=None, video_format='mp4'):
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model = model
        self.context = context
        self.types = response_types
        self.max_tokens = max_tokens
        self.seed = seed
        greedy_sampling(seed)
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.counts = {}
        if video_format not in ('mp4', 'internvl_frames'):
            raise ValueError('Unknown native video format: ' + video_format)
        self.video_format = video_format

    def chat(self, messages, tools=None, **kwargs):
        task_dir = Path(self.context.task_dir)
        key = str(task_dir)
        index = self.counts.get(key, 0)
        self.counts[key] = index + 1
        path = task_dir / 'requests' / ('%03d.json' % index)
        replacements = []
        if self.video_format == 'internvl_frames':
            from .internvl_native import video_messages
            messages, replacements = video_messages(messages, task_dir)
        payload = dict(model=self.model, messages=messages, **greedy_sampling(self.seed),
                       max_tokens=self.max_tokens,
                       media_io_kwargs={'video': {'video_backend': 'opencv', 'num_frames': -1, 'fps': -1}},
                       mm_processor_kwargs={'do_sample_frames': False},
                       cache_salt=hashlib.sha256(str(task_dir.parent.parent).encode()).hexdigest())
        if self.video_format == 'internvl_frames':
            # The adapter already decodes all frames. InternVL's image processor
            # has no do_sample_frames argument; retain its native image defaults.
            payload.pop('mm_processor_kwargs')
            payload.pop('media_io_kwargs')
            # InternLM's parser matches adjacent special markers exactly.
            payload['spaces_between_special_tokens'] = False
        if tools is not None:
            payload.update(tools=tools, tool_choice='auto')
        payload = nonthinking_request(payload)
        validate_greedy_request(payload)
        # Hash the exact JSON value submitted, with media retained.
        digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False,
                                           sort_keys=True).encode()).hexdigest()
        record = dict(endpoint=self.url, request=archive_media(payload, task_dir), request_sha256=digest,
                      request_started_unix=time.time(), index=index)
        if self.video_format == 'internvl_frames':
            record['native_video_replacements'] = replacements
        started = time.perf_counter()
        try:
            response = self.session.post(self.url, json=payload, timeout=self.timeout)
            record['http_status'] = response.status_code
            try:
                data = response.json()
            except ValueError:
                record['response_text'] = response.text
                raise
            record['response'] = data
            response.raise_for_status()
            validate_nonthinking_response(data)
            message = data['choices'][0]['message']
            calls = [self.types.ToolCall(
                id=c['id'], type=c.get('type', 'function'),
                function=self.types.FunctionCall(**c['function']))
                for c in (message.get('tool_calls') or [])]
            return self.types.ChatResponse(
                role=message.get('role', 'assistant'), content=message.get('content') or '',
                tool_calls=calls,
                reasoning_content=message.get('reasoning') or message.get('reasoning_content') or '',
                reasoning_details=message.get('reasoning_details'))
        except Exception as exc:
            record['error'] = '%s: %s' % (type(exc).__name__, exc)
            raise
        finally:
            record['request_seconds'] = time.perf_counter() - started
            record['response_received_unix'] = time.time()
            write_json(path, record)
