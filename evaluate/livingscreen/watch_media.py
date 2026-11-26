"""Render watch media after history selection, leaving canonical frames intact."""
import json
import math

from .visual_memory import OMITTED_IMAGE


OMITTED_VIDEO = '[Video data omitted to save tokens]'
WATCH_MEDIA_PROTOCOL = dict(
    version=1,
    omission='one video omission marker per watch; retained STM frames stay visible',
    timestamps='per visible PNG: <i/fps seconds>, one decimal, original frame index',
    time_origin='start of this watch; nominal recording time, not player or wall-clock time',
    projection='after history filtering; canonical transcript and STM indices unchanged',
    video_transport='processor supplies timestamps; remove manual current-watch labels',
)


def frame_timestamp(index, fps):
    return dict(type='text', text='<%.1f seconds>' % (index / fps))


def render_watch_media(messages):
    """Transform an already-copied, filtered request in place, exactly once.

    Selection retains one placeholder per omitted frame until this final view,
    so frame indices still refer to the original clip even after STM pruning.
    Ordinary screenshots and the initial task image are not watch recordings.
    """
    calls = {}
    for message in messages:
        if message['role'] == 'assistant':
            calls.update((c['id'], c) for c in message.get('tool_calls') or [])
        if message['role'] != 'tool':
            continue
        call = calls.get(message.get('tool_call_id'))
        if call is None or call['function']['name'] != 'watch':
            continue
        content = message['content']
        omitted = dict(type='text', text=OMITTED_IMAGE)
        if not any(p['type'] == 'image_url' or p == omitted for p in content):
            continue
        fps = float(json.loads(call['function']['arguments']).get('fps', 1))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('watch timestamps require positive finite fps')
        parts, index, inserted_omission = [], 0, False
        has_images = any(p['type'] == 'image_url' for p in content)
        for part in content:
            if part['type'] == 'image_url':
                parts.extend([frame_timestamp(index, fps), part])
                index += 1
            elif part == omitted:
                if not inserted_omission:
                    parts.append(dict(type='text', text=OMITTED_VIDEO))
                    inserted_omission = True
                index += 1
            else:
                if not has_images and part['type'] == 'text':
                    part = dict(part, text=part['text'].replace(
                        'Screenshots of the screen recording are shown below.',
                        'The screen recording is shown below.',
                        1,
                    ))
                parts.append(part)
        message['content'] = parts
    return messages
