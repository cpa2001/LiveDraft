"""InternVL's numbered-frame representation of a complete official watch MP4.

The upstream InternVL3 example uses one 448px tile per video frame and
FrameN labels. Keep all recorded frames here, with no temporal subsampling.
Screenshots, text, tools, history filtering and action scheduling are untouched.
"""
import base64
import copy
import hashlib
import io
from pathlib import Path

from .recorded import recorded_path


def video_messages(messages, directory):
    from PIL import Image
    from .livestar_model import decode_recording

    converted = copy.deepcopy(messages)
    replacements = []
    for mi, message in enumerate(converted):
        if not isinstance(message.get('content'), list):
            continue
        parts = []
        for ci, part in enumerate(message['content']):
            if part.get('type') != 'video_url':
                parts.append(part)
                continue
            url = part['video_url']['url']
            if not url.startswith('data:video/mp4;base64,'):
                raise ValueError('InternVL native transport requires an official MP4 data URL')
            clip = base64.b64decode(url.split(',', 1)[1], validate=True)
            digest = hashlib.sha256(clip).hexdigest()
            recording = decode_recording(clip, Path(directory) / 'native_videos' / digest)
            hashes = []
            for frame in recording['frames']:
                # Equivalent to upstream dynamic_preprocess(max_num=1). Resizing
                # before transport keeps screenshot dynamic tiling independent.
                with Image.open(frame['path']) as image:
                    image = image.convert('RGB').resize((448, 448), Image.Resampling.BICUBIC)
                    encoded = io.BytesIO()
                    image.save(encoded, format='PNG')
                data = encoded.getvalue()
                hashes.append(hashlib.sha256(data).hexdigest())
                parts.extend([
                    dict(type='text', text='Frame%d: <image>\n' % (frame['index'] + 1)),
                    dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(data).decode()))])
            replacements.append(dict(message_index=mi, content_index=ci, mp4_sha256=digest,
                                     frame_count=recording['frame_count'], frame_png_sha256=hashes,
                                     frame_pts=[f['pts'] for f in recording['frames']]))
        message['content'] = parts
    return converted, replacements


def restore_media(messages):
    restored = copy.deepcopy(messages)
    for message in restored:
        if not isinstance(message.get('content'), list):
            continue
        for part in message['content']:
            key = part.get('type')
            if key not in ('image_url', 'video_url'):
                continue
            media = part[key]['url']
            if isinstance(media, dict):
                data = recorded_path(media['artifact']).read_bytes()
                if hashlib.sha256(data).hexdigest() != media['sha256']:
                    raise ValueError('Archived native media changed')
                part[key]['url'] = media['data_url_header'] + base64.b64encode(data).decode()
    return restored
