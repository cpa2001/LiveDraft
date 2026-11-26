"""LiveStar STM selects visual evidence; native agent messages stay intact.

Replay completed tool observations into the original ShortTermMemory. Each
observation is one visual-only clip, compressed once at its boundary. Replaying
the same immutable prefix reproduces eviction without resurrecting old frames.
An ongoing watch is outside that replay until its pending reply is committed.
"""
import base64
import copy
from dataclasses import asdict, dataclass
from io import BytesIO
import json
import math
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from inference.streaming_config import resolve_l_max
from inference.tshm import ShortTermMemory


POLICY_NAME = 'livestar_stm_visual_v1'
OMITTED_IMAGE = '[Image data omitted to save tokens]'
DEFAULT_L_MAX = resolve_l_max(SimpleNamespace(backend='qwen3vl'))


@dataclass(frozen=True)
class Qwen3ImageTokens:
    """Qwen3-VL PNG grid cost, matching Qwen2VLImageProcessor.smart_resize.

    Keep this small arithmetic adapter usable in the Python 3.9 environment too,
    whose transformers predates Qwen3-VL. No image rescaling is performed here.
    """
    patch_size: int = 16
    merge_size: int = 2
    min_pixels: int = 65536
    max_pixels: int = 16777216

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError('image processor dimensions must be positive integers')
        if self.min_pixels > self.max_pixels:
            raise ValueError('invalid image processor pixel range')

    @classmethod
    def from_checkpoint(cls, checkpoint):
        checkpoint = Path(checkpoint)
        config = json.loads((checkpoint/'config.json').read_text())
        if config['model_type'] != 'qwen3_vl':
            raise ValueError('STM visual token accounting currently supports Qwen3-VL PNGs only')
        processor = json.loads((checkpoint/'preprocessor_config.json').read_text())
        vision = config['vision_config']
        patch, merge = processor['patch_size'], processor['merge_size']
        if (patch, merge) != (vision['patch_size'], vision['spatial_merge_size']):
            raise ValueError('image processor grid differs from model config')
        if processor.get('do_resize') is False:
            raise ValueError('STM expects the standard Qwen3-VL image resize')
        size = processor['size']
        return cls(patch, merge, processor.get('min_pixels', size['shortest_edge']),
                   processor.get('max_pixels', size['longest_edge']))

    def for_size(self, width, height):
        if min(width, height) <= 0 or max(width, height)/min(width, height) > 200:
            raise ValueError('invalid Qwen image dimensions')
        factor = self.patch_size * self.merge_size
        h, w = round(height/factor)*factor, round(width/factor)*factor
        if h*w > self.max_pixels:
            beta = math.sqrt(height*width/self.max_pixels)
            h = max(factor, math.floor(height/beta/factor)*factor)
            w = max(factor, math.floor(width/beta/factor)*factor)
        elif h*w < self.min_pixels:
            beta = math.sqrt(self.min_pixels/(height*width))
            h = math.ceil(height*beta/factor)*factor
            w = math.ceil(width*beta/factor)*factor
        return (h//self.patch_size)*(w//self.patch_size)//self.merge_size**2

    def __call__(self, url):
        prefix = 'data:image/png;base64,'
        if not isinstance(url, str) or not url.startswith(prefix):
            raise ValueError('STM requires inline PNG observations')
        raw = base64.b64decode(url[len(prefix):], validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.format != 'PNG':
                raise ValueError('STM observation is not PNG')
            return self.for_size(*image.size)


def watch_scores(records):
    """Use the last successful gate/rearm score at each captured prefix.

    Rearm replaces the old candidate's gate score when a new candidate was born.
    Unscored frames use PPL=1.0; no extra inference is scheduled for memory.
    Keys are strings so the metadata survives JSON round trips unchanged.
    """
    scores = {}
    for record in records:
        if record['kind'] not in ('gate', 'rearm') or record.get('error') or 'score' not in record:
            continue
        if record.get('frame_index') is None or record['frame_index'] < 0:
            # A pre-watch decision reference has no associated captured image.
            continue
        ppl = record['score']['ppl']
        if not math.isfinite(ppl) or ppl <= 0:
            raise ValueError('invalid STM frame PPL')
        scores[str(record['frame_index'])] = ppl
    return scores


@dataclass(frozen=True)
class InternVLImageTokens:
    """Mirror vLLM InternVL dynamic tiling, including LiveStar's ToMe16."""
    image_size: int = 448
    min_dynamic_patch: int = 1
    max_dynamic_patch: int = 12
    dynamic_image_size: bool = True
    use_thumbnail: bool = True
    tokens_per_tile: int = 256

    @classmethod
    def from_checkpoint(cls, checkpoint):
        c = json.loads((Path(checkpoint)/'config.json').read_text())
        if c['model_type'] != 'internvl_chat':
            raise ValueError('expected an InternVL-family checkpoint')
        size = c.get('force_image_size') or c['vision_config']['image_size']
        tokens = int((size//c['vision_config']['patch_size'])**2 * c['downsample_ratio']**2)
        if 'LiveStarChatModel' in c['architectures']:
            tokens = c.get('num_tome_tokens', 16)
        return cls(size, c.get('min_dynamic_patch', 1), c.get('max_dynamic_patch', 12),
                   c.get('dynamic_image_size', False), c.get('use_thumbnail', False), tokens)

    def for_size(self, width, height):
        if min(width, height) <= 0:
            raise ValueError('invalid InternVL image dimensions')
        low, high = ((self.min_dynamic_patch, self.max_dynamic_patch)
                     if self.dynamic_image_size else (1, 1))
        ratios = {(i, j) for n in range(low, high+1)
                  for i in range(1, n+1) for j in range(1, n+1) if low <= i*j <= high}
        best, difference = (1, 1), float('inf')
        for ratio in sorted(ratios, key=lambda x: x[0]*x[1]):
            delta = abs(width/height-ratio[0]/ratio[1])
            if delta < difference:
                best, difference = ratio, delta
            elif delta == difference and width*height > .5*self.image_size**2*ratio[0]*ratio[1]:
                best = ratio
        blocks = best[0]*best[1]
        return (blocks + int(self.use_thumbnail and blocks != 1))*self.tokens_per_tile

    def __call__(self, url):
        return Qwen3ImageTokens.__call__(self, url)


def checkpoint_visual_memory(checkpoint, l_max=None):
    config = json.loads((Path(checkpoint)/'config.json').read_text())
    if config['model_type'] == 'qwen3_vl':
        counter, budget = Qwen3ImageTokens.from_checkpoint(checkpoint), DEFAULT_L_MAX
    elif config['model_type'] == 'internvl_chat':
        counter = InternVLImageTokens.from_checkpoint(checkpoint)
        budget = resolve_l_max(SimpleNamespace(tokens_per_frame=counter.tokens_per_tile))
    else:
        raise ValueError('unsupported STM image processor: '+config['model_type'])
    return VisualMemoryPolicy(budget if l_max is None else l_max, counter)


@dataclass(frozen=True)
class VisualMemoryPolicy:
    # Original Qwen3-VL default: STM_FRAMES * nominal tokens/frame = 2520.
    # Actual screenshot costs need not equal the nominal 252 tokens.
    l_max: int = DEFAULT_L_MAX
    image_tokens: Qwen3ImageTokens = Qwen3ImageTokens()

    def __post_init__(self):
        if type(self.l_max) is not int or self.l_max < 1:
            raise ValueError('STM l_max must be a positive integer')

    def protocol(self):
        return dict(policy=POLICY_NAME, l_max=self.l_max,
                    image_processor_type=('internvl' if isinstance(self.image_tokens, InternVLImageTokens) else 'qwen3vl'),
                    image_processor=asdict(self.image_tokens),
                    budget_unit='historical tool visual tokens; captions/text excluded',
                    selection='inference.tshm.ShortTermMemory; median-score pruning then oldest-clip eviction',
                    clips='one completed tool observation per clip; compress once per observation boundary',
                    scores='last successful gate/rearm PPL per frame; unscored frames use 1.0',
                    pinned='initial task media; all causal frames of current watch through pending commit',
                    update='replay immutable observations at decision/watch boundaries; freeze within watch',
                    budget_caveat='STM retains newest clip; tied scores can leave it above l_max',
                    transcript='all roles, text, tool calls/results and full media retained in execution log')

    @classmethod
    def from_protocol(cls, value):
        if value.get('policy') != POLICY_NAME:
            raise ValueError('unknown visual memory policy')
        counter = InternVLImageTokens if value.get('image_processor_type') == 'internvl' else Qwen3ImageTokens
        return cls(value['l_max'], counter(**value['image_processor']))

    def select(self, messages, active_tool_index=None, scores=None):
        if active_tool_index is not None:
            if active_tool_index != len(messages)-1 or messages[active_tool_index]['role'] != 'tool':
                raise ValueError('the active watch must be the last tool observation')
        scores = scores or {}
        stm = ShortTermMemory(self.l_max)
        positions = []
        for mi, message in enumerate(messages):
            if message['role'] != 'tool' or mi == active_tool_index:
                continue
            parts = message['content']
            if any(part['type'] == 'video_url' for part in parts):
                raise ValueError('STM requires PNG tool observations, not encoded video')
            images = [(pi, part) for pi, part in enumerate(parts) if part['type'] == 'image_url']
            if not images:
                continue
            stm.start_clip()
            for fi, (pi, part) in enumerate(images):
                ppl = scores.get(str(mi), {}).get(str(fi), 1.0)
                if not math.isfinite(ppl) or ppl <= 0:
                    raise ValueError('invalid STM frame PPL')
                stm.add_frame(t=len(positions), score=ppl,
                              n_tokens=self.image_tokens(part['image_url']['url']))
                positions.append([mi, pi])
            # The agent's text remains in its original message, outside STM.
            stm.finalize_clip('', 0)
            stm.compress()
        kept = [positions[f.t] for clip in stm.clips for f in clip.frames]
        return dict(history_message_count=len(messages), kept_images=kept,
                    historical_visual_tokens=stm.token_count(),
                    active_tool_index=active_tool_index,
                    active_tool_call_id=(messages[active_tool_index]['tool_call_id']
                                         if active_tool_index is not None else None))


def project_images(messages, selection):
    """Replace omitted tool images in a COPY; keep every other message part."""
    if len(messages) != selection['history_message_count']:
        raise ValueError('visual selection crossed a message boundary')
    active = selection['active_tool_index']
    if active is not None and (active != len(messages)-1 or messages[active]['role'] != 'tool'
                              or messages[active]['tool_call_id'] != selection['active_tool_call_id']):
        raise ValueError('visual selection crossed a watch boundary')
    kept = {tuple(p) for p in selection['kept_images']}
    for mi, pi in kept:
        if messages[mi]['role'] != 'tool' or messages[mi]['content'][pi]['type'] != 'image_url':
            raise ValueError('visual selection refers to a non-image')
    result = copy.deepcopy(messages)
    for mi, message in enumerate(result):
        if message['role'] != 'tool' or mi == active:
            continue
        for pi, part in enumerate(message['content']):
            if part['type'] == 'image_url' and (mi, pi) not in kept:
                message['content'][pi] = dict(type='text', text=OMITTED_IMAGE)
    return result
