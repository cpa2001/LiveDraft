"""LiveStar processing of completed watch clips inside the official chat seam.

Only a current tool video's content is replaced in the actor request. The
benchmark's history, images, prompts, tools and action scheduling stay intact.
"""
import argparse
import base64
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

from evaluate import REPO_ROOT
from .native_model import archive_media, write_json


def append_json(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def validate_observer(info, method):
    spec = info['model']['speculative_decoding']
    if method == 'B':
        if spec.get('method') is not None:
            raise ValueError('B requires ordinary observer decoding')
    elif method == 'lookup':
        if (spec.get('method') != 'temporal_gpu' or spec.get('num_speculative_tokens') != 4
                or spec.get('temporal_lookup') != [1, 4]):
            raise ValueError('lookup requires temporal_gpu K=4, n=1..4')
    else:
        raise ValueError('unknown observer method')
    if info['model']['max_model_len'] != 8192:
        raise ValueError('observer context must be 8192')


def observer_args(model_path, base_url):
    from streaming_config import add_streaming_arguments, add_arrival_arguments, StreamingProfile
    from evaluate.vllm_eval.eval_qwen3vl_vllm import engine_arguments
    parser = argparse.ArgumentParser()
    add_streaming_arguments(parser, StreamingProfile.OMNISTAR)
    add_arrival_arguments(parser)
    engine_arguments(parser)
    return parser.parse_args([
        '--backend', 'qwen35', '--model-kind', 'instruct', '--model-path', str(model_path),
        '--vllm-base-url', base_url, '--vllm-model', 'livestar-qwen35-9b',
        '--engine-max-model-len', '8192', '--max-pixels', '262144',
        '--l-max', '2520', '--max-new-tokens', '64', '--num-runs', '1',
        '--gate-k', '1', '--gate-theta', '4', '--gate-exclude-special',
        '--no-retrieval', '--no-viscache', '--vllm-spec-decode', 'off',
        '--clock', 'unpaced', '--cot-mode', 'off', '--planner-mode', 'off'])


def decode_recording(clip, directory):
    """Decode every encoded MP4 frame, without recapturing or resampling."""
    import cv2
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    movie = directory / 'recording.mp4'
    movie.write_bytes(clip)
    cap = cv2.VideoCapture(str(movie))
    try:
        if not cap.isOpened():
            raise ValueError('cannot open official recording')
        fps = cap.get(cv2.CAP_PROP_FPS)
        expected = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not math.isfinite(fps) or fps <= 0 or expected < 1:
            raise ValueError('invalid official recording metadata')
        frames = []
        while True:
            ok, pixels = cap.read()
            if not ok:
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(pts) or (frames and pts <= frames[-1]['pts']):
                raise ValueError('missing or non-increasing decoded recording PTS')
            path = directory / 'frames' / ('%06d.png' % len(frames))
            path.parent.mkdir(exist_ok=True)
            if not cv2.imwrite(str(path), pixels):
                raise IOError('failed to archive decoded frame')
            frames.append(dict(index=len(frames), pts=pts, path=str(path.resolve()),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if len(frames) != expected:
            raise ValueError('decoded %d of %d recorded frames' % (len(frames), expected))
        metadata = dict(fps=fps, frame_count=len(frames), duration_seconds=len(frames)/fps,
                        mp4_sha256=hashlib.sha256(clip).hexdigest(), frames=frames)
        write_json(directory / 'recording.json', metadata)
        return metadata
    finally:
        cap.release()


class ClipObserver:
    def __init__(self, model_path, base_url, method, run_dir):
        from streaming_config import streaming_config_from_args
        from evaluate.vllm_eval.eval_qwen3vl_vllm import build_engine, provenance
        self.args = observer_args(model_path, base_url)
        self.config = streaming_config_from_args(self.args)
        self.engine = build_engine(self.args)
        validate_observer(self.engine.server_info, method)
        self.prompt = (REPO_ROOT / 'evaluate/prompts/qwen3vl_1s_syntax_detail.txt').read_text()
        self.directory = None
        self.request_index = 0
        self.frame_index = None
        self.run_dir = Path(run_dir)
        self.identity = dict(method=method, args=vars(self.args), streaming=asdict(self.config),
                             prompt=self.prompt, prompt_sha256=hashlib.sha256(self.prompt.encode()).hexdigest(),
                             sampling=self.engine.caption_sampling,
                             info=self.engine.server_info, **provenance(self.engine, 'qwen35'))
        name = base_url.rstrip('/').rsplit(':', 1)[-1]
        write_json(self.run_dir / ('observer_%s.json' % name), self.identity)
        original = self.engine._run
        def recorded(prompt, params, kind):
            index = self.request_index
            self.request_index += 1
            from backends.vllm_http import sampling_to_dict
            record = dict(index=index, frame_index=self.frame_index, kind=kind,
                          token_ids=list(prompt.token_ids), expected_ids=list(prompt.expected_ids),
                          answer_span=prompt.answer_span,
                          images=[dict(path=f.path, sha256=f.key) for f in prompt.frames],
                          sampling=sampling_to_dict(params), started_unix=time.time())
            try:
                output = original(prompt, params, kind)
                record.update(request_id=output.request_id,
                              prompt_token_ids=list(output.prompt_token_ids),
                              cached_tokens=output.num_cached_tokens,
                              speculative_decoding=output.speculative_decoding,
                              outputs=[dict(token_ids=list(o.token_ids), finish_reason=o.finish_reason,
                                            stop_reason=o.stop_reason) for o in output.outputs])
                return output
            except Exception as exc:
                record['error'] = repr(exc)
                raise
            finally:
                record['ended_unix'] = time.time()
                write_json(self.directory / 'requests' / ('%05d.json' % index), record)
        self.engine._run = recorded

    def describe(self, clip, directory):
        from streaming_arrival import ServiceClock, ReleasedFrame
        from streaming_vllm import VLLMArrivalSession
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.request_index = 0
        start = time.time()
        summary = dict(started_unix=start, complete=False, method=self.identity['method'])
        calls_start = len(self.engine.calls)
        acquired = self.engine.session_lock.try_acquire()
        if not acquired:
            raise RuntimeError('observer service is already in use')
        deliveries = []
        try:
            # The clip is already available. Each observer call is real work;
            # media PTS order is not replayed with an additional sleep.
            recording = decode_recording(clip, self.directory)
            self.engine.reset_cache(multimodal=True)
            clock = ServiceClock('unpaced')
            session = VLLMArrivalSession(self.engine, self.args, self.config, clock,
                                        task_prompt=self.prompt)
            session.video_id = 'recording'
            for frame in recording['frames']:
                self.frame_index = frame['index']
                trace = dict(frame_index=frame['index'], pts=frame['pts'], started_unix=time.time())
                session.current_trace = trace
                before = len(self.engine.calls)
                arrival = SimpleNamespace(video_id='recording', frame_id=str(frame['index']),
                    path=frame['path'], image_sha256=frame['sha256'], sample_time=frame['pts'],
                    evidence_source_time=frame['pts'], scheduled_arrival_offset=frame['pts'])
                pixels = self.engine.load_frame(frame['path'], frame['sha256'])
                fired = session.step_arrival(ReleasedFrame(arrival, 0.0), pixels, clock.now())
                trace.update(fire=fired, ended_unix=time.time())
                append_json(self.directory / 'frame_trace.jsonl', trace)
                for call in self.engine.calls[before:]:
                    append_json(self.directory / 'calls.jsonl', dict(frame_index=frame['index'], **call))
                if fired:
                    row = dict(frame_index=frame['index'], pts=frame['pts'], text=session.fires[-1].text,
                               delivered_unix=time.time(), operation='append')
                    deliveries.append(row)
                    append_json(self.directory / 'deliveries.jsonl', row)
            text = 'Frame-by-frame captions of the screen recording (timestamps in seconds within the recording):\n'
            text += '\n'.join('[%.3fs] %s' % (d['pts'], d['text']) for d in deliveries)
            if not deliveries:
                text += 'No captions were generated for this recording.'
            summary.update(complete=True, frames=recording['frame_count'], fps=recording['fps'],
                           fires=len(deliveries), text=text)
            return text
        except Exception as exc:
            summary['error'] = repr(exc)
            raise
        finally:
            try:
                self.engine.reset_cache(multimodal=True)
            finally:
                self.engine.session_lock.release()
                calls = self.engine.calls[calls_start:]
                summary.update(ended_unix=time.time(), total_seconds=time.time()-start,
                               request_count=len(calls),
                               request_seconds=sum(c.get('seconds', 0) for c in calls),
                               prompt_tokens=sum(c.get('prompt_tokens', 0) or 0 for c in calls),
                               completion_tokens=sum(c.get('output_tokens', 0) or 0 for c in calls))
                write_json(self.directory / 'summary.json', summary)
                del self.engine.calls[calls_start:]


class LiveStarChat:
    def __init__(self, actor, observer, context):
        self.actor, self.observer, self.context = actor, observer, context
        self.task_dir = None
        self.cache = {}
        self.index = 0

    def chat(self, messages, tools=None, **kwargs):
        task_dir = Path(self.context.task_dir)
        if task_dir != self.task_dir:
            self.task_dir, self.cache, self.index = task_dir, {}, 0
        index = self.index
        self.index += 1
        record = dict(index=index, input=archive_media(messages, task_dir),
                      started_unix=time.time(), replacements=[])
        modified = copy.deepcopy(messages)
        try:
            for mi, message in enumerate(modified):
                if message.get('role') != 'tool' or not isinstance(message.get('content'), list):
                    continue
                for ci, content in enumerate(message['content']):
                    if content.get('type') != 'video_url':
                        continue
                    url = content['video_url']['url']
                    if not url.startswith('data:video/mp4;base64,'):
                        raise ValueError('only official inline MP4 recordings are supported')
                    clip = base64.b64decode(url.split(',', 1)[1], validate=True)
                    digest = hashlib.sha256(clip).hexdigest()
                    tool_id = message.get('tool_call_id')
                    if not tool_id:
                        raise ValueError('watch recording is missing tool_call_id')
                    key = hashlib.sha256((tool_id + ':' + digest).encode()).hexdigest()
                    reused = key in self.cache
                    if not reused:
                        self.cache[key] = self.observer.describe(clip, task_dir / 'observer' / key)
                    text = self.cache[key]
                    message['content'][ci] = {'type': 'text', 'text': text}
                    record['replacements'].append(dict(message_index=mi, content_index=ci,
                        tool_call_id=tool_id, mp4_sha256=digest, observer_key=key,
                        reused=reused, text=text))
            record['actor_input'] = archive_media(modified, task_dir)
            return self.actor.chat(modified, tools=tools, **kwargs)
        except Exception as exc:
            record['error'] = repr(exc)
            raise
        finally:
            record['ended_unix'] = time.time()
            write_json(task_dir / 'adapter_requests' / ('%03d.json' % index), record)


def patch_wait_timeout(env_module):
    """Give an allowed wait action its duration plus the usual command margin."""
    def wait(self, seconds):
        screenshot = self.playwright_thread.send_command(
            {'type': 'wait', 'seconds': seconds}, timeout=float(seconds)+30)
        return base64.b64encode(screenshot).decode('utf-8')
    env_module.VideoAgentEnv.wait = wait
