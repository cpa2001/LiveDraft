"""Paced HF mean baseline with historical Frame-N prompts and measured delivery.

New output directories only. No forced fire replay, retries, judge or services.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

from evaluate import REPO_ROOT
from streaming_arrival import ArrivalFIFO, ServiceClock, load_manifest
from streaming_config import (StreamingProfile, add_streaming_arguments,
                              apply_pro_preset, resolve_backend_args,
                              streaming_config_from_args, validate_config)
from streaming_infer import StreamingSession
from backends import make_backend


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(str(tmp), str(path))


def append_rows(path, rows):
    with Path(path).open('a') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def sync(backend):
    import torch
    torch.cuda.synchronize(backend.model.device)


def tensor_digest(value):
    import torch
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def trace_errors(rows):
    errors = []
    seen = set()
    previous_end = -1.0
    for row in rows:
        key = (row['video_id'], row['frame_id'])
        if key in seen:
            errors.append('duplicate frame: %s' % (key,))
        seen.add(key)
        ordered = [row[k] for k in ('scheduled_arrival', 'actual_release',
                                   'foreground_start', 'foreground_end')]
        if any(b + 1e-7 < a for a, b in zip(ordered, ordered[1:])):
            errors.append('arrival/processing order: %s' % (key,))
        if row['foreground_start'] + 1e-7 < previous_end:
            errors.append('overlapping foreground: %s' % (key,))
        previous_end = row['foreground_end']
        if row['vision_start'] + 1e-7 < row['foreground_start']:
            errors.append('early vision: %s' % (key,))
        if row['fire']:
            ordered = [row[k] for k in ('foreground_start', 'fire_decision',
                       'whole_caption_ready', 'delivery_time', 'foreground_end')]
            if any(b + 1e-7 < a for a, b in zip(ordered, ordered[1:])):
                errors.append('delivery order: %s' % (key,))
        elif any(row.get(k) is not None for k in
                 ('fire_decision', 'whole_caption_ready', 'delivery_time')):
            errors.append('silent frame has delivery: %s' % (key,))
    return errors


class TimedHFSession(StreamingSession):
    """Scheduling/timestamp hooks; preserve historical HF prompt and decisions."""
    def _frame_marker(self, t):
        return 'Frame-%d: <image>\n' % (t + 1)

    def _source_time(self, t):
        # The original 1-fps HF gate/prompt uses structural frame indices.
        return t

    def stamp(self):
        sync(self.backend)
        return self.clock.now()

    def _score_call(self, *args, **kwargs):
        self_check = kwargs.get('self_check', args[2] if len(args) > 2 else False)
        stage = 'rearm' if self_check else 'gate'
        self.current_trace[stage + '_start'] = self.stamp()
        result = super()._score_call(*args, **kwargs)
        self.current_trace[stage + '_done'] = self.stamp()
        return result

    def _generate_call(self, *args, **kwargs):
        self.current_trace['fire_decision'] = self.stamp()
        result = super()._generate_call(*args, **kwargs)
        self.current_trace['whole_caption_ready'] = self.stamp()
        self.current_trace['caption'] = result.caption
        output = getattr(result.model_result, 'output_ids', None)
        if output is not None:
            self.current_trace['generated_ids'] = output.detach().cpu().reshape(-1).tolist()
        return result

    def _record_fire(self, *args, **kwargs):
        super()._record_fire(*args, **kwargs)
        self.current_trace['delivery_time'] = self.stamp()
        self.current_trace['fire_kind'] = self.fires[-1].kind


@contextmanager
def vision_trace(session):
    model = session.model
    original = model.extract_feature
    def measured(pixels):
        session.current_trace['vision_start'] = session.stamp()
        value = original(pixels)
        session.current_trace['vision_end'] = session.stamp()
        return value
    model.extract_feature = measured
    try:
        yield
    finally:
        model.extract_feature = original


def generation_config(args):
    return dict(temperature=0.0, max_new_tokens=args.max_new_tokens,
                top_p=0.1, num_beams=1, repetition_penalty=1.05)


def fire_record(session, arrivals):
    return dict(schema='source_seconds_emissions_v1', video_id=session.video_id,
        fires=[dict(source_seconds=arrivals[int(f.t)].sample_time,
                    caption=f.text, kind=f.kind) for f in session.fires])


def run_offline(backend, args, config, arrivals, prompt):
    # Diagnostic only: retain original eager image/vision execution.
    import streaming_infer
    streaming_infer.FRAME_LABEL_OFFSET = 1
    pixels = backend.load_frames_list([a.path for a in arrivals], '', max_num=1)
    session = StreamingSession(backend.model, backend.tokenizer,
        generation_config(args), pixels, args, config=config, backend=backend,
        task_prompt=prompt)
    session.video_id = arrivals[0].video_id
    sync(backend)
    started = time.perf_counter()
    session.run(len(arrivals))
    sync(backend)
    return fire_record(session, arrivals), time.perf_counter() - started


def run_paced(backend, args, config, arrivals, prompt, manifest_hash, out):
    if hasattr(backend, 'begin_video'):
        backend.begin_video()
    clock = ServiceClock('paced', synchronize=lambda: sync(backend))
    session = TimedHFSession(backend.model, backend.tokenizer,
        generation_config(args), {}, args, config=config, backend=backend,
        arrival_mode=True, task_prompt=prompt)
    session.video_id, session.clock = arrivals[0].video_id, clock
    sync(backend)
    clock.origin = clock._anchor = time.perf_counter()
    clock.account_overhead = True
    fifo = ArrivalFIFO(arrivals, clock)
    rows = []
    try:
        with vision_trace(session):
            for arrival in arrivals:
                released = fifo.pop()
                if released.arrival != arrival:
                    raise RuntimeError('FIFO reordered the frozen input')
                sync(backend)
                started = clock.now()
                row = dict(video_id=session.video_id, frame_id=arrival.frame_id,
                    manifest_hash=manifest_hash, source_seconds=arrival.sample_time,
                    evidence_source_time=arrival.evidence_source_time,
                    scheduled_arrival=arrival.scheduled_arrival_offset,
                    actual_release=released.actual_release, foreground_start=started,
                    backlog_at_start=fifo.backlog(), fire_decision=None,
                    whole_caption_ready=None, delivery_time=None)
                session.current_trace = row
                def foreground():
                    io_started = clock.now()
                    if hasattr(backend, 'load_frame'):
                        pixels = backend.load_frame(arrival.path)
                    else:
                        pixels = backend.load_frames_list([arrival.path], '', max_num=1)[0]
                    row['frame_load_seconds'] = clock.now() - io_started
                    row['preprocess_end'] = session.stamp()
                    return session.step_arrival(released, pixels, started)
                fired, seconds = clock.measure(foreground)
                row.update(foreground_end=session.stamp(), foreground_seconds=seconds,
                    fire=fired, backlog_after_foreground=fifo.backlog(),
                    tokens_per_frame=backend.tokens_per_frame)
                rows.append(row)
                clock.settle()
        drained_at = session.stamp()
        # Include the final fractional source interval in the paced wall clock.
        clock.wait_until((arrivals[-1].source_end - arrivals[0].source_start))
        wall_seconds = session.stamp()
        errors = trace_errors(rows)
        if errors:
            raise RuntimeError('; '.join(errors))
    except BaseException as exc:
        append_rows(out / 'partial_frame_trace.jsonl', rows)
        write_json(out / 'failed_frame.json', dict(getattr(session, 'current_trace', {}),
                                                  error=repr(exc)))
        raise
    finally:
        fifo.close()
    record = fire_record(session, arrivals)
    deliveries = [r for r in rows if r['fire']]
    active = clock.service_seconds
    io_seconds = sum(r['frame_load_seconds'] for r in rows)
    return record, rows, dict(video_id=session.video_id, frames=len(rows),
        fires=len(deliveries), executor_service_seconds=active,
        frame_load_seconds=io_seconds, historical_boundary_seconds=active-io_seconds,
        drain_seconds=drained_at, wall_seconds=wall_seconds,
        nominal_source_seconds=arrivals[-1].source_end-arrivals[0].source_start,
        mean_delivery_lag=sum(r['delivery_time']-r['scheduled_arrival'] for r in deliveries)/len(deliveries),
        mean_caption_ready_lag=sum(r['whole_caption_ready']-r['scheduled_arrival'] for r in deliveries)/len(deliveries),
        backend_config=backend.run_config(), trace_errors=errors)


def build_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', required=True)
    p.add_argument('--frame-manifest', required=True)
    p.add_argument('--video-ids', required=True)
    p.add_argument('--historical-predictions', required=True)
    p.add_argument('--task-prompt-file', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    add_streaming_arguments(p, StreamingProfile.OMNISTAR)
    args = p.parse_args(argv)
    apply_pro_preset(args)
    validate_config(args, parser=p)
    resolve_backend_args(p, args, stage1_base_driver=True)
    if args.gate_k != 0 or args.no_viscache or args.no_tshm or not args.kv:
        p.error('this campaign requires mean gate, visual cache, TSHM and KV')
    return args


def main(argv=None):
    args = build_args(argv)
    videos, manifest_hash = load_manifest(args.frame_manifest)
    ids = Path(args.video_ids).read_text().splitlines()
    if len(ids) != len(set(ids)) or not ids or set(ids)-set(videos):
        raise ValueError('invalid video subset')
    config = streaming_config_from_args(args)
    prompt = Path(args.task_prompt_file).read_text()
    historical = {r['video_id']: r for r in (json.loads(s) for s in
                  Path(args.historical_predictions).read_text().splitlines())}
    if set(ids)-set(historical):
        raise ValueError('missing historical counterpart')
    for vid in ids:
        for i, a in enumerate(videos[vid]):
            if a.input_fps != 1 or a.playback_rate != 1 or abs(a.sample_time-i)>1e-8:
                raise ValueError('historical frame-index / source-time mismatch')
    description = dict(args=vars(args), config=asdict(config), manifest_hash=manifest_hash,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        historical_predictions_sha256=hashlib.sha256(Path(args.historical_predictions).read_bytes()).hexdigest(),
        videos=ids, frames=sum(len(videos[i]) for i in ids),
        protocol='hf_paced_fifo_historical_prompt_cuda_boundaries_v1')
    if args.dry_run:
        print(json.dumps(description, ensure_ascii=False))
        return
    import torch
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_config.json', description)
    write_json(out/'claim.json', dict(pid=os.getpid(), started_unix=time.time()))
    torch.manual_seed(0)
    backend = make_backend(args.backend, args.model_path, device='cuda',
        max_pixels=args.max_pixels, tokens_per_frame=args.tokens_per_frame)
    write_json(out/'runtime.json', dict(torch=torch.__version__,
        transformers=__import__('transformers').__version__,
        gpu=torch.cuda.get_device_name(), model_path=args.model_path))
    with torch.no_grad():
        warmup, seconds = run_offline(backend, args, config, videos[ids[0]][:2], prompt)
        write_json(out/'warmup.json', dict(prediction=warmup, seconds=seconds,
                                          excluded_from_measurement=True))
        for index, vid in enumerate(ids):
            offline = None
            if args.pilot:
                offline, offline_seconds = run_offline(backend, args, config, videos[vid], prompt)
            original_extract = backend.model.extract_feature
            captured = []
            if args.pilot:
                # This clone is diagnostic overhead, never enabled in full runs.
                def capture_visual(pixels):
                    value = original_extract(pixels)
                    captured.append((value.detach().clone(), tensor_digest(pixels)))
                    return value
                backend.model.extract_feature = capture_visual
            try:
                record, rows, summary = run_paced(backend, args, config, videos[vid], prompt,
                                                 manifest_hash, out)
            finally:
                backend.model.extract_feature = original_extract
            fixed = None
            if args.pilot:
                next_feature = iter(captured)
                def fixed_visual(pixels):
                    feature, expected_pixels = next(next_feature)
                    if tensor_digest(pixels) != expected_pixels:
                        raise RuntimeError('offline/paced preprocessing differs')
                    return feature.clone()
                backend.model.extract_feature = fixed_visual
                try:
                    fixed, _ = run_offline(backend, args, config, videos[vid], prompt)
                finally:
                    backend.model.extract_feature = original_extract
                append_rows(out/'fixed_visual_offline_predictions.jsonl', [fixed])
                summary['not_formal_lag'] = True
            comparison = dict(video_id=vid, historical_exact=record['fires']==historical[vid]['fires'],
                current_offline_exact=None if offline is None else record['fires']==offline['fires'],
                fixed_visual_exact=None if fixed is None else record['fires']==fixed['fires'])
            if offline is not None:
                append_rows(out/'offline_predictions.jsonl', [offline])
            append_rows(out/'frame_trace.jsonl', rows)
            append_rows(out/'delivered_wall.jsonl', [r for r in rows if r['fire']])
            append_rows(out/'online_eval_result.jsonl', [record])
            append_rows(out/'session_stats.jsonl', [summary])
            append_rows(out/'parity.jsonl', [comparison])
            write_json(out/'progress.json', dict(completed=index+1, total=len(ids),
                                                 last_video=vid, updated_unix=time.time()))
            print(json.dumps(dict(comparison, completed=index+1, total=len(ids),
                                  lag=summary['mean_delivery_lag'])), flush=True)
            if args.pilot and not comparison['fixed_visual_exact']:
                raise RuntimeError('fixed-visual paced/offline pilot diverged; full run not allowed')
    write_json(out/'DONE.json', dict(videos=len(ids), frames=description['frames'],
                                   completed_unix=time.time()))


if __name__ == '__main__':
    main()
