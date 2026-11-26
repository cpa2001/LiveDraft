"""CPU-only report of paced HF endpoints; no judge, inference or extrapolation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from evaluate.omnistar.hf_measured_lag import trace_errors, write_json
from evaluate.common.eval_infer_result import _load_ground_truth_segments
from evaluate.vllm_eval.score_revise import score_records


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def quantile(values, q):
    values = sorted(values)
    pos = (len(values)-1)*q
    lo = int(pos)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo])*(pos-lo)


def report(plan):
    source_checks=[dict(path=p,matches=hashlib.sha256(Path(p).read_bytes()).hexdigest()==h)
                   for p,h in plan['source_sha256'].items()]
    if not all(c['matches'] for c in source_checks):
        raise RuntimeError('frozen source hash changed')
    out = Path(plan['root'])/'reports'
    out.mkdir(exist_ok=False)
    segments = _load_ground_truth_segments(plan['gt'])
    points, per_video, evidence = [], [], []
    for model in plan['models']:
        for endpoint in model['endpoints']:
            predictions, stats, traces, parity = [], [], [], []
            jobs = [j for j in plan['jobs'] if j['model']==model['name'] and
                    j['alpha']==endpoint['alpha'] and not j['pilot']]
            for job in jobs:
                path = Path(job['out'])
                if not (path/'DONE.json').is_file():
                    raise RuntimeError('unfinished job: '+job['name'])
                for name, target in [('online_eval_result.jsonl', predictions),
                    ('session_stats.jsonl', stats), ('frame_trace.jsonl', traces),
                    ('parity.jsonl', parity)]:
                    f = path/name
                    target.extend(rows(f))
                    evidence.append(dict(path=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
            ids = [r['video_id'] for r in predictions]
            if len(ids)!=200 or len(set(ids))!=200 or set(ids)!=set(plan['video_ids']):
                raise RuntimeError('video-set mismatch')
            if len(traces)!=4418 or sum(s['frames'] for s in stats)!=4418:
                raise RuntimeError('frame count mismatch')
            by_video = {vid:[] for vid in ids}
            for row in traces:
                by_video[row['video_id']].append(row)
            for vid, records in by_video.items():
                err = trace_errors(records)
                if err:
                    raise RuntimeError('; '.join(err))
                if len(records)!=plan['frame_counts'][vid]:
                    raise RuntimeError('per-video frames mismatch')
            source_metrics = score_records(predictions, segments)
            historical = rows(endpoint['historical_predictions'])
            historical_metrics = score_records(historical, segments)
            if abs(historical_metrics['summary']['TimCover']-endpoint['historical_cover'])>1e-10:
                raise RuntimeError('historical coverage failed independent recalculation')
            historical_by_id = {r['video_id']:r for r in historical}
            all_lags = [r['delivery_time']-r['scheduled_arrival'] for r in traces if r['fire']]
            all_ready = [r['whole_caption_ready']-r['scheduled_arrival'] for r in traces if r['fire']]
            exact = sum(p['fires']==historical_by_id[p['video_id']]['fires'] for p in predictions)
            seconds = sum(s['executor_service_seconds'] for s in stats)
            old_boundary = sum(s['historical_boundary_seconds'] for s in stats)
            point = dict(model=model['name'], alpha=endpoint['alpha'], videos=200, frames=4418,
                **source_metrics['summary'], historical_cover=endpoint['historical_cover'],
                historical_fps=endpoint['historical_fps'],
                fps_active_with_io=4418/seconds, fps_historical_boundary=4418/old_boundary,
                lag_video_mean=statistics.mean(s['mean_delivery_lag'] for s in stats),
                lag_fire_mean=statistics.mean(all_lags), ready_fire_mean=statistics.mean(all_ready),
                lag_p50=quantile(all_lags,.5), lag_p95=quantile(all_lags,.95),
                lag_p99=quantile(all_lags,.99), lag_max=max(all_lags),
                max_backlog=max(max(r['backlog_at_start'],r['backlog_after_foreground']) for r in traces),
                historical_exact_videos=exact, fire_count=len(all_lags))
            points.append(point)
            sm = {s['video_id']:s for s in stats}
            for item in source_metrics['per_video']:
                per_video.append(dict(model=model['name'],alpha=endpoint['alpha'],**item,
                    lag_video_mean=sm[item['video_id']]['mean_delivery_lag'],
                    active_seconds=sm[item['video_id']]['executor_service_seconds']))
    aligned=[]
    keys=['lag_video_mean','lag_fire_mean','ready_fire_mean','fps_active_with_io',
          'fps_historical_boundary','TimRedun']
    for model in plan['models']:
        lo, hi=sorted([p for p in points if p['model']==model['name']],key=lambda p:p['TimCover'])
        result=dict(model=model['name'],target_cover=.82,lo_alpha=lo['alpha'],hi_alpha=hi['alpha'],
                    lo_cover=lo['TimCover'],hi_cover=hi['TimCover'])
        if not lo['TimCover']<=.82<=hi['TimCover'] or lo['TimCover']==hi['TimCover']:
            result.update(status='target_not_bracketed',reason='no extrapolation or extra point authorized')
        else:
            w=(.82-lo['TimCover'])/(hi['TimCover']-lo['TimCover'])
            result.update(status='interpolated',hi_weight=w,
                **{k:lo[k]*(1-w)+hi[k]*w for k in keys})
        aligned.append(result)
    write_json(out/'summary.json',dict(points=points,at_082=aligned,
        protocol='measured paced FIFO; lag=delivery_time-scheduled_arrival; birth included',
        lag_aggregation='video mean and fire mean both reported; collaborator aggregation not yet verified',
        limitations=['single timing run','HF/current offline parity is a pilot check',
                     'historical text differences disclosed; no quality rejudging',
                     'no claim of matching unpublished collaborator lag protocol']))
    for name, data in [('endpoints.csv',points),('per_video.csv',per_video)]:
        with (out/name).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    verification=Path(plan['verification'])
    write_json(verification/'final.json',dict(videos=1200,frames=26508,points=6,
        source_checks=source_checks,evidence=evidence))
    text=['LiveStarPro HF measured lag (single real-time measurement)','',
        '200 videos/point; 1 fps FIFO, no dropped frames, vision encoding after arrival. Lag includes frame 0 and is averaged per video; fire-level mean is also listed.',
        'Qwen uses fixed thresholds alpha=1.3143 / 1.276.','',
        '| Model | alpha | TimCover | Video-mean lag/s | Fire-mean lag/s | p95/s | Active FPS (incl. IO) | Exact history match/200 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for p in points:
        text.append('| {model} | {alpha:.6f} | {TimCover:.6f} | {lag_video_mean:.4f} | {lag_fire_mean:.4f} | {lag_p95:.4f} | {fps_active_with_io:.4f} | {historical_exact_videos} |'.format(**p))
    text+=['','TimCover=0.82:','']
    for r in aligned:
        if r['status']=='interpolated':
            text.append('- {model}: video-mean lag={lag_video_mean:.4f}s; fire-mean lag={lag_fire_mean:.4f}s; upper weight={hi_weight:.9f}.'.format(**r))
        else:
            text.append('- {model}: measured coverage {lo_cover:.6f}-{hi_cover:.6f} does not bracket 0.82; not extrapolated.'.format(**r))
    text+=['','Measured wall timestamps are reported directly above.',
           'FPS excludes frame waiting; see summary.json for timing boundaries. IO and system variance may affect FPS.']
    (out/'RESULTS.md').write_text('\n'.join(text)+'\n')
    return dict(report=str(out/'RESULTS.md'),at_082=aligned)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',required=True)
    args=parser.parse_args()
    print(json.dumps(report(json.loads(Path(args.plan).read_text())),ensure_ascii=False))


if __name__=='__main__':
    main()
