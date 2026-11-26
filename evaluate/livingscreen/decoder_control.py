"""Frozen per-request decoding controls, separate from the online actor/gate.

Select 24 ordinary generations by prompt-length quantiles, every streaming
watch generation, and every score from an audited baseline run. No task grades
are consulted. Restore exact saved pixels and prompts; no tools are executed.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path

from .recorded import recorded_path
import statistics
import time

import requests

from .native_model import write_json
from .streaming_audit import restore
from .streaming_report import service_provenance
from .sampling import (SAMPLING_PROTOCOL, THINKING_PROTOCOL, greedy_sampling, validate_greedy_request,
                       nonthinking_protocol, nonthinking_request, validate_nonthinking_response)


def sha(path):
    return hashlib.sha256(recorded_path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def select(run, out):
    run=recorded_path(run).resolve(); out=Path(out).resolve()
    if out.exists(): raise FileExistsError(out)
    audit=json.loads((run/'streaming_audit.json').read_text())
    assert audit['passed'] and audit['complete']
    ordinary=[]; watch=[]; scores=[]
    for p in sorted(run.glob('tasks/*/actor_steps/*/internal_requests/*.json')):
        r=json.loads(p.read_text()); job=json.loads((p.parent.parent/'job.json').read_text())
        row=dict(path=str(p),sha256=sha(p),kind=r['kind'],job_kind=job['kind'],
                 task_id=p.parents[3].name,prompt_tokens=r['response']['usage']['prompt_tokens'],
                 completion_tokens=r['response']['usage']['completion_tokens'])
        (scores if r['kind']!='generate' else watch if job['kind']=='watch' else ordinary).append(row)
    ordinary.sort(key=lambda r:(r['prompt_tokens'],r['completion_tokens'],r['path']))
    selected=[ordinary[round(i*(len(ordinary)-1)/23)] for i in range(24)]+watch+scores
    for i,r in enumerate(selected): r.update(id='fixture_%03d'%i,worker=i%4)
    manifest=dict(source_run=str(run),source_report_sha256=sha(run/'report.json'),
                  selection='24 prompt-length quantiles of ordinary generation + all watch generations + all scores; no grades',
                  repeats=3,sampling_protocol=SAMPLING_PROTOCOL, **nonthinking_protocol(),
                  modes={'greedy':'all requests: temperature=0, top_p=1, top_k=-1, seed=0'},
                  workers=4,fixtures=selected,created_unix=time.time())
    write_json(out,manifest)
    print(json.dumps(dict(fixtures=len(selected),ordinary=24,watch=len(watch),scores=len(scores))))


def run_arm(manifest_path,out,urls,arm):
    manifest=json.loads(recorded_path(manifest_path).read_text()); rows=manifest['fixtures']
    if (manifest.get('sampling_protocol')!=SAMPLING_PROTOCOL
            or manifest.get('thinking_protocol')!=THINKING_PROTOCOL or set(manifest['modes'])!={'greedy'}):
        raise ValueError('Create a new nonthinking greedy manifest; previous sampling runs are incompatible with the greedy protocol')
    out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    if len(urls)!=4 or len(set(urls))!=4: raise ValueError('four dedicated endpoints required')
    for row in rows:
        if sha(row['path'])!=row['sha256']: raise ValueError('fixture changed: '+row['path'])
    protocol=dict(arm=arm,started_unix=time.time(),manifest=str(Path(manifest_path).resolve()),
                  manifest_sha256=sha(manifest_path),source_sha256=sha(__file__),
                  provenance=service_provenance(urls),urls=urls,
                  timing='HTTP post through JSON decode; media restoration and log writes excluded',
                  sampling_protocol=SAMPLING_PROTOCOL,sampling=greedy_sampling(), **nonthinking_protocol(),
                  cache='one greedy warmup per GPU, then clear prefix/MM; unique per-fixture/mode/repeat salt')
    write_json(out/'protocol.json',protocol)
    def worker(index,url):
        session=requests.Session();session.trust_env=False
        info_response=session.get(url+'/livestar/info',timeout=30);info_response.raise_for_status();info=info_response.json()
        spec=info['model']['speculative_decoding']
        if arm=='ordinary': assert spec['method'] is None
        else: assert spec['method']=='temporal_gpu' and spec['num_speculative_tokens']==4 and spec['temporal_lookup']==[1,4]
        write_json(out/('endpoint_%d.json'%index),info)
        own=[r for r in rows if r['worker']==index]
        def call(row,mode,repeat,warm=False):
            source=json.loads(recorded_path(row['path']).read_text())
            payload=nonthinking_request(restore(source['request']))
            payload.update(greedy_sampling())
            validate_greedy_request(payload)
            canonical=copy.deepcopy(payload);canonical.pop('cache_salt',None)
            payload['cache_salt']='decoder-control-%s-%s-%s-%s-%s'%(out.name,row['id'],mode,repeat,warm)
            started=time.time();clock=time.perf_counter()
            response=session.post(url+'/chat/completions',json=payload,timeout=600)
            data=response.json();elapsed=time.perf_counter()-clock
            record=dict(fixture_id=row['id'],kind=row['kind'],mode=mode,repeat=repeat,worker=index,
                        started_unix=started,ended_unix=time.time(),request_seconds=elapsed,
                        payload_sha256_without_salt=digest(canonical),source_sha256=row['sha256'],
                        endpoint=url,http_status=response.status_code,response=data)
            # Keep hashes of full prompt logprobs, not their large dictionaries.
            if data.get('prompt_logprobs') is not None:
                record['prompt_logprobs_sha256']=digest(data.pop('prompt_logprobs'))
            path=out/('warmup' if warm else 'requests')/('%s_%s_%d.json'%(row['id'],mode,repeat))
            write_json(path,record)
            response.raise_for_status()
            if row['kind']=='generate': validate_nonthinking_response(data)
            if data['choices'][0]['finish_reason']=='length':
                record['length_finish']=True;write_json(path,record)
            return record
        longest=max((r for r in own if r['kind']=='generate'),key=lambda r:r['prompt_tokens'])
        call(longest,'greedy',-1,True)
        clear=session.post(url+'/livestar/cache/clear',json=dict(schema_version=info['schema_version'],
            request_id='decoder-control-'+arm+'-'+str(index),reason='matched control warmup boundary',multimodal=True),timeout=120)
        clear.raise_for_status(); assert clear.json()['success'];write_json(out/('cache_clear_%d.json'%index),clear.json())
        result=[]
        for mode in ('greedy',):
            for repeat in range(manifest['repeats']):
                for row in own:
                    result.append(call(row,mode,repeat))
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records=[r for block in pool.map(lambda pair:worker(*pair),enumerate(urls)) for r in block]
    expected=manifest['repeats']*len(rows)
    assert len(records)==expected
    result=dict(complete=True,requests=len(records),elapsed_seconds=time.time()-protocol['started_unix'],
                source_unchanged=sha(__file__)==protocol['source_sha256'],
                manifest_unchanged=sha(manifest_path)==protocol['manifest_sha256'])
    write_json(out/'verification.json',result);print(json.dumps(result))


def compare(a,b,out):
    def read(root):
        assert json.loads((Path(root)/'verification.json').read_text())['complete']
        return {(r['fixture_id'],r['mode'],r['repeat']):r for p in (Path(root)/'requests').glob('*.json')
                for r in [json.loads(p.read_text())]}
    left,right=read(a),read(b);assert left.keys()==right.keys()
    pairs=[]
    for key,x in sorted(left.items()):
        y=right[key];rx,ry=x['response'],y['response']
        assert x['payload_sha256_without_salt']==y['payload_sha256_without_salt']
        cx,cy=rx['choices'][0],ry['choices'][0]
        mx=(ry.get('metrics') or {}).get('speculative_decoding') or {}
        pairs.append(dict(fixture_id=key[0],mode=key[1],repeat=key[2],kind=x['kind'],
            prompt_ids_equal=rx.get('prompt_token_ids')==ry.get('prompt_token_ids'),
            tokens_equal=cx.get('token_ids')==cy.get('token_ids'),tokens_present=bool(cx.get('token_ids') and cy.get('token_ids')),
            ordinary_seconds=x['request_seconds'],lookup_seconds=y['request_seconds'],
            ordinary_output_tokens=rx['usage']['completion_tokens'],lookup_output_tokens=ry['usage']['completion_tokens'],
            accepted=mx.get('num_accepted_draft_tokens',0),draft_tokens=mx.get('num_draft_tokens',0),
            spec_steps=mx.get('num_spec_steps',0),length_finish=cx['finish_reason']=='length' or cy['finish_reason']=='length'))
    def aggregate(rows):
        x=sum(r['ordinary_seconds'] for r in rows);y=sum(r['lookup_seconds'] for r in rows)
        return dict(n=len(rows),ordinary_seconds=x,lookup_seconds=y,speedup=x/y if y else None,
                    lookup_time_change_percent=(y/x-1)*100 if x else None,
                    identical_outputs=sum(r['tokens_equal'] and r['tokens_present'] for r in rows),
                    identical_prompts=sum(r['prompt_ids_equal'] for r in rows),
                    ordinary_output_tokens=sum(r['ordinary_output_tokens'] for r in rows),
                    lookup_output_tokens=sum(r['lookup_output_tokens'] for r in rows),
                    accepted=sum(r['accepted'] for r in rows),draft_tokens=sum(r['draft_tokens'] for r in rows),
                    length_finishes=sum(r['length_finish'] for r in rows))
    summary={}
    for mode in ('protocol','greedy'):
        for kind in ('generate','score'):
            rows=[r for r in pairs if r['mode']==mode and (r['kind']=='generate')==(kind=='generate')]
            if rows:
                summary[mode+'_'+kind]=aggregate(rows)
                summary[mode+'_'+kind+'_identical_outputs']=aggregate([r for r in rows if r['tokens_equal'] and r['tokens_present']])
    write_json(out,dict(summary=summary,pairs=pairs,ordinary=str(Path(a).resolve()),lookup=str(Path(b).resolve())))
    print(json.dumps(summary,indent=2))


def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('select');p.add_argument('--run',required=True);p.add_argument('--out',required=True)
    p=sub.add_parser('run');p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--base-url',nargs='+',required=True);p.add_argument('--arm',choices=('ordinary','lookup'),required=True)
    p=sub.add_parser('compare');p.add_argument('--ordinary',required=True);p.add_argument('--lookup',required=True);p.add_argument('--out',required=True)
    args=ap.parse_args()
    if args.command=='select':select(args.run,args.out)
    elif args.command=='run':run_arm(args.manifest,args.out,args.base_url,args.arm)
    else:compare(args.ordinary,args.lookup,args.out)


if __name__=='__main__':main()
