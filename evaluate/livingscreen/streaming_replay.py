"""Fixed recorded pixels, same prefix sequence; only producer scheduling differs.

No browser/action execution and no benchmark score. Uses a frozen old official
request as fixture; MP4-decoded frames here are not online PNG-equivalent.
"""
import argparse
import base64
import hashlib
import importlib.util
import json
from pathlib import Path

from .recorded import recorded_path
import sys
import time

from .action_model import ActionBackend, frame_prefix_messages, recording_in_messages
from .livestar_model import decode_recording
from .native_model import write_json
from .streaming_actor import WatchSession
from .streaming_audit import restore
from .sampling import SAMPLING_PROTOCOL, greedy_sampling, nonthinking_protocol
from .streaming_report import service_provenance


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--fixture',type=Path,required=True)
    ap.add_argument('--livingscreen',type=Path,required=True)
    ap.add_argument('--model-path',type=Path,required=True)
    ap.add_argument('--base-url',required=True)
    ap.add_argument('--model',default='qwen35-livingscreen-actor')
    ap.add_argument('--method',choices=('actor_A','actor_lookup'),default='actor_A')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.fixture = recorded_path(args.fixture)
    provenance=service_provenance([args.base_url])
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(args.livingscreen.resolve()))
    from main_threaded import validate_tool_args
    from agent import TOOLS
    from transformers import AutoTokenizer
    fixture=json.loads(args.fixture.read_text())
    messages=restore(fixture.get('input',fixture.get('request',{}).get('messages')))
    location=recording_in_messages(messages)
    raw=base64.b64decode(location[2].split(',',1)[1])
    recording=decode_recording(raw,out/'fixture_frames')
    frames=[]
    for f in recording['frames']:
        encoded=base64.b64encode(Path(f['path']).read_bytes()).decode()
        frames.append(dict(f,data_url='data:image/png;base64,'+encoded,encoded=encoded))
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    arms=[]
    for name in ('serial','overlap'):
        directory=out/name/'tasks/fixed/actor_steps/000'; directory.mkdir(parents=True)
        import requests
        http=requests.Session(); http.trust_env=False
        info=http.get(args.base_url+'/livestar/info',timeout=30); info.raise_for_status()
        write_json(out/(name+'_endpoint.json'),info.json())
        cleared=http.post(args.base_url+'/livestar/cache/clear',json=dict(
            schema_version=info.json()['schema_version'],request_id='streaming-replay-'+name,
            reason='dedicated fixed-input schedule control boundary',multimodal=True),timeout=120)
        cleared.raise_for_status()
        if not cleared.json()['success']: raise RuntimeError('cache clear failed')
        write_json(out/(name+'_cache_clear.json'),cleared.json())
        backend=ActionBackend(args.base_url,args.model,tokenizer)
        prefix=lambda encoded:frame_prefix_messages(messages,location,frames[:len(encoded)])
        started=time.time()
        session=WatchSession(backend,prefix,TOOLS,validate_tool_args,directory,args.method,early=False,expected_frames=len(frames))
        staged=[]
        for i,f in enumerate(frames):
            if i:
                time.sleep(max(0,frames[i]['pts']-frames[i-1]['pts']))
            if name=='overlap': session.publish(f['encoded'],time.time())
            else: staged.append(f['encoded'])
        capture_end=time.time()
        for encoded in staged: session.publish(encoded,time.time())
        session.finish_capture(); session.thread.join(); session.save()
        if session.error: raise session.error
        records=backend.records
        result=dict(schedule=name,elapsed_seconds=time.time()-started,frames=len(frames),
                    requests=len(records),kinds=[r['kind'] for r in records],
                    generations=sum(r['kind']=='generate' for r in records),
                    generation_token_ids=[r['response'].get('choices',[{}])[0].get('token_ids') for r in records if r['kind']=='generate'],
                    generated_functions=[r['response']['choices'][0]['message'].get('tool_calls') for r in records if r['kind']=='generate'],
                    overlap_seconds=sum(max(0,min(r['ended_unix'],capture_end)-max(r['request_started_unix'],started)) for r in records),
                    internal_request_seconds=sum(r['request_seconds'] for r in records))
        write_json(out/(name+'.json'),result); arms.append(result)
    # Tool-call IDs differ by transport; compare generated tokens and names/args.
    def functions(arm):
        return [[c['function'] for c in (batch or [])] for batch in arm['generated_functions']]
    a,b=arms
    equivalence=dict(request_kinds_equal=a['kinds']==b['kinds'],
                     generated_tokens_equal=a['generation_token_ids']==b['generation_token_ids'],
                     tokens_present=all(x for arm in arms for x in arm['generation_token_ids']),
                     tool_functions_equal=functions(a)==functions(b))
    result=dict(arms=arms,comparison=equivalence,source_fixture=str(args.fixture.resolve()),
                service_provenance=provenance,
                sampling_protocol=SAMPLING_PROTOCOL, sampling=greedy_sampling(), **nonthinking_protocol(),
                fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                scope='fixed MP4-decoded frame replay, early commit disabled; no online benchmark score')
    write_json(out/'comparison.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__': main()
