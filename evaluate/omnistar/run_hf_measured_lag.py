"""Single-claim pilot/full runner. Retires only verified idle predecessor services."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from evaluate.omnistar.hf_measured_lag import write_json
from evaluate.livesports_cc.run_hf_campaign import identity, alive, process_tree, gpu_processes


def env_for(plan, job):
    env=os.environ.copy()
    prefix=str(Path(job['python']).parent.parent)
    env.update(CUDA_VISIBLE_DEVICES=str(job['gpu']), PYTHONPATH=plan['source_root'],
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    env['LD_LIBRARY_PATH']=prefix+'/lib:'+env.get('LD_LIBRARY_PATH','')
    return env


def retire(plan, operations):
    registry_path=Path(plan['previous_service_registry'])
    registry=json.loads(registry_path.read_text())
    services=registry['services']
    if {s['gpu'] for s in services}!={0,1,2,3}:
        raise RuntimeError('unexpected service allocation')
    locks=[]
    observations=[]
    try:
        for service in services:
            if not alive(service):
                raise RuntimeError('service PID/start_ticks changed')
            command=(Path('/proc')/str(service['pid'])/'cmdline').read_bytes().decode().split('\0')[:-1]
            if command!=service['actual_command']:
                raise RuntimeError('service command changed')
            info=json.load(urllib.request.urlopen(service['base_url']+'/v1/livestar/info',timeout=10))
            for key in ('server_instance_id','engine_fingerprint'):
                if info.get(key)!=service[key]:
                    raise RuntimeError('service '+key+' changed')
            lock=open('/tmp/livestar-vllm-%s.lock'%info['server_instance_id'],'a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(lock)
            metrics=urllib.request.urlopen(service['base_url']+'/metrics',timeout=10).read().decode()
            requests=[float(line.rsplit(' ',1)[1]) for line in metrics.splitlines()
                      if line.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
            if len(requests)<2 or any(requests):
                raise RuntimeError('service not idle')
            observations.append(dict(gpu=service['gpu'],pid=service['pid'],
                start_ticks=service['start_ticks'],server_instance_id=info['server_instance_id'],requests=requests))
        tree=process_tree([s['pid'] for s in services])
        if gpu_processes()-{p['pid'] for p in tree}:
            raise RuntimeError('foreign GPU work present')
        write_json(operations/'service_retirement_preflight.json',dict(
            authorization=plan['authorization'],observations=observations,processes=tree,unix=time.time()))
        for p in tree:
            if alive(p): os.kill(p['pid'],signal.SIGTERM)
        deadline=time.monotonic()+45
        while any(alive(p) for p in tree) and time.monotonic()<deadline:
            time.sleep(1)
        if any(alive(p) for p in tree) or gpu_processes():
            raise RuntimeError('retirement incomplete; no SIGKILL or automatic retry')
        state='stopped_for_authorized_hf_measured_lag'
        registry.update(state=state,retired_unix=time.time(),successor_campaign=plan['root'])
        for s in services: s['state']=state
        write_json(registry_path,registry)
        write_json(operations/'retirement_complete.json',dict(unix=time.time(),processes=tree))
    finally:
        for lock in locks: lock.close()


def run(plan,phase):
    operations=Path(plan['operations'])
    claim=operations/(phase+'_controller_claim.json')
    with claim.open('x') as f:
        json.dump(dict(identity(os.getpid()),unix=time.time(),phase=phase),f,indent=2)
    execution=Path(plan['root'])/'execution.json'
    selected=[j for j in plan['jobs'] if j['pilot']==(phase=='pilot')]
    states={j['name']:dict(state='queued') for j in selected}
    active={}
    def save(state,**extra):
        record=dict(state=state,phase=phase,jobs=states,updated_unix=time.time(),**extra)
        write_json(operations/(phase+'_status.json'),record)
        current=json.loads(execution.read_text())
        current.update(state=state,phase=phase,status=str(operations/(phase+'_status.json')),
                       updated_unix=time.time())
        write_json(execution,current)
    try:
        for p,h in plan['source_sha256'].items():
            if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:
                raise RuntimeError('source hash changed: '+p)
        if phase=='pilot':
            save('retirement_preflight')
            if plan.get('retirement_predecessor'):
                previous=Path(plan['retirement_predecessor'])
                old=json.loads((previous/'pilot_status.json').read_text())
                claim=json.loads((previous/'pilot_controller_claim.json').read_text())
                if alive(claim) or gpu_processes() or old['state']!='failed':
                    raise RuntimeError('predecessor not stopped or GPUs busy')
                for state in old['jobs'].values():
                    if state.get('process_identity') and alive(state['process_identity']):
                        raise RuntimeError('predecessor worker still alive')
                proof=previous/'retirement_complete.json'
                if not proof.exists(): raise RuntimeError('missing predecessor retirement proof')
                write_json(operations/'retirement_complete.json',dict(
                    inherited_verified_retirement=str(proof),predecessor_exit_verified=True,
                    no_new_service_operation=True,unix=time.time()))
            else:
                retire(plan,operations)
        else:
            review=json.loads((Path(plan['verification'])/'pilot_review.json').read_text())
            if not review['proceed'] or not (operations/'retirement_complete.json').exists():
                raise RuntimeError('pilot review absent or rejected')
            if gpu_processes(): raise RuntimeError('GPUs are not idle')
        for model in plan['models']:
            jobs=[j for j in selected if j['model']==model['name']]
            save('running_'+model['name'])
            while any(states[j['name']]['state'] in ('queued','running') for j in jobs):
                for gpu in range(4):
                    if gpu in active:
                        job,proc,handle=active[gpu]
                        code=proc.poll()
                        if code is None: continue
                        handle.close(); del active[gpu]
                        states[job['name']].update(state='complete' if code==0 else 'failed',
                            exit_code=code,ended_unix=time.time())
                        if code: raise RuntimeError('worker failed: '+job['name'])
                    queued=[j for j in jobs if j['gpu']==gpu and states[j['name']]['state']=='queued']
                    if not queued: continue
                    job=queued[0]
                    handle=Path(job['log']).open('x')
                    proc=subprocess.Popen(job['command'],cwd=plan['source_root'],env=env_for(plan,job),
                        stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                    active[gpu]=(job,proc,handle)
                    states[job['name']].update(state='running',process_identity=identity(proc.pid),
                                              pid=proc.pid,started_unix=time.time())
                trees=process_tree([p.pid for _,p,_ in active.values()])
                foreign=gpu_processes()-{p['pid'] for p in trees}
                if foreign: raise RuntimeError('foreign GPU work appeared: '+str(foreign))
                telemetry=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm,power.draw','--format=csv,noheader,nounits'],text=True)
                with (operations/(phase+'_telemetry.jsonl')).open('a') as f:
                    f.write(json.dumps(dict(unix=time.time(),gpu=telemetry,loadavg=os.getloadavg()))+'\n')
                save('running_'+model['name'])
                time.sleep(10)
        if phase=='pilot':
            save('pilots_complete_pending_review')
        else:
            save('reporting')
            job=selected[0]
            env=env_for(plan,job)
            env.pop('CUDA_VISIBLE_DEVICES',None)
            with (operations/'report.log').open('x') as handle:
                subprocess.run([plan['report_python'],'-m','evaluate.omnistar.report_hf_measured_lag',
                    '--plan',plan['plan_path']],cwd=plan['source_root'],env=env,
                    stdout=handle,stderr=subprocess.STDOUT,check=True)
            save('complete')
    except BaseException as exc:
        for job,proc,handle in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                states[job['name']]['state']='stopped_after_campaign_error'
        save('failed',error=repr(exc))
        raise
    finally:
        for _,_,handle in active.values(): handle.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True)
    p.add_argument('--phase',choices=['pilot','full'],required=True)
    args=p.parse_args()
    run(json.loads(Path(args.plan).read_text()),args.phase)


if __name__=='__main__': main()
