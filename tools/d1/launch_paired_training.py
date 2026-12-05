#!/usr/bin/env python3
"""Explicit --start launches the reviewed B1/R1 pair in the background (80 epochs each)."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path('/home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1')
EXCLUDED_UUID = 'GPU-81cd79f7-4a8d-2a51-bbf8-49601d367c86'
TERMINAL = {'complete','failed'}
sys.dont_write_bytecode = True


def read(file): return json.loads(Path(file).read_text(encoding='utf-8'))


def write_new(file, data):
    with Path(file).open('x',encoding='utf-8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2);stream.write('\n')


def file_sha(file):
    value=hashlib.sha256()
    with Path(file).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def update(launch, **values):
    file=launch/'status.json';state=read(file) if file.is_file() else {}
    state.update(values);state['updated_at_utc']=datetime.now(timezone.utc).isoformat()
    tmp=launch/('status_'+uuid.uuid4().hex+'.json');write_new(tmp,state);os.replace(str(tmp),str(file))


def common_module(root):
    spec=importlib.util.spec_from_file_location('d1_launch_guard_'+uuid.uuid4().hex,root/'d1/common.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def preflight(root):
    common=common_module(root);common.base_guard();common.model_guard()
    code=common.code_state()
    if code['branch']!='exp/mitb1-namlab-region-20261205' or code['status']:
        raise ValueError('Use the reviewed branch with a clean committed worktree')
    if (root/'runs/d1/.active.lock').exists():raise RuntimeError('Another D1 operation holds the project lock')
    verification=read(root/'records/d1/review_20261205/verification.json')
    if verification['state']!='real_B1_R1_batch4_verified' or verification['implementation_sha256']!=common.implementation_digest():
        raise ValueError('Current implementation differs from the verified real checks')
    checks={}
    for group,row in verification['server_runs'].items():
        folder=root/'runs/d1'/row['directory']
        for name,expected in row['report_sha256'].items():
            if file_sha(folder/name)!=expected:raise ValueError('Reviewed '+group+' report changed: '+name)
        result=read(folder/'check.json');state=read(folder/'resolved.json')
        if result['state']!='passed' or result['optimizer_updates']!=0 or not result['learnable_parameters_unchanged']:
            raise ValueError('Reviewed '+group+' check did not pass')
        if common.config(root/('configs/d1/'+('control' if group=='B1' else 'region')+'.json'))!=state['config']:
            raise ValueError('Training configuration differs from the passed check')
        env=root/'environments/d1_mitb1_py38'
        if file_sha(env/'snapshot_manifest.json')!=state['environment_snapshot_sha256']:
            raise ValueError('Independent environment snapshot differs')
        if file_sha(state['config']['pretrained'])!=state['pretrained_sha256']:
            raise ValueError('ImageNet initialization differs')
        checks[group]=str(folder/'check.json')
    python=root/'environments/d1_mitb1_py38/bin/python'
    if not python.is_file():raise FileNotFoundError('Private training interpreter is absent')
    if shutil.disk_usage(str(root)).free<45*1024**3:
        raise RuntimeError('At least 45 GiB free is required for both checkpoint sequences and reserve')
    return {'code':code,'checks':checks,'python':str(python),'implementation_sha256':verification['implementation_sha256'],
            'launcher_sha256':file_sha(Path(__file__))}


def idle_gpus():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    busy={line.split(',')[0].strip() for line in apps.splitlines() if line.strip()};result={}
    for line in rows.splitlines():
        v=[x.strip() for x in line.split(',')]
        if len(v)!=5:continue
        try:index,free,util=int(v[0]),int(v[3]),int(v[4])
        except ValueError:continue
        if index!=2 and v[1]!=EXCLUDED_UUID and v[1] not in busy and 'RTX 3090' in v[2] and free>=22528 and util==0:
            result[v[1]]={'index':index,'uuid':v[1],'name':v[2],'free_mib':free}
    return result


def select_gpu(explicit, excluded, launch, group, attempt):
    snapshots=[]
    for number in range(3):
        snapshots.append(idle_gpus())
        if number<2:time.sleep(2)
    stable=set(snapshots[0]).intersection(*[set(s) for s in snapshots[1:]])-excluded
    if explicit:stable&={explicit}
    write_new(launch/('%s_gpu_attempt_%d.json'%(group,attempt)),snapshots)
    if not stable:raise RuntimeError('No permitted RTX 3090 is idle with 22 GiB free in all three samples')
    preference=[1,3,4,5,0,6,7]
    return min((snapshots[-1][s] for s in stable),key=lambda r:preference.index(r['index']) if r['index'] in preference else 100+r['index'])


def train_command(prepared, group, pair_report=None):
    command=[prepared['python'],'-I','-B','-u','run_d1.py','--config','configs/d1/'+('control' if group=='B1' else 'region')+'.json',
             '--mode','train','--check-report',prepared['checks'][group]]
    if group=='R1':
        if pair_report is None:raise ValueError('R1 requires the completed B1 train report')
        command+=['--pair-report',str(pair_report)]
    return command


def run_group(root, launch, prepared, group, explicit_gpu, pair_report=None):
    parent=root/'runs/d1';excluded=set()
    for attempt in range(1,4):
        gpu=select_gpu(explicit_gpu,excluded,launch,group,attempt)
        update(launch,state='running',stage=group,gpu=gpu,attempt=attempt,last_epoch=None)
        before=set(parent.glob('train_'+group+'_*'));env=os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'],PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(launch/'cache/matplotlib'),
                   NUMBA_CACHE_DIR=str(launch/'cache/numba'),XDG_CACHE_HOME=str(launch/'cache'))
        command=train_command(prepared,group,pair_report);selected_run=None
        with (launch/('%s_attempt_%d.log'%(group,attempt))).open('x',encoding='utf-8') as stream:
            process=subprocess.Popen(command,cwd=str(root),env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,universal_newlines=True,bufsize=1)
            update(launch,child_pid=process.pid)
            for line in process.stdout:
                print(line,end='',flush=True);stream.write(line);stream.flush()
                if line.startswith('RESULT_DIRECTORY:'):
                    selected_run=Path(line.split(':',1)[1].strip()).resolve()
                try:
                    row=json.loads(line)
                    if isinstance(row,dict) and 'epoch' in row:update(launch,last_epoch=row)
                except (ValueError,TypeError):pass
            status=process.wait()
        created=set(parent.glob('train_'+group+'_*'))-before
        if status==0:
            if selected_run is None or selected_run not in {p.resolve() for p in created} or selected_run.parent!=parent.resolve():
                raise ValueError('Cannot uniquely identify the completed '+group+' run')
            completed=read(selected_run/'train_complete.json')
            if completed.get('state')!='complete' or len(completed.get('data_trace_sha256',[]))!=80 or completed.get('optimizer_updates')!=28000:
                raise ValueError(group+' did not complete the frozen 80-epoch schedule')
            checkpoint=selected_run/'checkpoints/80-ckpt.pth'
            if file_sha(checkpoint)!=completed['checkpoint_sha256']:raise ValueError(group+' checkpoint changed')
            update(launch,**{group:{'run':str(selected_run),'checkpoint_sha256':completed['checkpoint_sha256'],'state':'complete'}})
            return selected_run,completed
        failures=[read(p/'failure.json') for p in created if (p/'failure.json').is_file()]
        busy_only=(len(created)==1 and len(failures)==1 and failures[0].get('error')=='Requested GPU is busy or has less than 22 GiB free'
                   and not any((p/'resolved.json').exists() for p in created))
        if not busy_only or explicit_gpu or attempt==3:
            raise RuntimeError(group+' stopped; partial outputs retained, no automatic resume or overwrite')
        excluded.add(gpu['uuid']);print('GPU became busy before training; selecting another permitted idle GPU.',flush=True)


def release_lock(lock, launch):
    if lock.is_file() and read(lock).get('launch')==str(launch):lock.unlink()


def worker(root, launch):
    lock=root/'runs/d1/.paired_training.lock'
    if not lock.is_file() or read(lock).get('launch')!=str(launch):raise RuntimeError('Launch ownership mismatch')
    update(launch,state='running',stage='preflight',worker_pid=os.getpid())
    try:
        prepared=preflight(root);write_new(launch/'resolved_launcher.json',prepared)
        request=read(launch/'request.json');gpu=request['gpu']
        b1,bresult=run_group(root,launch,prepared,'B1',gpu)
        r1,rresult=run_group(root,launch,prepared,'R1',gpu,b1/'train_complete.json')
        if bresult['data_trace_sha256']!=rresult['data_trace_sha256']:
            raise ValueError('B1/R1 data or augmentation traces differ')
        write_new(launch/'pair_complete.json',{'state':'complete','B1':str(b1),'R1':str(r1),'same_data_trace':True,
                  'B1_checkpoint_sha256':bresult['checkpoint_sha256'],'R1_checkpoint_sha256':rresult['checkpoint_sha256'],
                  'code':prepared['code'],'launcher_sha256':prepared['launcher_sha256']})
        update(launch,state='complete',stage='both_80_epochs_complete',child_pid=None)
    except Exception as exc:
        update(launch,state='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:release_lock(lock,launch)


def start(root, gpu):
    prepared=preflight(root);parent=root/'runs/d1';parent.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    launch=parent/('paired_train_'+stamp);launch.mkdir(exist_ok=False)
    lock=parent/'.paired_training.lock'
    try:write_new(lock,{'launch':str(launch)})
    except FileExistsError:raise RuntimeError('A pair launch lock already exists; inspect --status before another launch')
    try:
        write_new(launch/'request.json',{'mode':'explicit_start_B1_then_R1','epochs_per_group':80,'gpu':gpu,
                                       'requested_code':prepared['code'],'launcher_sha256':prepared['launcher_sha256']})
        update(launch,state='starting',stage='awaiting_worker')
        with (launch/'worker.log').open('x',encoding='utf-8') as stream:
            process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(launch)],
                        cwd=str(root),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                        start_new_session=True,close_fds=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        write_new(launch/'worker_process.json',{'pid':process.pid})
    except Exception:
        release_lock(lock,launch);raise
    print('BACKGROUND_PAIR_LAUNCH:',launch,flush=True)
    print('WORKER_PID:',process.pid,flush=True)
    print('B1 THEN R1: 80 epochs each. --status shows progress. No old run is reused.',flush=True)
    return launch


def show_status(root):
    parent=root/'runs/d1';candidates=[]
    lock=parent/'.paired_training.lock'
    if lock.is_file():candidates.append(Path(read(lock)['launch']))
    candidates+=sorted(parent.glob('paired_train_*'),reverse=True)
    candidates=[p for p in candidates if p.parent==parent and (p/'status.json').is_file()]
    if not candidates:print('NO_PAIRED_TRAINING_LAUNCH');return
    launch=candidates[0];state=read(launch/'status.json')
    state['launch_directory']=str(launch)
    if (launch/'worker_process.json').is_file():
        pid=read(launch/'worker_process.json')['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
        try: raw=cmd.read_bytes()
        except OSError: raw=b''
        state['worker_alive']=b'--worker' in raw and str(launch).encode() in raw
    print(json.dumps(state,ensure_ascii=False,indent=2))
    file=launch/'worker.log'
    if file.is_file():
        with file.open('rb') as stream:stream.seek(max(0,file.stat().st_size-5000));tail=stream.read().decode('utf-8',errors='replace')
        print('LATEST_WORKER_LOG:');print(tail)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group();modes.add_argument('--start',action='store_true');modes.add_argument('--status',action='store_true');modes.add_argument('--plan',action='store_true')
    parser.add_argument('--gpu',help='optional authorized full GPU UUID; otherwise use an eligible idle RTX3090')
    parser.add_argument('--worker',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.gpu and (not args.gpu.startswith('GPU-') or ',' in args.gpu):parser.error('--gpu requires one full GPU UUID')
    if args.worker:
        launch=Path(args.worker).resolve();parent=(ROOT/'runs/d1').resolve()
        if launch.parent!=parent or not launch.name.startswith('paired_train_'):raise ValueError('Unexpected worker directory')
        worker(ROOT,launch)
    elif args.start:
        if sys.platform!='linux':raise RuntimeError('Start on the authorized Linux server')
        start(ROOT,args.gpu)
    elif args.status:show_status(ROOT)
    else:
        print('PLAN_ONLY: B1 then R1, 80 epochs each; ImageNet initialization; existing private environment and passed checks.')
        print('Idle RTX3090 only; physical GPU2 and the historical excluded UUID are rejected; >=22 GiB free.')
        print('Only --start launches long training. --status reads its progress. No evaluation or checkpoint selection is performed here.')


if __name__=='__main__':main()
