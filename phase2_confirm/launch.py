"""Confirmation queue: reviewed training protocol, only completely idle GPUs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from common import HERE, DEFAULT_PROJECT, DEFAULT_MIT, MIT_SHA256, TRANS_SHA256, digest, load_reference, jobs, config_for, scoring_provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default=str(DEFAULT_PROJECT))
    parser.add_argument('--mit-weights',default=str(DEFAULT_MIT))
    parser.add_argument('--stage',choices=['baseline','repeats','all'],default='baseline')
    parser.add_argument('--suite',default=str(HERE/'runs/confirmation_20261216'))
    parser.add_argument('--gpus',nargs='+',type=int,choices=range(8),default=list(range(8)))
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if os.name!='posix':parser.error('This queue runs on the Ubuntu server')
    if len(args.gpus)!=len(set(args.gpus)):parser.error('Duplicate physical GPU indices')
    project=Path(args.project).resolve()
    reference_path,reference=load_reference(project)
    mit=Path(args.mit_weights).resolve()
    if not mit.is_file() or digest(mit)!=MIT_SHA256:
        parser.error('Expected reviewed MiT ImageNet checkpoint SHA256 '+MIT_SHA256+' at '+str(mit))
    requested=jobs(args.stage)
    if any(name=='transnext_micro' for name,_ in requested):
        path=project/'assets/weights/transnext_micro.pth'
        if not path.is_file() or digest(path)!=TRANS_SHA256:
            parser.error('TransNeXt ImageNet checkpoint differs')
    sys.path.insert(0,str(project))
    from gpu import require_idle
    import fcntl
    suite=Path(args.suite).resolve()
    suite.mkdir(parents=True,exist_ok=True)
    if args.stage=='repeats':
        control=suite/'seed10/mit_b1/complete.json'
        if not control.is_file() or json.loads(control.read_text()).get('epoch')!=80:
            parser.error('Complete the same-setting MiT seed10 control before repeats')
    with (suite/'phase1_anchor.json').open('w') as stream:
        json.dump({'transnext_seed10':str(reference_path.parent),
                   'reference_sha256':digest(reference_path),
                   'note':'Existing reviewed TransNeXt seed10 is the anchor; no duplicate seed10 training.'},stream,indent=2)
    with open('/tmp/sbanet-five-gpu6.lock','a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('Another SBA experiment queue is running')
        for name,seed in requested:
            out=suite/('seed'+str(seed))/name
            out.mkdir(parents=True,exist_ok=True)
            config=config_for(reference_path,reference,project,mit,name,seed)
            config_path=out/'config.json'
            if config_path.exists() and json.loads(config_path.read_text())!=config:
                sys.exit('Existing confirmation configuration differs: '+str(out))
            config_path.write_text(json.dumps(config,indent=2),encoding='utf8')
            done=out/'complete.json'
            if done.exists() and not args.check_only:
                if not args.resume:sys.exit('Completed run exists; use --resume: '+str(out))
                completed=json.loads(done.read_text())
                if completed.get('epoch')!=80 or completed.get('checkpoint_sha256')!=digest(out/'80-ckpt.pth'):
                    sys.exit('Completed confirmation checkpoint differs: '+str(out))
                if scoring_provenance()!=config['scoring_environment']:
                    sys.exit('Scoring environment changed')
                subprocess.run([sys.executable,str(project/'score.py'),str(out)],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
                print('Completed, skipping',name,seed,flush=True)
                continue
            card=require_idle(wait=args.wait,allowed_indices=args.gpus,share_gpu7=False)
            env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=card['uuid'],
                     SBANET_ALLOWED_GPU_IDS=','.join(str(i) for i in args.gpus),SBANET_SHARE_GPU7='0',
                     PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            cmd=[sys.executable,'-u',str(HERE/'worker.py'),'--model',name,'--config',str(config_path),
                 '--output',str(out)]
            if args.check_only:cmd.append('--check-only')
            if args.resume:cmd.append('--resume')
            with (out/'launches.jsonl').open('a') as stream:
                stream.write(json.dumps({'command':cmd,'gpu':card,'seed':seed})+'\n')
            log_path=out/('check.log' if args.check_only else 'train.log')
            print('Starting',name,'seed',seed,'on idle physical GPU',card['index'],card['uuid'],'log',log_path,flush=True)
            with log_path.open('a') as log:
                result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                print('\n'.join(log_path.read_text(errors='replace').splitlines()[-35:]),flush=True)
                sys.exit('{} seed{} failed ({})'.format(name,seed,result.returncode))
            if args.check_only:
                report=json.loads((out/'check.json').read_text())
                print('CHECK PASSED',name,seed,json.dumps(report['check']),flush=True)
            else:
                if scoring_provenance()!=config['scoring_environment']:
                    sys.exit('Scoring environment changed during training')
                subprocess.run([sys.executable,str(project/'score.py'),str(out)],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    print('Requested confirmation queue completed.',flush=True)


if __name__=='__main__':main()
