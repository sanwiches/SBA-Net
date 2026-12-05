"""Start or inspect the authorized S2 training without touching other experiments."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from s2_common import (require, project_root, source_guard, fresh_run, gpu_sample, select_idle,
    write_json, report_zip, verify_git_target, git, within, now)
from s2_training_support import validate_protocol, accepted_check, run_path, sync_source, sync_results


def latest_training(root):
    pointer = root / 'runs/latest_training.json'
    if not pointer.exists(): return None, {}
    info = json.loads(pointer.read_text('utf-8'))
    run = run_path(root, info['run'])
    status = json.loads((run / 'status.json').read_text('utf-8')) if (run / 'status.json').exists() else {}
    return run, dict(status, launch_pid=info.get('pid'))


def training_process(status, run):
    pid = status.get('pid') or status.get('launch_pid')
    if not isinstance(pid, int): return {'pid': pid, 'present': False, 'matches_s2_run': False}
    try:
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode('utf-8', 'replace')
        return {'pid': pid, 'present': True, 'matches_s2_run': 's2_train_worker.py' in command and str(run) in command}
    except OSError:
        return {'pid': pid, 'present': False, 'matches_s2_run': False}


def busy_lock(root, filename):
    import fcntl
    require(not (root / 'locks').is_symlink() and within(root / 'locks', root), 'Invalid S2 locks path')
    (root / 'locks').mkdir(exist_ok=True)
    with (root / 'locks' / filename).open('a+') as handle:
        try: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False


def copy_run_evidence(run, out):
    for name in ('status.json', 'protocol.json', 'failure.json', 'last_result_sync.json', 'milestone_snapshot.json', 'gpu_selection.json'):
        p = run / name
        if p.is_file() and not p.is_symlink() and p.stat().st_size < 2 * 1024 ** 2:
            destination = out / 'training' / name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(p, destination)
    p = run / 'console.log'
    if p.is_file() and not p.is_symlink():
        with p.open('rb') as f:
            f.seek(max(0, p.stat().st_size - 24000)); data = f.read(24000)
        (out / 'console_tail.log').write_bytes(data)


def start(root, args, out, receipt):
    import fcntl
    with ExitStack() as stack:
        for name in ('train_launch.lock', 'training_patch.lock'):
            handle = stack.enter_context((root / 'locks' / name).open('a+'))
            try: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: raise RuntimeError('Another S2 start/update is in progress; no duplicate was launched')
        previous, previous_status = latest_training(root)
        if busy_lock(root, 'formal_training.lock'):
            receipt.update(state='already_running', run=str(previous) if previous else None, training_status=previous_status)
            if previous: copy_run_evidence(previous, out)
            return
        if busy_lock(root, 'batch_check.lock'):
            receipt.update(state='waiting_for_s2_batch_check', formal_training_started=False)
            return
        if previous and not args.new_run:
            if previous_status.get('state') == 'complete':
                receipt.update(state='already_complete', run=str(previous), training_status=previous_status)
                copy_run_evidence(previous, out); return
            if previous_status.get('optimizer_updates', 0) > 0:
                receipt.update(state='previous_run_needs_review', run=str(previous), training_status=previous_status)
                copy_run_evidence(previous, out); return
        source_guard(root); verify_git_target(root); accepted_check(root)
        protocol = validate_protocol(json.loads((root / 'configs/train_s2.json').read_text('utf-8')))
        require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Commit source changes before training')
        require(shutil.disk_usage(root).free >= protocol['minimum_free_disk_gib'] * 1024 ** 3, 'At least 40 GiB free disk is required')
        receipt['source_commit'] = git(root, 'rev-parse', 'HEAD')
        if args.no_github:
            receipt['source_sync'] = {'state': 'disabled_by_explicit_option'}
        else:
            print('Verifying personal/branch and synchronizing source only...', flush=True)
            try: receipt['source_sync'] = sync_source(root)
            except Exception as e: receipt['source_sync'] = {'state': 'failed_pending_retry', 'error': str(e)[-5000:]}
            write_json(out / 'source_sync.json', receipt['source_sync'])
        print('Rechecking physical GPU2-5; GPU1 is forbidden.', flush=True)
        first = gpu_sample(); time.sleep(1); second = gpu_sample()
        chosen = select_idle([first, second], args.gpu)
        write_json(out / 'gpu_selection.json', {'samples': [first, second], 'selected': chosen})
        if chosen is None:
            receipt.update(state='prepared_waiting_for_idle_gpu', formal_training_started=False)
            return
        run = fresh_run(root, 'runs', 'train')
        write_json(run / 'gpu_selection.json', {'samples': [first, second], 'selected': chosen})
        write_json(run / 'status.json', {'state': 'queued', 'formal_training_started': False, 'optimizer_updates': 0})
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=chosen['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
            PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
            HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', MPLBACKEND='Agg', MPLCONFIGDIR=str(run / 'matplotlib'))
        env.pop('PYTHONPATH', None)
        command = [str(root / 'envs/swin_s2_namlab/bin/python'), '-I', '-B', str(root / 's2_train_worker.py'), '--run-dir', str(run)]
        if args.no_github: command.append('--no-github')
        with (run / 'console.log').open('x', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        write_json(root / 'runs/latest_training.json', {'run': str(run), 'pid': child.pid,
            'source_commit': receipt['source_commit'], 'physical_gpu': chosen, 'launched_at': now()})
        receipt.update(state='initializing', run=str(run), pid=child.pid, physical_gpu=chosen)
        print('S2 background worker PID={} run={}'.format(child.pid, run), flush=True)
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            state = json.loads((run / 'status.json').read_text('utf-8'))
            if state.get('state') in ('training', 'complete', 'failed') or child.poll() is not None:
                receipt['training_status'] = state
                if child.poll() is not None and state.get('state') not in ('failed', 'complete'):
                    receipt['state'] = 'failed'
                    receipt['error'] = 'Training worker exited without a final status; inspect console_tail.log'
                else:
                    receipt['state'] = 'training_started' if state.get('state') == 'training' else state.get('state', 'failed')
                break
            time.sleep(0.5)
        else:
            receipt['training_status'] = json.loads((run / 'status.json').read_text('utf-8'))
            receipt['state'] = 'initializing_in_background'
        receipt['process'] = training_process(dict(receipt.get('training_status', {}), launch_pid=child.pid), run)
        copy_run_evidence(run, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'status', 'source-sync', 'results-sync'))
    parser.add_argument('--gpu', type=int, choices=(2, 3, 4, 5))
    parser.add_argument('--no-github', action='store_true')
    parser.add_argument('--new-run', action='store_true', help='Explicitly allow a fresh repeat after reviewing an old failed/complete run')
    args = parser.parse_args()
    root = project_root(ROOT)
    (root / 'locks').mkdir(exist_ok=True)
    out = fresh_run(root, 'setup_runs', 'train_' + args.action.replace('-', '_'))
    receipt = {'action': args.action, 'started_at': now(), 'other_experiments_modified': False}
    code = 0
    try:
        if args.action == 'start':
            start(root, args, out, receipt)
            if receipt.get('state') == 'failed': code = 2
        elif args.action == 'status':
            run, status = latest_training(root)
            receipt.update(state='no_formal_training_run' if run is None else status.get('state', 'unknown'),
                           run=str(run) if run else None, training_status=status)
            if run:
                receipt['process'] = training_process(status, run)
                copy_run_evidence(run, out)
        elif args.action == 'source-sync':
            receipt.update(state='source_sync_finished', source_sync=sync_source(root))
        else:
            run, status = latest_training(root)
            require(run is not None, 'No formal S2 run exists')
            receipt.update(state='results_sync_finished', results_sync=sync_results(root, run), run=str(run))
    except Exception as e:
        receipt.update(state='failed', error='{}: {}'.format(type(e).__name__, e), traceback=traceback.format_exc())
        code = 2
    finally:
        receipt['finished_at'] = now()
        write_json(out / 'receipt.json', receipt)
        (out / 'SUMMARY.txt').write_text('S2 training control: ' + receipt['state'] + '\n' +
            'Action: ' + args.action + '\nNo other process was stopped.\n' +
            ('ERROR: ' + receipt['error'] + '\n' if 'error' in receipt else ''), encoding='utf-8')
        result = report_zip(out)
        write_json(root / 'runs/latest_training_control.json', {'state': receipt['state'], 'report_directory': str(out), 'result_zip': str(result)})
        print('S2_TRAIN_CONTROL_STATE=' + receipt['state'], flush=True)
        print('S2_TRAIN_CONTROL_RESULT_ZIP=' + str(result), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
