"""One-command setup, queued real check and 80-epoch D2 weight ablation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from s2_common import (project_root, require, file_hash, write_json, git, now,
                       source_guard, fresh_run, gpu_sample, select_idle, within)

PARENT_NAME = 'SBA-Net-Swin-S2-NAMLab'
PARENT_COMMIT = '22b97446c7592069e0f0350ab28c3adf36c2b512'
WEIGHTS = [0, 0.15, 0.35]
GPU_RACE_ERROR = 'ValueError: Selected GPU is no longer idle; CUDA work was not started'


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def update(out, **fields):
    status = read(out / 'pipeline_status.json') if (out / 'pipeline_status.json').exists() else {}
    status.update(fields, updated_at=now())
    write_json(out / 'pipeline_status.json', status)
    print(json.dumps(fields, ensure_ascii=False), flush=True)


def process_matches(pid, marker):
    if not isinstance(pid, int) or pid < 1:
        return False
    try:
        text = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
    except OSError:
        return False
    return str(ROOT) in text and marker in text


def gpu_race_before_training(status):
    return (status.get('state') == 'failed' and status.get('error') == GPU_RACE_ERROR
            and status.get('optimizer_updates') == 0
            and status.get('formal_training_started') is False)


def launch_lost_gpu(root, receipt_info):
    if receipt_info.get('state') != 'failed':
        return False
    # Use this launch's receipt, never an unrelated older failed worker.
    receipt = read(Path(receipt_info['report_directory']) / 'receipt.json')
    if not gpu_race_before_training(receipt.get('training_status', {})):
        return False
    pointer = read(root / 'runs/latest_training.json')
    require(receipt.get('run') == pointer['run'], 'GPU retry receipt belongs to another run')
    from s2_training_support import run_path
    run = run_path(root, pointer['run'])
    status = read(run / 'status.json')
    return (gpu_race_before_training(status)
            and not process_matches(status.get('pid') or pointer.get('pid'), 's2_train_worker.py'))


def validate_failed_retry(root, info):
    pipeline = Path(info['pipeline']).resolve()
    require(pipeline.parent == root / 'setup_runs', 'Unexpected previous pipeline path')
    status = read(pipeline / 'pipeline_status.json')
    require(status.get('state') == 'failed'
            and not process_matches(info.get('pid'), 'run_nocoarse.py'),
            'Retry requires a failed pipeline whose manager has exited')
    with (root / 'locks/nocoarse_pipeline.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(launch_lost_gpu(root, read(root / 'runs/latest_training_control.json')),
            'Retry is limited to an exited GPU-idle rejection with zero optimizer updates')


def command(args, log, env=None):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    environment.pop('PYTHONPATH', None)
    if env:
        environment.update(env)
    with Path(log).open('x', encoding='utf-8') as stream:
        child = subprocess.Popen(list(map(str, args)), cwd=ROOT, env=environment,
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        return child.wait()


def find_conda(parent, explicit):
    candidates = [explicit, os.environ.get('CONDA_EXE'), shutil.which('conda')]
    for prefix in ('miniconda3', 'anaconda3', 'miniforge3', 'mambaforge'):
        candidates.append(str(Path.home() / prefix / 'bin/conda'))
    history = parent / 'envs/swin_s2_namlab/conda-meta/history'
    if history.is_file():
        for line in history.read_text(errors='replace').splitlines():
            if line.startswith('# cmd: '):
                try:
                    parts = shlex.split(line[len('# cmd: '):])
                    if parts:
                        candidates.append(parts[0])
                except ValueError:
                    pass
    for value in candidates:
        if value and Path(value).is_absolute() and Path(value).is_file() and os.access(value, os.X_OK):
            return value
    raise FileNotFoundError('Conda executable not found; use --conda /absolute/path/to/conda')


def prepare(root, out, conda):
    parent = root.parent / PARENT_NAME
    require(parent.is_dir() and not parent.is_symlink(), 'The existing D2 directory is missing')
    require(git(parent, 'rev-parse', 'HEAD') == PARENT_COMMIT,
            'D2 source revision changed; inspect it before using this pinned comparison')
    require(not git(parent, 'status', '--porcelain=v1', '--untracked-files=no'), 'D2 has uncommitted source changes')
    require(read(parent / 'configs/train_s2.json')['region_weights'] == [0.1, 0.15, 0.25], 'D2 recipe differs')
    parent_model = read(root / 'provenance/accepted_batch_check.json')['core_source_sha256']
    for name, expected in parent_model.items():
        require(file_hash(parent / name) == file_hash(root / name) == expected, 'Parent model/data/loss changed: ' + name)
    require(shutil.disk_usage(root).free >= 65 * 1024 ** 3,
            'At least 65 GiB free is needed before the private environment and 61 checkpoints')
    source_guard(root)
    from install_s2_snapshot import copy_verified, clone_environment
    lock = read(root / 'provenance/preparation.lock.json')
    for name, row in lock['metadata'].items():
        copy_verified(parent / 'cache/preparation' / name, root / 'cache/preparation' / name, row['sha256'], root)
    rows = read(root / 'cache/preparation/per_image.json')
    require(len(rows) == 1400 and len({r['image_id'] for r in rows}) == 1400, 'Expected 1400 unique region records')
    for row in rows:
        sid = row['image_id']
        copy_verified(parent / 'cache/region_targets' / (sid + '.npz'),
                      root / 'cache/region_targets' / (sid + '.npz'), row['cache_sha256'], root)
        copy_verified(parent / 'frozen_supervision/boundary' / (sid + '.png'),
                      root / 'frozen_supervision/boundary' / (sid + '.png'), row['input_sha256']['boundary'], root)
    for name, expected in read(root / 'provenance/assets.json')['weights'].items():
        copy_verified(parent / name, root / name, expected, root)
    update(out, phase='clone_private_environment', source_parent=str(parent))
    python = clone_environment(root.parent, root, out, find_conda(parent, conda),
                               source_override=parent / 'envs/swin_s2_namlab')
    generated = read(root / 'provenance/generated_manifest.json')
    for name in generated['files']:
        generated['files'][name] = file_hash(root / name)
    write_json(root / 'provenance/generated_manifest.json', generated)
    if 'personal' not in git(root, 'remote').splitlines():
        git(root, 'remote', 'add', 'personal', 'https://github.com/sanwiches/SBA-Net.git')
        git(root, 'remote', 'set-url', '--push', 'personal', 'git@github-sbanet:sanwiches/SBA-Net.git')
    for key in ('user.name', 'user.email'):
        value = git(parent, 'config', '--get', key)
        require(value and '\n' not in value, 'Git identity is missing in the D2 repository')
        git(root, 'config', key, value)
    from s2_training_support import commit_training_sources
    commit = commit_training_sources(root)
    source_guard(root)
    update(out, phase='prepared', source_commit=commit, python=str(python), region_weights=WEIGHTS)
    return parent, python


def wait_parent(parent, out):
    pointer = read(parent / 'runs/latest_training.json')
    run = Path(pointer['run']).resolve()
    require(run.parent == parent / 'runs' and not run.is_symlink(), 'Unexpected D2 training run')
    while True:
        status = read(run / 'status.json')
        if (run / 'protocol.json').exists():
            protocol = read(run / 'protocol.json')
            require(protocol['code_commit'] == PARENT_COMMIT and
                    protocol['plan']['region_weights'] == [0.1, 0.15, 0.25], 'D2 run recipe differs')
        if status.get('state') == 'complete':
            require(status.get('epoch_completed') == 80 and status.get('optimizer_updates') == 28000,
                    'D2 completion does not cover 80 epochs and 28000 updates')
            require(file_hash(run / 'checkpoints/80-ckpt.pth') == status['final_checkpoint_sha256'], 'D2 checkpoint changed')
            update(out, phase='parent_complete', parent_run=str(run))
            return run
        require(status.get('state') != 'failed', 'D2 training failed; inspect the original run before comparing it')
        pid = status.get('pid') or pointer.get('pid')
        try:
            cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
        except OSError:
            cmd = b''
        require(b's2_train_worker.py' in cmd and str(run).encode() in cmd,
                'D2 is incomplete but its recorded worker is absent; no restart was attempted')
        update(out, phase='waiting_for_D2_completion', parent_run=str(run),
               parent_epoch_completed=status.get('epoch_completed'), parent_updates=status.get('optimizer_updates'))
        time.sleep(60)


def wait_gpu(out):
    while True:
        first = gpu_sample()
        time.sleep(1)
        second = gpu_sample()
        chosen = select_idle([first, second])
        write_json(out / 'latest_gpu_selection.json', {'samples': [first, second], 'selected': chosen})
        if chosen:
            return chosen
        update(out, phase='waiting_for_idle_GPU2_to_5', required_free_mib=23000)
        time.sleep(60)


def accept_new_check(root):
    info = read(root / 'runs/latest_check.json')
    require(info['state'] == 'passed', 'The new no-coarse batch check did not pass')
    run = Path(info['run']).resolve()
    require(run.parent == root / 'runs', 'Unexpected check output directory')
    batch = read(run / 'batch_check.json')
    require(batch.get('coarse_zero_and_weight_transfer_verified') is True and
            batch['region_weights'] == WEIGHTS and batch['optimizer_updates'] == 0,
            'The new weights have not been checked without optimizer updates')
    proof = {'source_commit': batch['code_commit'],
             'check_run_relative': run.relative_to(root).as_posix(),
             'batch_check_sha256': file_hash(run / 'batch_check.json')}
    write_json(root / 'runs/accepted_nocoarse_check.json', proof)
    from s2_training_support import accepted_check
    accepted_check(root)


def verify_pair(parent_run, run):
    parent_protocol = read(parent_run / 'protocol.json')
    current = read(run / 'protocol.json')
    require(parent_protocol['initial_model_state_sha256'] == current['initial_model_state_sha256'],
            'D2 and no-coarse initialization differ')
    parent_epochs = [json.loads(line) for line in (parent_run / 'epochs.jsonl').read_text().splitlines() if line]
    epochs = [json.loads(line) for line in (run / 'epochs.jsonl').read_text().splitlines() if line]
    require(len(epochs) == len(parent_epochs) == 80, 'Both runs must have 80 completed epochs')
    for before, after in zip(parent_epochs, epochs):
        require(before['epoch'] == after['epoch'] and
                before['data_stream_sha256'] == after['data_stream_sha256'], 'Data IDs/flip sequence differ')
        require(before['lr_used'] == after['lr_used'], 'Epoch learning-rate schedules differ')
    report = {'parent_run': str(parent_run), 'parent_source_commit': PARENT_COMMIT,
              'source_commit': current['code_commit'], 'parent_region_weights': [0.1, 0.15, 0.25],
              'region_weights': WEIGHTS, 'same_initial_model': True, 'same_80_epoch_ID_and_flip_trace': True,
              'same_learning_rate_trace': True, 'cuDNN_deterministic': False,
              'only_intended_training_change': 'coarse weight 0.10 transferred to fine weight 0.25 -> 0.35',
              'evaluation_run': False}
    write_json(run / 'pairing.json', report)
    return report


def worker(root, out, conda):
    with (root / 'locks/nocoarse_pipeline.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        update(out, state='running', phase='prepare', pid=os.getpid())
        try:
            # Wait first: the parent may still need substantial checkpoint disk space.
            parent_run = wait_parent(root.parent / PARENT_NAME, out)
            parent, python = prepare(root, out, conda)
            code = command([python, '-I', '-B', '-m', 'unittest', 'discover', '-s', str(root / 'tests'),
                            '-p', 'test_training_numerics.py'], out / 'cpu_numerics.log',
                           env={'CUDA_VISIBLE_DEVICES': ''})
            require(code == 0, 'CPU loss/optimizer tests failed; inspect cpu_numerics.log')
            attempt = 0
            while True:
                chosen = wait_gpu(out)
                attempt += 1
                update(out, phase='real_batch_check', gpu=chosen)
                code = command([python, '-I', '-B', root / 'run_s2_check.py', '--gpu', chosen['index']],
                               out / ('check_%d.log' % attempt))
                if code == 3:
                    continue
                if code != 0 and (root / 'runs/latest_check.json').exists():
                    check_run = Path(read(root / 'runs/latest_check.json')['run']).resolve()
                    require(check_run.parent == root / 'runs', 'Unexpected failed-check path')
                    failure = read(check_run / 'failure.json') if (check_run / 'failure.json').exists() else {}
                    if failure.get('error') == 'ValueError: Selected GPU is no longer idle; no CUDA work was started':
                        continue
                require(code == 0, 'Real batch check failed; inspect ' + str(out / ('check_%d.log' % attempt)))
                accept_new_check(root)
                update(out, phase='launch_training')
                code = command([python, '-I', '-B', root / 'control_s2_training.py', 'start', '--gpu', chosen['index']],
                               out / ('start_%d.log' % attempt))
                receipt_info = read(root / 'runs/latest_training_control.json')
                if code == 0 and receipt_info['state'] == 'prepared_waiting_for_idle_gpu':
                    continue
                if launch_lost_gpu(root, receipt_info):
                    update(out, phase='waiting_after_GPU_race', attempt=attempt)
                    continue
                require(code == 0, 'Training launch failed; inspect ' + str(out / ('start_%d.log' % attempt)))
                require(receipt_info['state'] in ('training_started', 'initializing_in_background', 'complete'),
                        'Training was not started: ' + receipt_info['state'])
                break
            pointer = read(root / 'runs/latest_training.json')
            from s2_training_support import run_path, sync_results
            run = run_path(root, pointer['run'])
            while True:
                state = read(run / 'status.json')
                update(out, phase='training', training_run=str(run), epoch_completed=state.get('epoch_completed'),
                       optimizer_updates=state.get('optimizer_updates'))
                if state['state'] == 'complete':
                    require(state['optimizer_updates'] == 28000 and state['epoch_completed'] == 80, 'Incomplete training')
                    require(file_hash(run / 'checkpoints/80-ckpt.pth') == state['final_checkpoint_sha256'], 'Final checkpoint changed')
                    pairing = verify_pair(parent_run, run)
                    try:
                        sync = sync_results(root, run)
                    except Exception as exc:
                        sync = {'state': 'failed_pending_retry', 'error': str(exc)[-2000:]}
                    update(out, state='complete', phase='complete_80_epochs', pairing=pairing, results_sync=sync,
                           evaluation_run=False, checkpoint=str(run / 'checkpoints/80-ckpt.pth'))
                    return
                require(state['state'] != 'failed', 'Training failed; partial run is retained for inspection')
                require(process_matches(state.get('pid') or pointer.get('pid'), 's2_train_worker.py'),
                        'Training worker exited without completion; inspect console.log')
                time.sleep(30)
        except BaseException as exc:
            update(out, state='failed', phase='failed', error=str(exc), traceback=traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'status'), nargs='?', default='status')
    parser.add_argument('--conda', help='Absolute Conda executable if CONDA_EXE is unavailable')
    parser.add_argument('--retry-failed', action='store_true',
                        help='Requeue an exited GPU-idle rejection with zero updates; retain old logs')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = project_root(ROOT)
    (root / 'locks').mkdir(exist_ok=True)
    pointer = root / 'runs/latest_nocoarse_pipeline.json'
    if args.worker:
        out = args.worker.resolve()
        require(out.parent == root / 'setup_runs' and out.name.startswith('nocoarse_'), 'Unexpected pipeline output')
        worker(root, out, args.conda)
        return
    if args.action == 'status':
        if not pointer.exists():
            print('No no-coarse pipeline has been launched.')
            return
        info = read(pointer)
        status = read(Path(info['pipeline']) / 'pipeline_status.json')
        print(json.dumps(dict(status, pipeline=info['pipeline'],
                              manager_alive=process_matches(info['pid'], 'run_nocoarse.py')), ensure_ascii=False, indent=2))
        return
    with (root / 'locks/nocoarse_start.lock').open('a+') as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pointer.exists():
            info = read(pointer)
            if not args.retry_failed:
                print(json.dumps(read(Path(info['pipeline']) / 'pipeline_status.json'), ensure_ascii=False, indent=2))
                print('Existing pipeline retained; no duplicate training was launched.')
                return
            validate_failed_retry(root, info)
        source_guard(root)
        require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Uncommitted source edits exist')
        out = fresh_run(root, 'setup_runs', 'nocoarse')
        write_json(out / 'pipeline_status.json', {'state': 'starting', 'phase': 'prepare', 'region_weights': WEIGHTS})
        cmd = [sys.executable, '-B', str(root / 'run_nocoarse.py'), '--worker', str(out)]
        if args.conda:
            cmd += ['--conda', args.conda]
        with (out / 'pipeline.log').open('x', encoding='utf-8') as stream:
            child = subprocess.Popen(cmd, cwd=root, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True,
                                     env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        write_json(pointer, {'pipeline': str(out), 'pid': child.pid})
        print('NOCOARSE_PIPELINE_PID=' + str(child.pid))
        print('NOCOARSE_PIPELINE=' + str(out))
        print('Weights: coarse/middle/fine = 0 / 0.15 / 0.35. Original loss weight = 1.')
        print('Wait for D2 -> independent setup -> real B4 check -> 80 epochs -> GitHub summaries.')
        print('STATUS: /usr/bin/python3 -B ' + str(root / 'run_nocoarse.py') + ' status')
        print('LOG: ' + str(out / 'pipeline.log'))


if __name__ == '__main__':
    main()
