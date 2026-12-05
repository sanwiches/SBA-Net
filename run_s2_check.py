"""Select a freshly idle allowed GPU, run exactly one S2 forward/backward check, then exit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from s2_common import (require, project_root, source_guard, fresh_run, gpu_sample,
                       select_idle, write_json, report_zip, verify_git_target, now)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, choices=(2, 3, 4, 5))
    args = parser.parse_args()
    root = project_root(ROOT)
    source_guard(root)
    verify_git_target(root)
    from s2_common import git
    require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Commit source changes before running the S2 check')
    import fcntl
    locks = root / 'locks'
    require(not locks.is_symlink(), 'Invalid S2 locks directory')
    locks.mkdir(exist_ok=True)
    with (locks / 'batch_check.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another S2 check is running; no process was stopped')
        run = fresh_run(root, 'runs', 'check')
        status = {'state': 'selecting_gpu', 'run_directory': str(run), 'started_at': now(),
                  'training_started': False, 'optimizer_updates': 0}
        write_json(run / 'status.json', status)
        print('S2_CHECK_DIRECTORY=' + str(run), flush=True)
        code = 0
        try:
            first = gpu_sample()
            time.sleep(1)
            second = gpu_sample()
            chosen = select_idle([first, second], args.gpu)
            write_json(run / 'gpu_selection.json', {'samples': [first, second], 'selected': chosen,
                'policy': 'Only physical GPU2-5, idle in both samples, no compute processes, >=23000MiB free. GPU1 forbidden.'})
            if chosen is None:
                status.update(state='waiting_for_idle_gpu', GPU_compute_used=False)
                print('No idle GPU2-5 meets the check requirements. No CUDA process was started.', flush=True)
                code = 3
            else:
                status.update(state='checking', gpu=chosen)
                write_json(run / 'status.json', status)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=chosen['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
                    PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2',
                    OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg', MPLCONFIGDIR=str(run / 'matplotlib'),
                    HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', TOKENIZERS_PARALLELISM='false')
                env.pop('PYTHONPATH', None)
                command = [str(root / 'envs/swin_s2_namlab/bin/python'), '-I', '-B',
                           str(root / 's2_batch_worker.py'), '--run-dir', str(run)]
                with (run / 'console.log').open('x', encoding='utf-8') as log:
                    child = subprocess.Popen(command, cwd=str(root), env=env, stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
                    status['child_pid'] = child.pid
                    write_json(run / 'status.json', status)
                    for line in child.stdout:
                        print(line, end='', flush=True)
                        log.write(line); log.flush()
                    result = child.wait()
                worker_status = json.loads((run / 'worker_status.json').read_text('utf-8')) if (run / 'worker_status.json').exists() else {}
                require(result == 0 and worker_status.get('state') == 'passed',
                        'S2 batch worker did not pass. See console.log and failure.json.')
                status.update(state='passed', GPU_compute_used=True)
        except Exception as e:
            status.update(state='failed', error='{}: {}'.format(type(e).__name__, e), traceback=traceback.format_exc())
            code = 2
        finally:
            status['finished_at'] = now()
            write_json(run / 'status.json', status)
            (run / 'SUMMARY.txt').write_text('S2 forward/backward check: ' + status['state'] + '\n'
                'Training started: False\nOptimizer updates: 0\n'
                'This is a disposable batch check. No training checkpoint is saved.\n' +
                ('ERROR: ' + status['error'] + '\n' if 'error' in status else ''), encoding='utf-8')
            result_zip = report_zip(run)
            write_json(root / 'runs/latest_check.json', {'run': str(run), 'state': status['state'], 'result_zip': str(result_zip)})
            print('S2_CHECK_RESULT_ZIP=' + str(result_zip), flush=True)
            print('Formal training has NOT been started.', flush=True)
        return code


if __name__ == '__main__':
    raise SystemExit(main())
