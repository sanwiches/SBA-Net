#!/usr/bin/env python3
"""Retry only the existing D1 R1 zero-update check. No installation or training."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

ROOT = Path('/home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1')
EXCLUDED_UUID = 'GPU-81cd79f7-4a8d-2a51-bbf8-49601d367c86'
KEYS = ('implementation_sha256', 'initial_model_state_sha256', 'model_sources_lock_sha256',
        'inputs_lock_sha256', 'preparation_lock_sha256', 'pretrained_sha256', 'environment_snapshot_sha256')
sys.dont_write_bytecode = True


def read(file):
    return json.loads(Path(file).read_text(encoding='utf-8'))


def write(file, value):
    with Path(file).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def passed_check(directory, group):
    result = read(directory / 'check.json')
    state = read(directory / 'resolved.json')
    if (result.get('state') != 'passed' or result.get('optimizer_updates') != 0
            or result.get('training_started') is not False
            or result.get('learnable_parameters_unchanged') is not True
            or result.get('original_loss_value_equal') is not True
            or result.get('original_logit_gradients_equal') is not True
            or state.get('mode') != 'check' or state['config']['group'] != group):
        raise ValueError('Not a passed zero-update ' + group + ' check: ' + str(directory))
    return result, state


def completed_b1(root):
    candidates = sorted((root / 'runs/d1').glob('check_B1_*'), reverse=True)
    for directory in candidates:
        if not (directory / 'check.json').is_file() or not (directory / 'resolved.json').is_file():
            continue
        return directory, passed_check(directory, 'B1')
    raise FileNotFoundError('No completed B1 report found; do not reinstall or retrain')


def paired_checks(b1, r1):
    br, bs = b1
    rr, rs = r1
    for key in KEYS:
        if key not in bs or key not in rs or bs[key] != rs[key]:
            raise ValueError('B1/R1 provenance differs: ' + key)
    bc, rc = dict(bs['config']), dict(rs['config'])
    if bc.pop('region_weights') != [0, 0, 0] or rc.pop('region_weights') != [0.1, 0.15, 0.25]:
        raise ValueError('Unexpected auxiliary weights')
    bc.pop('group'); rc.pop('group')
    if bc != rc or br['batch_IDs'] != rr['batch_IDs']:
        raise ValueError('Paired configuration or first batch IDs differ')
    return {'state': 'passed', 'same_initialization': True, 'same_frozen_inputs': True,
            'same_implementation_and_environment': True, 'same_batch_IDs': br['batch_IDs'],
            'optimizer_updates_B1': 0, 'optimizer_updates_R1': 0, 'training_started': False}


def idle_snapshot():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in apps.splitlines() if line.strip()}
    result = {}
    for line in rows.splitlines():
        values = [v.strip() for v in line.split(',')]
        if len(values) != 4:
            continue
        try:
            index, free, utilization = int(values[0]), int(values[2]), int(values[3])
        except ValueError:
            continue
        gpu = values[1]
        if (index != 2 and gpu != EXCLUDED_UUID and gpu not in busy
                and free >= 22528 and utilization == 0):
            result[gpu] = dict(index=index, uuid=gpu, free_mib=free)
    return result


def select_gpu(explicit, excluded, report_dir, attempt):
    snapshots = []
    for number in range(3):
        snapshots.append(idle_snapshot())
        if number < 2:
            time.sleep(2)
    stable = set(snapshots[0]).intersection(*[set(s) for s in snapshots[1:]]) - excluded
    if explicit:
        stable &= {explicit}
    write(report_dir / ('gpu_attempt_%d.json' % attempt), snapshots)
    if not stable:
        raise RuntimeError('No permitted GPU remains idle with 22 GiB free across three samples; no limits relaxed')
    preference = [1, 3, 4, 5, 0, 6, 7]
    return min((snapshots[-1][gpu] for gpu in stable),
               key=lambda row: preference.index(row['index']) if row['index'] in preference else 100 + row['index'])


def export_review(root, report_dir, report, b1_dir, new_dirs):
    write(report_dir / 'retry_report.json', report)
    output = report_dir / 'D1_B1_R1_check_review.zip'
    with zipfile.ZipFile(str(output), 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for file in report_dir.iterdir():
            if file.suffix in ('.json', '.log'):
                archive.write(str(file), 'retry/' + file.name)
        for directory in [b1_dir] + sorted(new_dirs):
            for name in ('request.json', 'resolved.json', 'check.json', 'failure.json'):
                file = directory / name
                if file.is_file():
                    archive.write(str(file), directory.name + '/' + name)
        for file in (root / 'vendor/mit_source').rglob('*.py'):
            archive.write(str(file), 'model/' + file.relative_to(root / 'vendor/mit_source').as_posix())
        for name in ('mit_sources.lock.json', 'base_sources.lock.json', 'references.lock.json'):
            file = root / 'provenance/d1' / name
            if file.is_file():
                archive.write(str(file), 'provenance/' + name)
    print('RETURN_REVIEW_ZIP:', output, flush=True)
    print('TRAINING_STARTED: NO', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--gpu', help='optional full GPU UUID; default selects a currently idle GPU')
    args = parser.parse_args()
    print('PROJECT:', ROOT, flush=True)
    print('R1 zero-update check only; existing environment and B1 are reused.', flush=True)
    if not args.apply:
        print('PLAN_ONLY; execute --apply on the server to retry the R1 check', flush=True)
        return
    if sys.platform != 'linux':
        raise RuntimeError('Run on the existing Linux server')
    if args.gpu and (not args.gpu.startswith('GPU-') or ',' in args.gpu):
        parser.error('--gpu must contain one complete GPU UUID')
    if not ROOT.is_dir() or ROOT.is_symlink():
        raise RuntimeError('Expected independent D1 project absent or symlinked')
    python = ROOT / 'environments/d1_mitb1_py38/bin/python'
    if not python.is_file():
        raise FileNotFoundError('Existing independent Python environment is absent')
    b1_dir, b1 = completed_b1(ROOT)
    parent = ROOT / 'runs/d1'
    before = set(parent.glob('check_R1_*'))
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8]
    report_dir = parent / ('retry_R1_' + stamp)
    report_dir.mkdir(exist_ok=False)
    report = dict(state='checking', reused_B1=str(b1_dir), training_started=False, attempts=[])
    try:
        sys.path.insert(0, str(ROOT))
        common = importlib.import_module('d1.common')
        common.base_guard(); common.model_guard()
        if common.implementation_digest() != b1[1]['implementation_sha256']:
            raise ValueError('Implementation differs from the completed B1 check')
        excluded = set()
        for attempt in range(1, 4):
            selected = select_gpu(args.gpu, excluded, report_dir, attempt)
            print('SELECTED_GPU:', selected, flush=True)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=selected['uuid'], PYTHONDONTWRITEBYTECODE='1',
                       MPLCONFIGDIR=str(report_dir / 'cache/matplotlib'),
                       NUMBA_CACHE_DIR=str(report_dir / 'cache/numba'), XDG_CACHE_HOME=str(report_dir / 'cache'))
            command = [str(python), '-I', '-B', 'run_d1.py', '--config', 'configs/d1/region.json', '--mode', 'check']
            prior_attempts = set(parent.glob('check_R1_*'))
            with (report_dir / ('attempt_%d.log' % attempt)).open('x', encoding='utf-8') as stream:
                process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
                for line in process.stdout:
                    print(line, end='', flush=True); stream.write(line); stream.flush()
                status = process.wait()
            created = set(parent.glob('check_R1_*')) - prior_attempts
            report['attempts'].append(dict(attempt=attempt, gpu=selected, returncode=status, runs=[str(p) for p in sorted(created)]))
            if status == 0:
                if len(created) != 1:
                    raise ValueError('Cannot uniquely identify the completed R1 check')
                r1_dir = next(iter(created))
                paired = paired_checks(b1, passed_check(r1_dir, 'R1'))
                write(report_dir / 'paired_checks.json', paired)
                report.update(state='passed', R1=str(r1_dir), optimizer_updates_R1=0)
                print('D1_B1_R1_PAIRED_ZERO_UPDATE_CHECKS: PASS', flush=True)
                return
            failures = [read(p / 'failure.json') for p in created if (p / 'failure.json').is_file()]
            busy_only = (len(created) == 1 and len(failures) == 1
                         and failures[0].get('error') == 'Requested GPU is busy or has less than 22 GiB free'
                         and not any((p / 'resolved.json').exists() for p in created))
            if not busy_only or attempt == 3 or args.gpu:
                raise RuntimeError('R1 check stopped. See the preserved attempt log and review ZIP; no training started')
            excluded.add(selected['uuid'])
            print('GPU became busy before model setup; selecting another permitted idle GPU.', flush=True)
    except Exception as exc:
        report.update(state='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        export_review(ROOT, report_dir, report, b1_dir, set(parent.glob('check_R1_*')) - before)


if __name__ == '__main__':
    main()
