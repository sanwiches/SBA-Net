#!/usr/bin/env python3
"""Add the reviewed S2 training stage, publish scoped source, and start the authorized run."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid
import zipfile

from s2_common import (TARGET, project_root, require, source_guard, relative_path, within,
    file_hash, write_json, verify_git_target, git, fresh_run, report_zip, now)

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def locked_elsewhere(path):
    import fcntl
    with path.open('a+') as f:
        try: fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False


def write_known_file(root, relative, data):
    p = relative_path(root, relative)
    require(not p.is_symlink(), 'Refusing to replace a symlink: ' + relative)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + '.train_patch_' + uuid.uuid4().hex[:8])
    with temporary.open('xb') as f: f.write(data)
    temporary.replace(p)


def apply_training_patch(root, bundle, patch):
    base = patch['base_manifest']
    files = patch['files']
    require(not any(n.startswith(('src/', 'envs/', 'assets/', 'cache/', 'frozen_supervision/', 'runs/')) for n in files),
            'Training stage cannot replace tested model/data/loss sources or resources')
    owner_path = root / 'locks/training_patch_owner.json'
    owned = owner_path.exists() and json.loads(owner_path.read_text('utf-8')).get('patch_id') == patch['patch_id']
    current = json.loads((root / 'provenance/source_manifest.json').read_text('utf-8'))
    composite = dict(base, files=dict(base['files'], **files))
    if not owned:
        require(current == base, 'S2 base source manifest differs from the reviewed installation')
        source_guard(root)
        require(git(root, 'rev-parse', 'HEAD') == patch['base_commit'] and
                not git(root, 'status', '--porcelain=v1', '--untracked-files=no'),
                'S2 working source changed since accepted B4 check; requested edits were not applied')
        write_json(owner_path, {'patch_id': patch['patch_id'], 'base_commit': patch['base_commit']})
    else:
        require(current in (base, composite), 'Partial update has an unrelated source manifest')
    # Validate every old file before writing. A known partial update may contain old or new bytes.
    for name, old_hash in base['files'].items():
        p = relative_path(root, name)
        allowed = {old_hash, files[name]} if name in files else {old_hash}
        require(p.is_file() and not p.is_symlink() and file_hash(p) in allowed, 'Existing source differs from both known versions: ' + name)
    import hashlib
    # Preflight all additions before replacing any known source file.
    for name, digest in files.items():
        p = relative_path(root, name)
        data = bundle.read('payload/' + name)
        require(hashlib.sha256(data).hexdigest() == digest, 'Training payload hash differs: ' + name)
        if p.exists():
            permitted = {digest, base['files'].get(name)}
            require(p.is_file() and not p.is_symlink() and file_hash(p) in permitted, 'Existing user file differs from training payload: ' + name)
    for name, digest in files.items():
        p = relative_path(root, name)
        data = bundle.read('payload/' + name)
        require(hashlib.sha256(data).hexdigest() == digest, 'Training payload hash differs: ' + name)
        if p.exists():
            permitted = {digest}
            if name in base['files']: permitted.add(base['files'][name])
            require(p.is_file() and not p.is_symlink() and file_hash(p) in permitted,
                    'User file would be overwritten; no replacement made: ' + name)
            if file_hash(p) == digest: continue
        write_known_file(root, name, data)
    write_json(root / 'provenance/source_manifest.json', composite)
    source_guard(root)


def stream(args, cwd, destination):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    env.pop('PYTHONPATH', None)
    with destination.open('x', encoding='utf-8') as log:
        p = subprocess.Popen(list(map(str, args)), cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in p.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
        return p.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('/home/data2/XintongHu'))
    parser.add_argument('--gpu', type=int, choices=(2, 3, 4, 5))
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--no-github', action='store_true')
    parser.add_argument('--new-run', action='store_true')
    args = parser.parse_args()
    require(sys.platform.startswith('linux'), 'Run this package on the Linux experiment server')
    root = project_root(args.base.resolve() / TARGET)
    require(root.is_dir(), 'The accepted independent S2 installation is missing')
    require(not (root / 'locks').is_symlink() and within(root / 'locks', root), 'Invalid S2 lock directory')
    out = fresh_run(root, 'setup_runs', 'train_package')
    status = {'state': 'preparing', 'started_at': now(), 'other_experiments_modified': False,
              'model_data_loss_sources_changed': False}
    code = 0
    try:
        verify_git_target(root)
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            patch = json.loads(bundle.read('patch_manifest.json'))
            python = root / 'envs/swin_s2_namlab/bin/python'
            require(python.is_file(), 'Independent S2 environment is missing')
            marker = root / 'provenance/train_patch.json'
            active = locked_elsewhere(root / 'locks/formal_training.lock')
            if args.status or active:
                require(marker.exists(), 'Another S2 task is active or training stage is not installed; no source was changed')
                action = 'status'
                status['source_update_skipped'] = True
            else:
                import fcntl
                with (root / 'locks/training_patch.lock').open('a+') as lock:
                    try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError: raise RuntimeError('Another training update/start is active')
                    require(not locked_elsewhere(root / 'locks/formal_training.lock') and
                            not locked_elsewhere(root / 'locks/batch_check.lock'),
                            'An S2 train/check is active; no files were changed')
                    proof = json.loads(bundle.read('payload/provenance/accepted_batch_check.json'))
                    checked_run = relative_path(root, proof['check_run_relative'])
                    require(checked_run.parent == root / 'runs' and file_hash(checked_run / 'batch_check.json') == proof['batch_check_sha256'],
                            'The exact reviewed B4 report is missing or changed')
                    apply_training_patch(root, bundle, patch)
                    commit_script = 'import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from s2_training_support import commit_training_sources,accepted_check;root=Path(sys.argv[1]);accepted_check(root);print(commit_training_sources(root))'
                    require(stream([python, '-I', '-S', '-B', '-c', commit_script, root], root, out / 'source_commit.log') == 0,
                            'Training source could not be committed; no GPU work was started')
                    status['source_commit'] = git(root, 'rev-parse', 'HEAD')
                action = 'source-sync' if args.prepare_only and not args.no_github else ('status' if args.prepare_only else 'start')
            command = [python, '-I', '-S', '-B', root / 'control_s2_training.py', action]
            if args.gpu is not None and action == 'start': command += ['--gpu', str(args.gpu)]
            if args.no_github: command.append('--no-github')
            if args.new_run: command.append('--new-run')
            result = stream(command, root, out / 'training_control.log')
            pointer = root / 'runs/latest_training_control.json'
            if pointer.exists():
                latest = json.loads(pointer.read_text('utf-8'))
                report = Path(latest['report_directory']).resolve()
                require(report.parent == root / 'setup_runs', 'Unexpected control report path')
                status.update(state=latest['state'], control_result=latest)
                for p in report.rglob('*'):
                    if p.is_file() and not p.is_symlink() and p.suffix in ('.json', '.txt', '.log') and p.stat().st_size < 2 * 1024 ** 2:
                        target = out / 'control' / p.relative_to(report)
                        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
            else:
                status['state'] = 'failed'
            if result != 0: code = 2
    except Exception as e:
        status.update(state='failed', error='{}: {}'.format(type(e).__name__, e), traceback=traceback.format_exc())
        code = 2
    finally:
        status['finished_at'] = now()
        write_json(out / 'status.json', status)
        (out / 'SUMMARY.txt').write_text('S2 formal training package: ' + status['state'] + '\n'
            'Other experiments were not modified or stopped.\n'
            'Default action starts the authorized 80-epoch run after a fresh GPU2-5 gate.\n' +
            ('ERROR: ' + status['error'] + '\n' if 'error' in status else ''), encoding='utf-8')
        result_zip = report_zip(out)
        print('S2_TRAIN_RESULT_ZIP=' + str(result_zip), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
