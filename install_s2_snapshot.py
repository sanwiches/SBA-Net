#!/usr/bin/env python3
"""Install an isolated S2 snapshot/environment and run its disposable batch check."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

from s2_common import (TARGET, BRANCH, PUSH_URL, FETCH_URL, require, within, relative_path,
    sha, file_hash, write_json, command, checked, git, source_guard, verify_git_target,
    commit_source, report_zip, now)

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['GIT_OPTIONAL_LOCKS'] = '0'


def protected_signature(base, origins, source_env):
    result = {}
    for row in origins:
        remote = row['source_archive_path'][len('sources/'):]
        if remote.startswith('S1_dependency_0/'):
            remote = 'SBA-Net/' + remote[len('S1_dependency_0/'):]
        p = relative_path(base, remote)
        require(p.is_file() and file_hash(p) == row['sha256'], 'Audited source changed since review: ' + str(p))
        result[str(p)] = row['sha256']
    for p in sorted((source_env / 'conda-meta').glob('*')):
        if p.is_file() and p.stat().st_size < 4 * 1024 ** 2:
            result[str(p)] = file_hash(p)
    return result


def verify_signature(signature):
    require(all(Path(p).is_file() and file_hash(p) == h for p, h in signature.items()),
            'An original source/environment metadata file changed during setup; inspect concurrent activity')


def copy_verified(source, destination, expected, root):
    source, destination = Path(source), Path(destination)
    require(source.is_file(), 'Missing copy source: ' + str(source))
    require(within(destination, root) and not destination.is_symlink(), 'Copy destination escapes S2')
    if destination.exists():
        require(destination.is_file() and file_hash(destination) == expected and not os.path.samefile(source, destination), 'Existing S2 asset differs or shares its source: ' + str(destination))
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + '.copy_' + uuid.uuid4().hex[:8])
    import hashlib
    digest = hashlib.sha256()
    before = source.stat()
    try:
        with source.open('rb') as reader, temp.open('xb') as writer:
            for block in iter(lambda: reader.read(1024 * 1024), b''):
                digest.update(block); writer.write(block)
        after = source.stat()
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'Source changed while copying')
        require(digest.hexdigest() == expected, 'Copy source hash differs from accepted evidence: ' + str(source))
        temp.rename(destination)
        require(file_hash(destination) == expected and not os.path.samefile(source, destination), 'Copy is not independent or changed')
    except BaseException:
        if temp.is_file() and within(temp, root):
            temp.unlink()
        raise


def stream_process(args, logpath, cwd=None, env=None):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    environment.pop('PYTHONPATH', None)
    if env:
        environment.update(env)
    with Path(logpath).open('x', encoding='utf-8') as log:
        child = subprocess.Popen(list(map(str, args)), cwd=str(cwd) if cwd else None, env=environment,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in child.stdout:
            print(line, end='', flush=True); log.write(line); log.flush()
        return child.wait()


def extract_snapshot(bundle, root, expected_manifest):
    files = expected_manifest['files']
    for rel, expected in files.items():
        destination = relative_path(root, rel)
        data = bundle.read('payload/' + rel)
        require(sha(data) == expected, 'Bundled source digest differs: ' + rel)
        if destination.exists():
            require(destination.is_file() and not destination.is_symlink() and file_hash(destination) == expected,
                    'Existing S2 file differs; it was not overwritten: ' + rel)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as f:
                f.write(data)
    manifest_path = root / 'provenance/source_manifest.json'
    raw = json.dumps(expected_manifest, ensure_ascii=False, indent=2) + '\n'
    if manifest_path.exists():
        require(json.loads(manifest_path.read_text('utf-8')) == expected_manifest, 'S2 source manifest differs')
    else:
        manifest_path.write_text(raw, encoding='utf-8')


def set_up_git(root, peer):
    if not (root / '.git').exists():
        checked(['git', 'init', str(root)])
        git(root, 'checkout', '-b', BRANCH)
        git(root, 'remote', 'add', 'personal', FETCH_URL)
        git(root, 'remote', 'set-url', '--push', 'personal', PUSH_URL)
        for key in ('user.name', 'user.email'):
            value = git(peer, 'config', '--get', key)
            require(value and '\n' not in value and len(value) < 240, 'Git identity is missing in the existing NAMLab repository')
            git(root, 'config', key, value)
    verify_git_target(root)


def clone_environment(base, root, out, explicit_conda, source_override=None):
    source = Path(source_override) if source_override else base / 'SBA-Net-Swin-S1/envs/swin_tiny_s1'
    target = root / 'envs/swin_s2_namlab'
    require((source / 'conda-meta').is_dir(), 'Expected the audited S1 Conda prefix')
    require(not target.is_symlink() and within(target, root), 'Invalid S2 environment path')
    if not target.exists():
        conda = explicit_conda or os.environ.get('CONDA_EXE') or shutil.which('conda')
        require(conda and Path(conda).is_file(), 'Conda executable was not found; rerun with --conda /absolute/path/to/conda')
        target.parent.mkdir(exist_ok=True)
        print('Cloning the S1 environment OFFLINE with independent copies; source environment is read only.', flush=True)
        args = [conda, 'create', '--yes', '--offline', '--copy', '--prefix', str(target), '--clone', str(source)]
        code = stream_process(args, out / 'conda_clone.log', cwd=root)
        require(code == 0, 'Offline Conda clone failed; no source environment was changed. See conda_clone.log.')
    require((target / 'bin/python').is_file() and (target / 'conda-meta/history').is_file(),
            'An incomplete S2 environment exists. It was not deleted or reused as a valid environment.')
    for relative in ('bin/python', 'lib/python3.10/site-packages/torch/__init__.py'):
        a, b = source / relative, target / relative
        require(a.is_file() and b.is_file() and not os.path.samefile(a, b) and within(b.resolve(), target),
                'The S2 environment still shares a source-environment file: ' + relative)
    # Conda relocates its own files. Repair any pip-created executable shebangs
    # that still name S1, replacing only files inside the new copied prefix.
    changed = []
    old_prefix, new_prefix = str(source).encode(), str(target).encode()
    for p in sorted((target / 'bin').iterdir()):
        if p.is_file() and not p.is_symlink() and p.stat().st_size < 1024 * 1024:
            data = p.read_bytes()
            line, separator, rest = data.partition(b'\n')
            if line.startswith(b'#!' + old_prefix + b'/'):
                replacement = line.replace(old_prefix, new_prefix, 1) + separator + rest
                tmp = p.with_name(p.name + '.relocate_' + uuid.uuid4().hex[:8])
                with tmp.open('xb') as f:
                    f.write(replacement)
                os.chmod(tmp, p.stat().st_mode & 0o7777)
                tmp.replace(p)
                changed.append(p.name)
    write_json(out / 'cloned_entrypoint_relocation.json', {'source_prefix': str(source),
        'target_prefix': str(target), 'pip_shebangs_relocated_in_target_only': changed})
    code = stream_process([target / 'bin/python', '-I', '-B', root / 'probe_s2_environment.py'],
                          out / 'environment_probe.log', cwd=root)
    require(code == 0, 'Independent environment probe failed; do not start GPU work')
    return target / 'bin/python'


def freeze_inputs(base, root, out):
    accepted = json.loads((root / 'provenance/accepted_cpu_check.json').read_text('utf-8'))
    report_path = relative_path(base, accepted['cpu_report_relative'])
    require(report_path.is_file() and file_hash(report_path) == accepted['cpu_report_sha256'],
            'Cannot find the exact passed CPU check report; keep its original S2-readonly-audits directory')
    report = json.loads(report_path.read_text('utf-8'))
    require(report['state'] == 'passed' and report['images_checked'] == report['caches_verified'] == 1400 and
            report['identical_sample_pairs'] == 5600 and report['selected_hierarchy_pairs_checked'] == 2800,
            'CPU input/cache acceptance is incomplete')
    old = json.loads((root / 'provenance/s1_inputs.json').read_text('utf-8'))
    run_config = json.loads((root / 'provenance/s1_run_config.json').read_text('utf-8'))
    prep_lock = json.loads((root / 'provenance/preparation.lock.json').read_text('utf-8'))
    prep = Path(prep_lock['server_run'])
    require(within(prep, base / 'SBA-Net-NAMLab') and prep.is_dir(), 'Unexpected NAMLab preparation path')
    metadata = {}
    for name, item in prep_lock['metadata'].items():
        source = prep / name
        require(source.is_file() and file_hash(source) == item['sha256'], 'Accepted preparation metadata changed: ' + name)
        copy_verified(source, root / 'cache/preparation' / name, item['sha256'], root)
        metadata[name] = json.loads(source.read_text('utf-8'))
    records = metadata['per_image.json']
    require(len(records) == 1400 and len({r['image_id'] for r in records}) == 1400, 'Expected 1400 unique preparation IDs')
    train = Path(run_config['paths']['train_set'])
    mean = Path(run_config['paths']['mean_std'])
    boundary = Path(run_config['paths']['boundary_dir'])
    require(within(train, base) and within(mean, base) and within(boundary, base / 'SBA-Net-Swin-S1'), 'Unexpected audited input path')
    require(file_hash(train.parent / 'train.txt') == old['manifest_sha256'] and file_hash(mean) == old['mean_std_sha256'],
            'S1 split/normalization changed')
    import hashlib
    boundary_total = hashlib.sha256()
    for index, row in enumerate(sorted(records, key=lambda r: r['image_id']), 1):
        sid = row['image_id']
        require(len(sid) == 4 and sid.isdigit(), 'Unexpected training ID')
        for kind, suffix in (('image', '.jpg'), ('scribble', '.png'), ('gray', '.png')):
            source = train / kind / (sid + suffix)
            require(source.is_file() and file_hash(source) == row['input_sha256'][kind], 'Shared S1 dataset changed: ' + str(source))
        copy_verified(boundary / (sid + '.png'), root / 'frozen_supervision/boundary' / (sid + '.png'),
                      row['input_sha256']['boundary'], root)
        copy_verified(prep / 'targets' / (sid + '.npz'), root / 'cache/region_targets' / (sid + '.npz'), row['cache_sha256'], root)
        boundary_total.update((sid + '.png').encode()); boundary_total.update(b'\0')
        boundary_total.update(bytes.fromhex(row['input_sha256']['boundary']))
        if index == 1 or index % 250 == 0 or index == len(records):
            print('Frozen S2 inputs: {}/1400'.format(index), flush=True)
    require(boundary_total.hexdigest() == old['boundary_sha256'] == accepted['s1_boundary_sha256'], 'Frozen boundary bank differs')
    weights = {}
    for name, expected in old['weights'].items():
        relative = 'assets/weights/' + name
        copy_verified(base / 'SBA-Net-Swin-S1/cache/weights' / name, root / relative, expected, root)
        weights[relative] = expected
    write_json(root / 'provenance/assets.json', {'weights': weights,
        'boundary_sha256': boundary_total.hexdigest(), 'boundary_count': 1400, 'region_cache_count': 1400,
        'supervision_policy': 'Physical S2 copies; shared images/scribbles/gray are read only. No dense GT.'})
    write_json(root / 'provenance/local_inputs.json', {'train_set': str(train), 'mean_std': str(mean),
        'boundary_dir': str(root / 'frozen_supervision/boundary'), 'region_cache': str(root / 'cache/region_targets'),
        'manifest_sha256': old['manifest_sha256'], 'mean_std_sha256': old['mean_std_sha256']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('/home/data2/XintongHu'))
    parser.add_argument('--conda', help='Absolute Conda executable path only if CONDA_EXE is unavailable')
    parser.add_argument('--skip-check', action='store_true', help='Prepare only; no GPU work')
    args = parser.parse_args()
    base = args.base.resolve()
    require(base.is_dir(), 'Base directory does not exist')
    reports = base / 'S2-install-reports'
    require(not reports.is_symlink() and reports.resolve().parent == base, 'Invalid standalone setup report directory')
    reports.mkdir(exist_ok=True)
    out = reports / ('install_' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + uuid.uuid4().hex[:8])
    out.mkdir(exist_ok=False)
    print('S2_SETUP_REPORT_DIRECTORY=' + str(out), flush=True)
    status = {'state': 'preparing', 'started_at': now(), 'training_started': False,
              'optimizer_updates': 0, 'original_projects_written': False, 'github_sync_performed': False}
    signature = None
    code = 0
    try:
        require(sys.platform.startswith('linux'), 'Run this package on the Linux experiment server')
        root = base / TARGET
        require(not root.is_symlink() and root.resolve().parent == base and root.name == TARGET, 'Invalid S2 destination')
        with zipfile.ZipFile(sys.argv[0]) as bundle:
            source_manifest = json.loads(bundle.read('source_manifest.json'))
            bundle_id = sha(json.dumps(source_manifest, sort_keys=True).encode())
            origins = json.loads(bundle.read('payload/provenance/source_origins.json'))
            source_env = base / 'SBA-Net-Swin-S1/envs/swin_tiny_s1'
            signature = protected_signature(base, origins, source_env)
            peer = base / 'SBA-Net-NAMLab'
            require(git(peer, 'remote', 'get-url', '--push', 'personal') == PUSH_URL,
                    'Current NAMLab personal remote does not match the audited personal repository')
            accepted = json.loads(bundle.read('payload/provenance/accepted_cpu_check.json'))
            received = relative_path(base, accepted['cpu_report_relative'])
            require(received.is_file() and file_hash(received) == accepted['cpu_report_sha256'], 'Exact passed CPU report not found')
            owner = root / 'provenance/install_owner.json'
            if root.exists():
                require(root.is_dir() and owner.is_file(), 'S2 destination already exists and is not owned by this installer; nothing was overwritten')
                require(json.loads(owner.read_text('utf-8')).get('bundle_id') == bundle_id, 'Existing S2 belongs to a different package')
            else:
                require(shutil.disk_usage(base).free >= 20 * 1024 ** 3, 'At least 20 GiB free is required for the independent environment/assets')
                root.mkdir(exist_ok=False)
                write_json(owner, {'bundle_id': bundle_id, 'target': str(root), 'created_at': now()})
            import fcntl
            locks = root / 'locks'
            require(not locks.is_symlink(), 'Invalid S2 lock directory')
            locks.mkdir(exist_ok=True)
            with (locks / 'install.lock').open('a+') as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError('Another S2 install is running; no process was stopped')
                extract_snapshot(bundle, root, source_manifest)
                set_up_git(root, peer)
                status['target'] = str(root)
                status['phase'] = 'freeze_verified_inputs'
                write_json(out / 'status.json', status)
                freeze_inputs(base, root, out)
                status['phase'] = 'clone_independent_environment'
                write_json(out / 'status.json', status)
                python = clone_environment(base, root, out, args.conda)
                generated = ['provenance/assets.json', 'provenance/local_inputs.json',
                             'environment/runtime.json', 'environment/requirements-cloned.txt']
                write_json(root / 'provenance/generated_manifest.json', {'files': {n: file_hash(root / n) for n in generated}})
                source_guard(root)
                verify_signature(signature)
                status['source_commit'] = commit_source(root)
                status['source_branch'] = BRANCH
                status['personal_push'] = PUSH_URL
                status['independent_environment_ready'] = True
                if args.skip_check:
                    status.update(state='prepared_check_not_run', phase='complete')
                else:
                    status['phase'] = 'fresh_gpu_gate_and_batch_check'
                    write_json(out / 'status.json', status)
                    result = stream_process([python, '-I', '-B', root / 'run_s2_check.py'], out / 'check_launcher.log', cwd=root)
                    latest = json.loads((root / 'runs/latest_check.json').read_text('utf-8')) if (root / 'runs/latest_check.json').exists() else {}
                    status['check_result'] = latest
                    if latest.get('run') and within(latest['run'], root / 'runs'):
                        run = Path(latest['run'])
                        for p in run.iterdir():
                            if p.is_file() and p.suffix in ('.json', '.txt', '.log') and p.stat().st_size < 8 * 1024 ** 2:
                                destination = out / 'batch_check' / p.name
                                destination.parent.mkdir(exist_ok=True)
                                shutil.copyfile(p, destination)
                    if result == 3 and latest.get('state') == 'waiting_for_idle_gpu':
                        status['state'] = 'prepared_waiting_for_idle_gpu'
                    else:
                        require(result == 0 and latest.get('state') == 'passed', 'The disposable S2 batch check failed; see the enclosed batch_check reports')
                        status['state'] = 'prepared_batch_check_passed'
                    status['phase'] = 'complete'
                verify_signature(signature)
                status['audited_original_sources_and_environment_metadata_unchanged'] = True
    except Exception as e:
        status.update(state='failed', error='{}: {}'.format(type(e).__name__, e), traceback=traceback.format_exc())
        code = 2
    finally:
        if signature is not None:
            try:
                verify_signature(signature)
                status['audited_original_sources_and_environment_metadata_unchanged'] = True
            except Exception as e:
                status.update(state='failed', original_signature_check_error=str(e))
                code = 2
        status['finished_at'] = now()
        write_json(out / 'status.json', status)
        summary = 'S2 INSTALL/CHECK: ' + status['state'] + '\nTraining started: False\nOptimizer updates: 0\nGitHub sync: False\n'
        if 'error' in status:
            summary += 'ERROR: ' + status['error'] + '\n'
        summary += 'Return the result ZIP for review. Do not start formal training from this installer.\n'
        (out / 'SUMMARY.txt').write_text(summary, encoding='utf-8')
        result_zip = report_zip(out)
        print(summary, flush=True)
        print('S2_INSTALL_RESULT_ZIP=' + str(result_zip), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
