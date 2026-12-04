#!/usr/bin/env python3
"""Offline environment snapshot and single-GPU MiT-B1 training launcher.

Upload this file to the experiment project root. Run with --start; --status is
read-only. No package downloads, package upgrades, commits, or pushes occur.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid

ROOT_EXPECTED = Path('/home/data2/XintongHu/SBA-Net_backbone_exp')
BRANCH = 'exp/sbanet-mitb1-spatialpath-20261203'
SYSTEM_PYTHON = '/usr/bin/python3'
ENV_REL = 'environments/mit_b1_py38'
LAUNCH_REL = 'experiments/mitb1_spatialpath/launches'
EXCLUDED_UUID = 'GPU-81cd79f7-4a8d-2a51-bbf8-49601d367c86'
PREFERENCE = (1, 3, 4, 5, 0, 6, 7)
MIN_FREE_MIB = 22528
DISK_RESERVE = 25 * 1024**3
CODE_HASHES = {
    "main_mit_b1.py": "f93226aca5156040384237d674cfd857053a22fee3ed5cd7bfadbe9357c5db3d",
    "tools/mit_training_runtime.py": "f933d3426aa61040eb77f3a64e2f8e8653c3215b6a488fbb11c388e77fe19d78",
    "tools/mit_training_paths.py": "afb057d6538631064425abda1b8b95b1271fa5c424c640eada724ad146bed030",
    "docs/mit_b1_training/expected_inputs.json": "00d7f133313032ebd179943b6a1cc5acfda9a2ecaf158a22241adcea5de275aa"
}

PROBE = r'''
import importlib, json, os, site, sys, sysconfig
from pathlib import Path
modules = {}
for name in ('torch', 'numpy', 'cv2', 'torchvision', 'scipy', 'PIL', 'tensorboard'):
    mod = importlib.import_module(name)
    modules[name] = {'version': str(getattr(mod, '__version__', 'unknown')),
                     'file': str(Path(mod.__file__).resolve())}
from torch.utils.tensorboard import SummaryWriter
print('ENV_JSON:' + json.dumps({'python': list(sys.version_info[:3]),
    'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
    'paths': sys.path, 'sites': site.getsitepackages(),
    'user_site': site.getusersitepackages(), 'user_site_enabled': site.ENABLE_USER_SITE,
    'stdlib': sysconfig.get_path('stdlib'), 'modules': modules,
    'torch_cuda': str(importlib.import_module('torch').version.cuda)}))
'''

GPU_PROBE = r'''
import json, os, sys, torch
assert torch.cuda.device_count() == 1, 'Expected exactly one visible GPU'
assert os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-')
assert ',' not in os.environ['CUDA_VISIBLE_DEVICES']
torch.cuda.set_device(0)
free, total = torch.cuda.mem_get_info(0)
assert free >= 22528 * 1024**2, 'GPU memory no longer sufficient'
print('SINGLE_GPU_VERIFIED:', json.dumps({'python': sys.executable,
    'torch': str(torch.__version__), 'visible_count': 1,
    'uuid': os.environ['CUDA_VISIBLE_DEVICES'], 'device': 'cuda:0',
    'name': torch.cuda.get_device_name(0), 'free_mib': free // 1024**2}), flush=True)
'''


def say(*values):
    print(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),
          *values, flush=True)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def source_sha(path):
    text = Path(path).read_text(encoding='utf-8').replace('\r\n', '\n').rstrip() + '\n'
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def under(root, relative):
    root = Path(root).resolve(strict=True)
    parts = Path(relative).parts
    if Path(relative).is_absolute() or not parts or any(p in ('.', '..') for p in parts):
        raise RuntimeError('Unsafe relative path: ' + str(relative))
    target = root
    for part in parts:
        target = target / part
        if target.is_symlink():
            raise RuntimeError('Symlink output path refused: ' + str(target))
    target.resolve().relative_to(root)
    return target


def inside(path, parent):
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
        return True
    except ValueError:
        return False


def write_new(path, data):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write('\n')


def state(launch, phase, **data):
    current = launch / 'status.json'
    old = json.loads(current.read_text()) if current.exists() else {}
    old.update(data)
    old.update(phase=phase, worker_pid=os.getpid(), updated_at=datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    temporary = launch / ('status.' + uuid.uuid4().hex + '.json')
    write_new(temporary, old)
    os.replace(str(temporary), str(current))
    say('PHASE:', phase)


def source_env():
    # Discover the same packages as the successful /usr/bin/python3 -B run.
    # Keep user-site/PYTHONPATH settings until those packages have been copied.
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    return env


def clean_env(gpu=''):
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'VIRTUAL_ENV',
                'CUDA_VISIBLE_DEVICES', 'SBANET_BOUNDARY_DIR'):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               CUDA_VISIBLE_DEVICES=gpu)
    return env


def capture(command, env=None, cwd=None):
    result = subprocess.run(list(map(str, command)), env=env, cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True, check=False)
    if result.returncode:
        raise RuntimeError('Command failed: {}\n{}\n{}'.format(command[0], result.stdout[-4000:], result.stderr[-4000:]))
    return result.stdout


def probe(python, source=False):
    # Source discovery must precede isolation; target verification remains -I.
    flags = ['-B'] if source else ['-I', '-B']
    output = capture([python] + flags + ['-c', PROBE],
                     env=source_env() if source else clean_env())
    rows = [line[len('ENV_JSON:'):] for line in output.splitlines() if line.startswith('ENV_JSON:')]
    if len(rows) != 1:
        raise RuntimeError('Could not read the environment identity')
    return json.loads(rows[0])


def validate_root(root):
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 8):
        raise RuntimeError('Run on the remote Linux server with /usr/bin/python3 (Python 3.8)')
    if root != ROOT_EXPECTED or root.resolve(strict=True) != ROOT_EXPECTED:
        raise RuntimeError('Only the experiment project root is permitted')
    for rel, expected in CODE_HASHES.items():
        if source_sha(under(root, rel)) != expected:
            raise RuntimeError('Reviewed training file differs: ' + rel)
    sys.path.insert(0, str(root / 'tools'))
    from mit_training_paths import validate_project, validate_static_inputs
    spec = json.loads(under(root, 'docs/mit_b1_training/expected_inputs.json').read_text())
    validate_project(root, spec)
    validate_static_inputs(root, spec, include_frozen=True)
    return spec


def tracked_state(root):
    return [hashlib.sha256(subprocess.check_output(
        ['git', '--no-optional-locks', 'diff', '--binary'] + args, cwd=str(root))).hexdigest()
        for args in ([], ['--cached'])]


def find_running(root):
    found = []
    for item in Path('/proc').iterdir():
        if not item.name.isdigit():
            continue
        try:
            if item.stat().st_uid != os.getuid():
                continue
            args = (item / 'cmdline').read_bytes().split(b'\0')
            decoded = [value.decode(errors='replace') for value in args if value]
            matching = [value for value in decoded if Path(value).name == 'main_mit_b1.py']
            if not matching:
                continue
            if any(value == str(root / 'main_mit_b1.py') for value in matching) or (item / 'cwd').resolve() == root:
                found.append({'pid': int(item.name), 'args': decoded})
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


def package_sources(info):
    sources = []
    for item in info['paths']:
        path = Path(item)
        if path.name in ('site-packages', 'dist-packages') and path.is_dir():
            resolved = path.resolve()
            if resolved not in sources:
                sources.append(resolved)
    if not sources:
        raise RuntimeError('No installed package directories found')
    for name, item in info['modules'].items():
        if not any(inside(item['file'], source) for source in sources):
            raise RuntimeError('Module outside installed package directories: ' + name)
    return sources


def scan_files(source):
    source = Path(source)
    def walk(directory, relative, ancestors):
        resolved = directory.resolve(strict=True)
        if resolved in ancestors:
            raise RuntimeError('Circular package symlink: ' + str(directory))
        ancestors = ancestors | {resolved}
        for child in sorted(directory.iterdir(), key=lambda p: p.name):
            if child.name == '__pycache__':
                continue
            rel = relative / child.name
            if child.is_dir():
                yield from walk(child, rel, ancestors)
            elif child.is_file():
                yield child, rel
            else:
                raise RuntimeError('Unsupported installed package entry: ' + str(child))
    yield from walk(source, Path(), set())


def copy_layer(source, target):
    target.mkdir(exist_ok=False)
    records = {}
    total = 0
    reported = time.monotonic()
    for original, relative in scan_files(source):
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        before = original.stat()
        digest = sha(original)
        shutil.copy2(str(original), str(destination), follow_symlinks=True)
        after = original.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or sha(destination) != digest or sha(original) != digest:
            raise RuntimeError('Package changed while copying: ' + str(original))
        if destination.is_symlink():
            raise RuntimeError('Copied package must not be a symlink')
        if before.st_dev == destination.stat().st_dev and before.st_ino == destination.stat().st_ino:
            raise RuntimeError('Copied package must not be a hard link')
        records[relative.as_posix()] = digest
        total += before.st_size
        if time.monotonic() - reported >= 20:
            say('COPY_PROGRESS:', source, len(records), 'files,', round(total / 1024**3, 2), 'GiB')
            reported = time.monotonic()
    return records


def configure_layers(site_dir, layers):
    # Each complete source site directory remains a separate local layer, keeping
    # precedence and namespace packages. Original .pth files are processed too;
    # the probe below refuses any resulting reference to external packages.
    hook = site_dir / '00_mit_b1_snapshot.pth'
    line = 'import site; ' + '; '.join('site.addsitedir({})'.format(ascii(str(layer))) for layer in layers) + '\n'
    with hook.open('x', encoding='utf-8') as handle:
        handle.write(line)
    return hook


def verify_isolation(info, envdir, source):
    if Path(info['prefix']).resolve() != envdir.resolve() or info['prefix'] == info['base_prefix']:
        raise RuntimeError('Python is not running in the new virtual environment')
    if info['python'] != source['python'] or info['torch_cuda'] != source['torch_cuda']:
        raise RuntimeError('Python/CUDA runtime versions changed')
    for name, item in info['modules'].items():
        if item['version'] != source['modules'][name]['version']:
            raise RuntimeError('Dependency version changed: ' + name)
        if not inside(item['file'], envdir):
            raise RuntimeError('Dependency still uses an external package: ' + name)
    stdlib = Path(source['stdlib']).resolve()
    allowed = {stdlib, stdlib / 'lib-dynload', stdlib.parent / ('python%d%d.zip' % tuple(source['python'][:2]))}
    for value in info['paths']:
        if not value or (Path(value).resolve() not in allowed and not inside(value, envdir)):
            raise RuntimeError('Unexpected external import path: ' + value)


def verify_manifest(envdir, manifest):
    for relative, expected in manifest['files'].items():
        path = under(envdir, relative)
        if not path.is_file() or sha(path) != expected:
            raise RuntimeError('Environment snapshot was modified: ' + relative)
    for layer in manifest['layers']:
        actual = {relative.as_posix() for original, relative in scan_files(under(envdir, layer))}
        prefix = layer + '/'
        expected = {key[len(prefix):] for key in manifest['files'] if key.startswith(prefix)}
        if actual != expected:
            raise RuntimeError('Unexpected package files in the existing snapshot: ' + layer)


def prepare_environment(root):
    envdir = under(root, ENV_REL)
    manifest_path = envdir / 'snapshot_manifest.json'
    if envdir.exists():
        if not manifest_path.is_file():
            raise RuntimeError('Incomplete/existing environment retained; not overwritten: ' + str(envdir))
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('format') != 1 or manifest.get('environment') != str(envdir):
            raise RuntimeError('Unrecognized existing environment')
        verify_manifest(envdir, manifest)
        info = probe(envdir / 'bin/python')
        verify_isolation(info, envdir, manifest['source'])
        say('EXISTING_ENVIRONMENT_VERIFIED:', envdir)
        return envdir, info
    info = probe(SYSTEM_PYTHON, source=True)
    say('SOURCE_ENVIRONMENT:', json.dumps({'user_site': info['user_site'],
        'user_site_enabled': info['user_site_enabled'], 'modules': info['modules']}, sort_keys=True))
    if info['python'][:2] != [3, 8] or info['prefix'] != '/usr':
        raise RuntimeError('Source is not the reviewed system Python 3.8 environment')
    if info['modules']['torch']['version'] != '2.1.2+cu118' or info['modules']['numpy']['version'] != '1.24.1' or info['modules']['cv2']['version'] != '4.12.0':
        raise RuntimeError('Source package versions differ from the passed remote checks')
    sources = package_sources(info)
    size = sum(original.stat().st_size for source in sources for original, relative in scan_files(source))
    free = shutil.disk_usage(str(root)).free
    say('ENVIRONMENT_COPY_PLAN:', [str(p) for p in sources], 'package_GiB=', round(size / 1024**3, 2),
        'free_GiB=', round(free / 1024**3, 2), 'training_reserve_GiB=25')
    if free < size + DISK_RESERVE:
        raise RuntimeError('Insufficient disk for the package snapshot plus 25 GiB training reserve')
    envdir.parent.mkdir(parents=True, exist_ok=True)
    envdir.mkdir(exist_ok=False)
    # No ensurepip, pip install, downloads, upgrades, or system-site-packages.
    capture([SYSTEM_PYTHON, '-I', '-B', '-m', 'venv', '--copies', '--without-pip', envdir], env=clean_env())
    site_dir = envdir / 'lib/python3.8/site-packages'
    if not site_dir.is_dir():
        raise RuntimeError('venv did not create the expected private site-packages')
    config = envdir / 'pyvenv.cfg'
    if 'include-system-site-packages = false' not in config.read_text().lower():
        raise RuntimeError('System site-packages must be disabled')
    layers_parent = site_dir / '_snapshot_layers'
    layers_parent.mkdir(exist_ok=False)
    files = {config.relative_to(envdir).as_posix(): sha(config), 'bin/python': sha(envdir / 'bin/python')}
    layers = []
    for index, source in enumerate(sources):
        layer = layers_parent / ('%02d' % index)
        say('COPY_LAYER:', source, '->', layer)
        records = copy_layer(source, layer)
        layers.append(layer)
        for name, digest in records.items():
            files[layer.relative_to(envdir).as_posix() + '/' + name] = digest
    hook = configure_layers(site_dir, layers)
    files[hook.relative_to(envdir).as_posix()] = sha(hook)
    new_info = probe(envdir / 'bin/python')
    verify_isolation(new_info, envdir, info)
    manifest = {'format': 1, 'environment': str(envdir), 'source': info,
                'copied_sources': list(map(str, sources)), 'files': files,
                'layers': [p.relative_to(envdir).as_posix() for p in layers],
                'policy': 'independent package copies; no hard links; system-site-packages=false; no package installation'}
    write_new(manifest_path, manifest)
    say('INDEPENDENT_ENVIRONMENT_PASS:', json.dumps(new_info['modules'], sort_keys=True))
    return envdir, new_info


def gpu_snapshot():
    raw = capture(['nvidia-smi', '--query-gpu=index,uuid,name,memory.free,utilization.gpu',
                   '--format=csv,noheader,nounits'])
    rows = []
    for parts in csv.reader(raw.splitlines(), skipinitialspace=True):
        if len(parts) != 5:
            raise RuntimeError('Cannot safely parse nvidia-smi GPU state')
        index, uid, name, free, util = [part.strip() for part in parts]
        rows.append({'index': int(index), 'uuid': uid, 'name': name,
                     'free_mib': int(free), 'utilization': int(util)})
    apps = capture(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'])
    busy = set()
    for parts in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not parts:
            continue
        if len(parts) != 2 or not parts[0].strip().startswith('GPU-') or not parts[1].strip().isdigit():
            raise RuntimeError('Cannot safely parse GPU compute processes')
        busy.add(parts[0].strip())
    for row in rows:
        row['has_compute_process'] = row['uuid'] in busy
    return rows


def eligible(row):
    return (row['index'] != 2 and row['uuid'] != EXCLUDED_UUID and
            row['uuid'].startswith('GPU-') and 'RTX 3090' in row['name'] and
            row['free_mib'] >= MIN_FREE_MIB and row['utilization'] == 0 and not row['has_compute_process'])


def pick_gpu(snapshots):
    if len(snapshots) != 3:
        raise RuntimeError('Three consecutive GPU samples are required')
    common = set.intersection(*[{row['uuid'] for row in snapshot if eligible(row)} for snapshot in snapshots])
    candidates = [row for row in snapshots[-1] if row['uuid'] in common]
    if not candidates:
        raise RuntimeError('No idle RTX 3090 with >=22 GiB free outside GPU 2; training not started')
    return min(candidates, key=lambda row: (PREFERENCE.index(row['index']) if row['index'] in PREFERENCE else 99,
                                           -row['free_mib'], row['index']))


def sample_gpu():
    samples = []
    for index in range(3):
        samples.append(gpu_snapshot())
        if index < 2:
            time.sleep(1)
    return samples


def run_child(command, root, env):
    say('RUN:', ' '.join(map(str, command)))
    subprocess.run(list(map(str, command)), cwd=str(root), env=env, stdin=subprocess.DEVNULL, check=True)


def command_for(python, root, mode, name):
    if mode not in ('check', 'train') or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        raise ValueError('Invalid run request')
    return [str(python), '-I', '-B', '-u', str(root / 'main_mit_b1.py'),
            '--mode', mode, '--device', 'cuda:0', '--batch-size', '4', '--run-name', name]


def worker(root, launch, lock_fd):
    import fcntl
    lock_path = under(root, LAUNCH_REL + '/isolated_training.lock')
    if os.fstat(lock_fd).st_ino != lock_path.stat().st_ino or os.fstat(lock_fd).st_dev != lock_path.stat().st_dev:
        raise RuntimeError('Invalid inherited training lock')
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = json.loads((launch / 'launch.json').read_text())
    before = tracked_state(root)
    try:
        validate_root(root)
        if find_running(root):
            raise RuntimeError('Another MiT process is already running for this project')
        state(launch, 'copying_environment')
        envdir, info = prepare_environment(root)
        if tracked_state(root) != before:
            raise RuntimeError('Tracked project changes differ after environment preparation')
        state(launch, 'environment_verified', environment=str(envdir), versions=info['modules'])
        gpu = pick_gpu(sample_gpu())
        say('SELECTED_PHYSICAL_GPU:', json.dumps(gpu), '| GPU 2 EXCLUDED')
        env = clean_env(gpu['uuid'])
        env['VIRTUAL_ENV'] = str(envdir)
        env['PATH'] = str(envdir / 'bin') + os.pathsep + env.get('PATH', '')
        python = envdir / 'bin/python'
        state(launch, 'checking_real_batch', gpu=gpu)
        run_child([python, '-I', '-B', '-u', '-c', GPU_PROBE], root, env)
        run_child(command_for(python, root, 'check', identity['check_name']), root, env)
        check = json.loads(under(root, 'experiments/mitb1_spatialpath/runs/' + identity['check_name'] + '/real_batch_check.json').read_text())
        if check.get('status') != 'pass' or check.get('optimizer_updates') != 0 or not check.get('learnable_parameters_unchanged'):
            raise RuntimeError('New-environment real-batch verification did not pass')
        resolved = json.loads(under(root, 'experiments/mitb1_spatialpath/runs/' + identity['check_name'] + '/config/resolved.json').read_text())
        training_cfg = resolved['resolved_cfg']['TRAIN']
        if any(training_cfg.get(key) != value for key, value in
               [('EPOCHS', 80), ('BATCH_SIZE', 4), ('TRAIN_IMG_SIZE', 352)]):
            raise RuntimeError('Training configuration differs from 80 epochs / batch 4 / size 352')
        time.sleep(2)
        # The check subprocess has exited. Refuse a card occupied in the meantime.
        snapshots = sample_gpu()
        if not all(any(row['uuid'] == gpu['uuid'] and eligible(row) for row in sample) for sample in snapshots):
            raise RuntimeError('Selected GPU is no longer idle; no training was started')
        if find_running(root):
            raise RuntimeError('Another project process appeared before training')
        validate_root(root)
        state(launch, 'training', train_run=str(root / 'experiments/mitb1_spatialpath/runs' / identity['train_name']))
        run_child(command_for(python, root, 'train', identity['train_name']), root, env)
        done = json.loads(under(root, 'experiments/mitb1_spatialpath/runs/' + identity['train_name'] + '/train_complete.json').read_text())
        if done.get('status') != 'complete' or done.get('epochs') != 80:
            raise RuntimeError('Training exited without the expected 80-epoch completion record')
        state(launch, 'complete', epochs=80)
    except BaseException as error:
        state(launch, 'failed', error=str(error), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        os.close(lock_fd)


def start(root):
    import fcntl
    validate_root(root)
    running = find_running(root)
    if running:
        raise RuntimeError('Project already has a running MiT process: ' + json.dumps(running))
    parent = under(root, LAUNCH_REL)
    parent.mkdir(parents=True, exist_ok=True)
    lock_path = under(root, LAUNCH_REL + '/isolated_training.lock')
    lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        raise RuntimeError('Another environment/training worker already holds the project lock')
    china = datetime.timezone(datetime.timedelta(hours=8))
    token = datetime.datetime.now(china).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    launch = under(root, LAUNCH_REL + '/isolated_' + token)
    launch.mkdir(exist_ok=False)
    identity = {'root': str(root), 'environment': str(root / ENV_REL),
                'train_name': 'train_isolated_' + token, 'check_name': 'check_isolated_' + token,
                'excluded_index': 2, 'excluded_uuid': EXCLUDED_UUID,
                'gpu_preference': list(PREFERENCE), 'batch_size': 4, 'epochs': 80}
    write_new(launch / 'launch.json', identity)
    log = launch / 'worker.log'
    try:
        with log.open('xb') as handle:
            process = subprocess.Popen([SYSTEM_PYTHON, '-I', '-B', '-u', str(Path(__file__).resolve()),
                                        '--worker', launch.name, '--lock-fd', str(lock_fd)],
                                       cwd=str(root), env=source_env(), stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                                       pass_fds=(lock_fd,))
        write_new(launch / 'pid.json', {'pid': process.pid})
        print('BACKGROUND_WORKER_STARTED:', process.pid)
        print('LAUNCH_DIRECTORY:', launch)
        print('ENVIRONMENT:', root / ENV_REL)
        print('EXCLUDED_PHYSICAL_GPU: 2')
        print('LOG:', log)
        print('Training starts automatically only after the environment and real-batch checks pass.')
        print('Status: /usr/bin/python3 -B ./start_mit_b1_isolated.py --status')
    finally:
        os.close(lock_fd)


def status(root):
    parent = under(root, LAUNCH_REL)
    launches = sorted((p for p in parent.glob('isolated_*') if p.is_dir() and not p.is_symlink()),
                      key=lambda p: p.name, reverse=True)
    if not launches:
        print('No isolated-environment launch found')
        return
    launch = launches[0]
    print('LAUNCH_DIRECTORY:', launch)
    for name in ('pid.json', 'status.json'):
        item = under(launch, name)
        if item.is_file():
            print(name + ':', item.read_text())
    log = under(launch, 'worker.log')
    if log.is_file():
        with log.open('rb') as handle:
            handle.seek(max(0, log.stat().st_size - 16000))
            tail = handle.read().decode(errors='replace').splitlines()[-18:]
        print('LATEST_LOG:')
        print('\n'.join(tail))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--start', action='store_true')
    action.add_argument('--status', action='store_true')
    action.add_argument('--worker', help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if root != ROOT_EXPECTED or root.resolve(strict=True) != ROOT_EXPECTED:
        raise RuntimeError('Upload this script to ' + str(ROOT_EXPECTED))
    os.chdir(str(root))
    if args.start:
        start(root)
    elif args.status:
        status(root)
    else:
        if args.lock_fd is None or not re.fullmatch(r'isolated_[A-Za-z0-9_]+', args.worker):
            parser.error('Invalid internal worker request')
        worker(root, under(root, LAUNCH_REL + '/' + args.worker), args.lock_fd)


if __name__ == '__main__':
    main()
