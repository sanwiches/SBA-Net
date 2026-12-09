"""Stdlib-only guards shared by the isolated S2 installer and GPU check launcher."""
import csv
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
import uuid
import zipfile

TARGET = 'SBA-Net-Swin-S2-NAMLab-NoCoarse'
BRANCH = 'exp/swin-s2-nocoarse-20261209'
PUSH_URL = 'git@github-sbanet:sanwiches/SBA-Net.git'
FETCH_URL = 'https://github.com/sanwiches/SBA-Net.git'
EXCLUDED_ROOTS = {'envs', 'assets', 'cache', 'frozen_supervision', 'runs', 'setup_runs', 'locks', '.git'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def within(p, root):
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except (OSError, ValueError, RuntimeError):
        return False


def relative_path(root, value):
    p = PurePosixPath(value)
    require(not p.is_absolute() and '..' not in p.parts and bool(p.parts), 'Invalid relative path: ' + value)
    out = Path(root).joinpath(*p.parts)
    require(within(out, root), 'Path escapes expected root: ' + str(out))
    return out


def project_root(value):
    p = Path(value).absolute()
    require(p.name == TARGET and not p.is_symlink(), 'Expected the independent ' + TARGET + ' directory')
    require(p.resolve() == p, 'S2 path must not resolve through another project')
    return p


def write_json(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp_' + uuid.uuid4().hex[:8])
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    tmp.replace(p)


def command(args, cwd=None, env=None, timeout=20):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    if env:
        environment.update(env)
    p = subprocess.run(list(map(str, args)), cwd=str(cwd) if cwd else None,
        env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False, shell=False)
    return {'argv': list(map(str, args)), 'returncode': p.returncode,
            'stdout': p.stdout.decode('utf-8', 'replace'), 'stderr': p.stderr.decode('utf-8', 'replace')}


def checked(args, **kwargs):
    result = command(args, **kwargs)
    require(result['returncode'] == 0, 'Command failed: ' + ' '.join(result['argv']) + '\n' + result['stderr'][-6000:])
    return result['stdout'].strip()


def git(root, *args):
    return checked(['git', '--no-optional-locks', '-c', 'core.fsmonitor=false', '-C', root, *args])


def source_guard(root):
    manifest = json.loads((root / 'provenance/source_manifest.json').read_text('utf-8'))
    for name, expected in manifest['files'].items():
        p = relative_path(root, name)
        require(p.is_file() and not p.is_symlink() and file_hash(p) == expected, 'S2 source changed: ' + name)
    generated = root / 'provenance/generated_manifest.json'
    if generated.exists():
        for name, expected in json.loads(generated.read_text('utf-8'))['files'].items():
            p = relative_path(root, name)
            require(p.is_file() and not p.is_symlink() and file_hash(p) == expected, 'Generated S2 dependency/input record changed: ' + name)
    return manifest


def gpu_sample():
    result = {'at': now()}
    for key, query in (('devices', '--query-gpu=index,uuid,name,memory.used,memory.free,utilization.gpu'),
                       ('processes', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory')):
        try:
            result[key] = command(['nvidia-smi', query, '--format=csv,noheader,nounits'], timeout=8)
        except (OSError, subprocess.TimeoutExpired) as e:
            result[key] = {'returncode': None, 'error': str(e)}
    return result


def idle_gpus(snapshot):
    a, b = snapshot['devices'], snapshot['processes']
    if a.get('returncode') != 0 or b.get('returncode') != 0:
        return {}
    busy = {r[0].strip() for r in csv.reader(io.StringIO(b.get('stdout', ''))) if r}
    eligible = {}
    for row in csv.reader(io.StringIO(a.get('stdout', ''))):
        try:
            index, ident = int(row[0]), row[1].strip()
            used, free, util = float(row[3]), float(row[4]), float(row[5])
            if index in (2, 3, 4, 5) and ident not in busy and used < 256 and free >= 23000 and util == 0:
                eligible[index] = {'index': index, 'uuid': ident, 'name': row[2].strip(), 'free_mib': free}
        except (ValueError, IndexError):
            pass
    return eligible


def select_idle(samples, requested=None):
    eligible = [idle_gpus(s) for s in samples]
    shared = set.intersection(*(set(e) for e in eligible)) if eligible else set()
    if requested is not None:
        require(requested in (2, 3, 4, 5), 'Only physical GPUs 2-5 are allowed; GPU1 is excluded')
        shared &= {requested}
    for i in sorted(shared):
        if len({e[i]['uuid'] for e in eligible}) == 1:
            return eligible[-1][i]
    return None


def fresh_run(root, parent_name, prefix):
    require(parent_name in ('runs', 'setup_runs'), 'Unexpected run output scope')
    parent = root / parent_name
    require(not parent.is_symlink() and within(parent, root), 'Invalid run output parent')
    parent.mkdir(exist_ok=True)
    out = parent / (prefix + '_' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:8])
    out.mkdir(exist_ok=False)
    return out


def report_zip(run):
    result = run.with_suffix('.zip')
    with zipfile.ZipFile(result, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.rglob('*')):
            if 'matplotlib' not in p.relative_to(run).parts and p.is_file() and not p.is_symlink() and p.suffix in ('.json', '.txt', '.log') and p.stat().st_size <= 8 * 1024 ** 2:
                z.write(p, p.relative_to(run).as_posix())
    return result


def verify_git_target(root):
    require(Path(git(root, 'rev-parse', '--show-toplevel')).resolve() == root.resolve(), 'Unexpected Git root')
    require(git(root, 'branch', '--show-current') == BRANCH, 'Unexpected target branch')
    require(git(root, 'remote', 'get-url', '--push', 'personal') == PUSH_URL, 'Unexpected personal push URL')
    require(git(root, 'remote', 'get-url', 'personal') == FETCH_URL, 'Unexpected personal fetch URL')


def commit_source(root):
    verify_git_target(root)
    # All named directories contain only source, small configs, provenance and dependency records.
    names = ['.gitignore', 'README.md', 'src', 'configs', 'provenance', 'environment', 'docs']
    names += [p.name for p in root.glob('*.py')]
    for name in names:
        require((root / name).exists() and within(root / name, root), 'Missing source item: ' + name)
    git(root, 'add', '--', *names)
    staged = [n for n in git(root, 'diff', '--cached', '--name-only', '-z').split('\0') if n]
    for value in staged:
        p = relative_path(root, value)
        require(PurePosixPath(value).parts[0] not in EXCLUDED_ROOTS and
                p.suffix.lower() not in ('.pth', '.pt', '.npz', '.mat', '.png', '.jpg', '.zip', '.pyz') and
                p.stat().st_size < 2 * 1024 ** 2, 'Non-source item would be committed: ' + value)
    if staged:
        git(root, 'commit', '-m', 'Add isolated Swin-S2 NAMLab sources and reproducible check')
    return git(root, 'rev-parse', 'HEAD')
