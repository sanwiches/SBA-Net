"""Shared validation; importing this module does not import torch or touch CUDA."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def safe_child(parent, relative):
    parent = Path(parent).resolve()
    result = (parent / relative).resolve()
    if result == parent or parent not in result.parents:
        raise ValueError('Path must be inside the independent experiment: ' + str(result))
    return result


def fresh_run(mode):
    parent = ROOT / 'runs/d1'
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = safe_child(parent, mode + '_' + stamp + '_' + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    return run


def config(path):
    cfg = read_json(path)
    expected = dict(model='SSBANet_MiT_B1', backbone='mit_b1_spatialpath', seed=10,
                    input_size=352, batch_size=4, epochs=80, save_from_epoch=20,
                    checkpoint_epoch=80, train_count=1400, test_count=600, num_workers=0)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError('Frozen first experiment differs: ' + key)
    if cfg['optimizer'] != dict(name='adam', lr=1e-4, weight_decay=5e-4):
        raise ValueError('Optimizer differs')
    if cfg['scheduler'] != dict(name='exponential', gamma=0.9, step_after_saved_epoch=True):
        raise ValueError('Scheduler differs')
    if cfg['cudnn'] != dict(benchmark=True, deterministic=False):
        raise ValueError('cuDNN policy differs')
    weights = {'B1': [0, 0, 0], 'R1': [0.10, 0.15, 0.25]}
    if cfg.get('group') not in weights or cfg.get('region_weights') != weights[cfg['group']]:
        raise ValueError('Group/region weights differ')
    return cfg


def base_guard():
    for name, expected in read_json(ROOT / 'provenance/d1/references.lock.json').items():
        if digest(ROOT / name) != expected:
            raise ValueError('Reviewed reference script changed: ' + name)
    lock = read_json(ROOT / 'provenance/d1/base_sources.lock.json')
    for name, expected in lock['sources'].items():
        if digest(safe_child(ROOT, name)) != expected:
            raise ValueError('Frozen baseline/NAMLab file changed: ' + name)
    return lock


def model_guard():
    manifest_path = ROOT / 'provenance/d1/mit_sources.lock.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('Existing MiT implementation not imported. Run python -B -m d1.prepare on the server.')
    lock = read_json(manifest_path)
    directory = ROOT / 'vendor/mit_source'
    found = {p.relative_to(directory).as_posix() for p in directory.rglob('*.py')}
    if found != set(lock['sources']):
        raise ValueError('MiT model source file set changed')
    for name, expected in lock['sources'].items():
        file = safe_child(directory, name)
        if file.is_symlink() or digest(file) != expected:
            raise ValueError('MiT source changed: ' + name)
    return lock


def preparation(cfg, verify_files=True):
    lock = read_json(ROOT / 'provenance/namlab/preparation_20261204.lock.json')
    prep = Path(cfg['preparation_run'])
    if str(prep) != lock['server_run'] or prep.is_symlink():
        raise ValueError('Use the reviewed original preparation run')
    raw = {}
    for name in ('summary.json', 'config.json', 'per_image.json'):
        expected = lock['metadata'][name]['sha256']
        if digest(prep / name) != expected:
            raise ValueError('Preparation metadata changed: ' + name)
        raw[name] = read_json(prep / name)
    records = {row['image_id']: row for row in raw['per_image.json']}
    if len(records) != 1400 or raw['summary.json']['state'] != 'completed':
        raise ValueError('Incomplete preparation')
    spec_path = ROOT / 'provenance/namlab/server_inputs_20261204.lock.json'
    if raw['config.json']['input_lock_sha256'] != digest(spec_path):
        raise ValueError('Preparation input provenance changed')
    spec = read_json(spec_path)
    if verify_files:
        from namlab.check_runtime import validate_input_files
        validate_input_files(spec, records, prep)
    if digest(cfg['pretrained']) != cfg['pretrained_sha256']:
        raise ValueError('MiT ImageNet initialization file changed')
    return spec, records, prep


def gpu_guard():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible.startswith('GPU-') or ',' in visible:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one authorized GPU UUID before running.')
    command = ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits']
    rows = [line.split(',') for line in subprocess.check_output(command, text=True).splitlines() if line.strip()]
    matching = [list(map(str.strip, row)) for row in rows if row[1].strip() == visible]
    if len(matching) != 1:
        raise RuntimeError('Requested GPU UUID not found')
    row = matching[0]
    if row[0] == '2':
        raise RuntimeError('Physical GPU 2 is excluded by the existing MiT experiment policy')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    occupied = any(line.split(',')[0].strip() == visible for line in apps.splitlines() if line.strip())
    if int(row[2]) < 22528 or int(row[3]) != 0 or occupied:
        raise RuntimeError('Requested GPU is busy or has less than 22 GiB free')
    return dict(index=int(row[0]), uuid=visible, free_mib=int(row[2]))


def code_state():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()
    return {'commit': git('rev-parse', 'HEAD'), 'status': git('status', '--porcelain'),
            'branch': git('branch', '--show-current')}


def fingerprint(items):
    h = hashlib.sha256()
    for name, value in items:
        array = value.detach().cpu().contiguous().numpy()
        for piece in (name, str(array.dtype), str(array.shape)):
            h.update(piece.encode('utf-8'))
        h.update(array.tobytes())
    return h.hexdigest()


def environment_record():
    import importlib
    result = {'python': sys.version, 'executable': sys.executable, 'prefix': sys.prefix,
              'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'modules': {}}
    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'cv2', 'PIL', 'yaml', 'tensorboard'):
        mod = importlib.import_module(name)
        result['modules'][name] = {'version': str(getattr(mod, '__version__', 'unknown')), 'file': mod.__file__}
    return result


def implementation_digest():
    paths = sorted((ROOT / 'd1').glob('*.py')) + [ROOT / 'run_d1.py', ROOT / 'evaluate_d1.py']
    return hashlib.sha256(json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in paths}, sort_keys=True).encode()).hexdigest()


from contextlib import contextmanager

@contextmanager
def project_lock():
    directory = ROOT / 'runs/d1'
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / '.active.lock'
    token = json.dumps({'pid': os.getpid(), 'token': uuid.uuid4().hex})
    try:
        with lock.open('x', encoding='utf-8') as stream:
            stream.write(token)
    except FileExistsError:
        raise RuntimeError('Another D1 operation owns ' + str(lock) + '; inspect its PID before removing a stale lock')
    try:
        yield
    finally:
        if lock.is_file() and lock.read_text(encoding='utf-8') == token:
            lock.unlink()
