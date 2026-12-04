#!/usr/bin/env python3
"""Evaluate the completed MiT-B1 run on test600; preserve the baseline project."""
import argparse
import csv
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path('/home/data2/XintongHu/SBA-Net_backbone_exp')
ORIGINAL = Path('/home/data2/XintongHu/SBA-Net')
RUN_REL = 'experiments/mitb1_spatialpath/runs/train_isolated_20261204_140430_7eaa61a6'
OUT_REL = RUN_REL + '/evaluations'
ENV_PYTHON = ROOT / 'environments/mit_b1_py38/bin/python'
TEST_REL = 'datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR/test'
BASE_REL = 'results/sbanet_s_eor_normfix_tf030_20261203_061450/train_20261203_065536_retry/evaluation_test600_20261203'
CHECKPOINT_SHA = 'fb4d0440a478efb8613c68d7a914c2cbfd693904bc7da4c5f0f2521da81d768e'
BASE_METRICS_SHA = 'b705a7b484f03bf1d8b4df0398878d5d0d6b7f58b4c9e7df48b99d5c86c8fafb'
LAUNCHER_SHA = 'a74ab8faedc4324a5d82580c1416951fa3d4eabd5c351105af7dfcf7d65b1245'
DATA_HASHES = {'image': '20abdde69f397d1fcedf2ca72b66ca9688bd3f782c1979965e7fa081aedea253',
               'gt': '85ffb2a32b3319bab624adce8788e2b1868abb9fad51a48a964858db56785b94'}
SOURCE_HASHES = {'core/data/data_loader_fetch4.py': 'ce4897e0e977abab1fb4bf6587c05666088e37270558b367d7e87ac931c768ba',
    'core/inference/infer_SSBANet_vgg16.py': 'afc4f9769ce7895fc4c1155de70ee9868cfee320cb2b7d1000090b6373e061f5',
    'config/config.py': 'ebe2cdcdc6ef63db31f42e9ef638f3458438265c674af0fdd2a575a24ff84fa5'}
EXPECTED_VERSIONS = {'pysodmetrics': '1.6.2', 'numpy': '1.24.4', 'scipy': '1.10.1',
                     'Pillow': '9.5.0', 'opencv': '4.8.1'}
RUNTIME_SOURCES = tuple(SOURCE_HASHES) + ('model/backbone/MiT_B1.py',
    'model/backbone/SBAFeatureAdapter.py', 'model/backbone/SpatialPath.py',
    'model/networks/SSBANet_MiT_B1.py', 'model/modules/model_libs.py',
    'core/data/transform4cv2_fetch1.py', 'core/data/transform4cv2_fetch4.py')
METRIC_KEYS = ('S-measure', 'Weighted-F', 'Fmax', 'Favg', 'F-adaptive', 'Emax', 'Eavg', 'E-adaptive', 'MAE')
TOLERANCE = 1e-9

METRICS_PROBE = r'''
import sys, json, hashlib
from pathlib import Path
from importlib import metadata
import numpy, scipy, PIL, cv2, py_sod_metrics
import py_sod_metrics.sod_metrics as sm
import py_sod_metrics.utils as utils
versions = {'pysodmetrics': metadata.version('pysodmetrics'), 'numpy': numpy.__version__,
            'scipy': scipy.__version__, 'Pillow': PIL.__version__, 'opencv': cv2.__version__}
print('METRICS_ENV_JSON:' + json.dumps({'python': sys.executable, 'python_version': list(sys.version_info[:3]),
    'prefix': sys.prefix, 'versions': versions, 'package_file': str(Path(py_sod_metrics.__file__).resolve()),
    'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(sm.__file__), Path(utils.__file__)]}}))
'''


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def say(*values):
    print(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'),
          *values, flush=True)


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def launcher():
    file = ROOT / 'start_mit_b1_isolated.py'
    if sha(file) != LAUNCHER_SHA:
        raise RuntimeError('The reviewed corrected training launcher differs')
    spec = importlib.util.spec_from_file_location('mit_launch_helpers', str(file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def phase(run, label, **values):
    file = run / 'status.json'
    data = read_json(file) if file.is_file() else {}
    data.update(values)
    data.update(phase=label, worker_pid=os.getpid(), updated_at=datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))).isoformat())
    temp = run / ('status_' + uuid.uuid4().hex + '.json')
    write_new(temp, data)
    os.replace(str(temp), str(file))
    say('PHASE:', label)


def file_map(directory, suffix):
    result = {}
    for item in sorted(Path(directory).iterdir()):
        if item.suffix.lower() != suffix:
            continue
        if not item.is_file() or item.is_symlink() or item.stem in result or not item.stem.isdigit():
            raise RuntimeError('Invalid/duplicate S-EOR file ID: ' + str(item))
        result[item.stem] = item
    return result


def fingerprint(mapping):
    digest = hashlib.sha256()
    for key, item in sorted(mapping.items()):
        digest.update(item.name.encode('utf-8') + b'\0' + bytes.fromhex(sha(item)))
    return digest.hexdigest()


def preflight(l):
    l.validate_root(ROOT)
    if sha(ROOT / RUN_REL / 'checkpoints/80-ckpt.pth') != CHECKPOINT_SHA:
        raise RuntimeError('The trained checkpoint differs from the inspected 80-epoch file')
    for rel, expected in SOURCE_HASHES.items():
        if sha(l.under(ROOT, rel)) != expected:
            raise RuntimeError('Inference/config source differs from the inspected record: ' + rel)
    for rel in ('core/data/transform4cv2_fetch1.py', 'core/data/transform4cv2_fetch4.py'):
        if sha(l.under(ROOT, rel)) != sha(ORIGINAL / rel):
            raise RuntimeError('Copied transforms differ from the baseline: ' + rel)
    images = file_map(ROOT / TEST_REL / 'image', '.jpg')
    gt = file_map(ROOT / TEST_REL / 'gt', '.png')
    if len(images) != 600 or images.keys() != gt.keys():
        raise RuntimeError('Expected the same 600 image/GT IDs')
    for kind, mapping in [('image', images), ('gt', gt)]:
        if fingerprint(mapping) != DATA_HASHES[kind]:
            raise RuntimeError('Test file contents changed: ' + kind)
    baseline = file_map(ORIGINAL / BASE_REL / 'predictions', '.png')
    if baseline.keys() != images.keys():
        raise RuntimeError('Baseline predictions do not cover the identical 600 IDs')
    if sha(ORIGINAL / BASE_REL / 'metrics/metrics.json') != BASE_METRICS_SHA:
        raise RuntimeError('Baseline reported metrics changed')
    return sorted(images)


def runtime_env(l, run, gpu=''):
    env = l.source_env()
    env['CUDA_VISIBLE_DEVICES'] = gpu
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['NUMBA_CACHE_DIR'] = str(run / 'cache/numba')
    env['XDG_CACHE_HOME'] = str(run / 'cache')
    env['MPLCONFIGDIR'] = str(run / 'cache/matplotlib')
    env['TORCH_HOME'] = str(run / 'cache/torch')
    return env


def env_candidates(explicit=None):
    if explicit:
        value = Path(explicit).expanduser()
        if not value.is_absolute():
            raise RuntimeError('--eval-python must be an absolute existing interpreter path')
        return [value]
    candidates = []
    registry = Path.home() / '.conda/environments.txt'
    if registry.is_file():
        for line in registry.read_text().splitlines():
            prefix = Path(line.strip()).expanduser()
            if prefix.is_absolute() and 'sod_eval' in prefix.name.lower():
                candidates.append(prefix / 'bin/python')
    bases = [Path.home(), ROOT.parent]
    for base in bases:
        for rel in ('.conda/envs/sod_eval_162', '.venvs/sod_eval_162', 'envs/sod_eval_162',
                    'environments/sod_eval_162', 'sod_eval_162', 'miniconda3/envs/sod_eval_162',
                    'anaconda3/envs/sod_eval_162', 'miniforge3/envs/sod_eval_162',
                    'mambaforge/envs/sod_eval_162', '.local/share/mamba/envs/sod_eval_162'):
            candidates.append(base / rel / 'bin/python')
    for name in ('CONDA_EXE',):
        value = os.environ.get(name) or shutil.which('conda')
        if value:
            candidates.append(Path(value).absolute().parent.parent / 'envs/sod_eval_162/bin/python')
    seen, result = set(), []
    for item in candidates:
        if str(item) not in seen:
            seen.add(str(item))
            result.append(item)
    return result


def validate_versions(info):
    for key, expected in EXPECTED_VERSIONS.items():
        if info.get('versions', {}).get(key) != expected:
            raise RuntimeError('Evaluation dependency differs: {} expected {}, got {}'.format(
                key, expected, info.get('versions', {}).get(key)))
    if info.get('python_version', [])[:2] != [3, 10]:
        raise RuntimeError('Expected the recorded Python 3.10 evaluation environment')


def find_eval_python(l, run, explicit=None):
    failures = []
    for python in env_candidates(explicit):
        if not python.is_file():
            continue
        for flags in (['-I', '-B'], ['-B']):
            try:
                result = subprocess.run([str(python)] + flags + ['-c', METRICS_PROBE],
                    env=runtime_env(l, run), cwd=str(run / 'cache'), stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, universal_newlines=True, timeout=60, check=True)
                rows = [line[len('METRICS_ENV_JSON:'):] for line in result.stdout.splitlines()
                        if line.startswith('METRICS_ENV_JSON:')]
                if len(rows) != 1:
                    raise RuntimeError('Evaluation probe did not return its identity')
                info = json.loads(rows[0])
                validate_versions(info)
                info.update(command_python=str(python), flags=flags)
                return info
            except Exception as error:
                detail = getattr(error, 'stderr', '') or str(error)
                failures.append({'python': str(python), 'flags': flags, 'error': detail[-1500:]})
    write_new(run / 'config/evaluation_environment_search.json', {'failures': failures,
        'candidates': list(map(str, env_candidates(explicit)))})
    raise RuntimeError('No existing evaluation interpreter with the recorded dependencies found. '
        'Supply --eval-python /absolute/path/to/sod_eval_162/bin/python. No packages were installed.')


def compare_baseline(actual, expected, tolerance=TOLERANCE):
    if actual.get('Images') != 600 or expected.get('Images') != 600:
        raise RuntimeError('Baseline comparison requires exactly 600 images')
    differences = {}
    for key in METRIC_KEYS:
        value, target = float(actual[key]), float(expected[key])
        if not math.isfinite(value) or not math.isfinite(target):
            raise RuntimeError('Non-finite baseline metric: ' + key)
        differences[key] = value - target
    if any(abs(value) > tolerance for value in differences.values()):
        raise RuntimeError('Baseline metric reproduction mismatch: ' + json.dumps(differences, sort_keys=True))
    return {'status': 'pass', 'absolute_tolerance': tolerance, 'differences': differences}


def summarize_metrics(objects, np, count):
    fm = objects['F'].get_results()
    em = objects['E'].get_results()['em']
    fcurve = np.asarray(fm['fm']['curve'], dtype=np.float64)
    ecurve = np.asarray(em['curve'], dtype=np.float64)
    if fcurve.shape != (256,) or ecurve.shape != (256,):
        raise RuntimeError('Unexpected PySODMetrics curve shape')
    values = {'Images': count, 'S-measure': float(objects['S'].get_results()['sm']),
        'Weighted-F': float(objects['W'].get_results()['wfm']),
        'Fmax': float(fcurve.max()), 'Favg': float(fcurve.mean()), 'F-adaptive': float(fm['fm']['adp']),
        'Emax': float(ecurve.max()), 'Eavg': float(ecurve.mean()), 'E-adaptive': float(em['adp']),
        'MAE': float(objects['M'].get_results()['mae'])}
    if not all(math.isfinite(float(value)) for value in values.values()):
        raise RuntimeError('Non-finite aggregate evaluation result')
    curves = {'F_curve': fcurve.tolist(), 'E_curve': ecurve.tolist(),
              'precision': np.asarray(fm['pr']['p']).tolist(), 'recall': np.asarray(fm['pr']['r']).tolist(),
              'index_order': 'native PySODMetrics 1.6.2 curve order'}
    return values, curves


def metrics_worker(l, run, kind):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import numpy as np
    import py_sod_metrics as sod
    from PIL import Image
    config = read_json(run / 'config/evaluation_environment.json')
    # The exact probe is repeated in this process before the full calculation.
    namespace = {}
    exec(METRICS_PROBE, namespace)
    validate_versions({'versions': namespace['versions'], 'python_version': list(sys.version_info[:3])})
    actual_sources = {p.name: sha(p) for p in [Path(namespace['sm'].__file__), Path(namespace['utils'].__file__)]}
    if namespace['versions'] != config['versions'] or actual_sources != config['source_sha256']:
        raise RuntimeError('Evaluation package versions/source changed after the probe')
    pred_dir = ORIGINAL / BASE_REL / 'predictions' if kind == 'baseline' else run / 'predictions'
    predictions = file_map(pred_dir, '.png')
    gt = file_map(ROOT / TEST_REL / 'gt', '.png')
    if len(gt) != 600 or predictions.keys() != gt.keys():
        raise RuntimeError('Prediction/GT ID mismatch')
    objects = {'F': sod.Fmeasure(beta=0.3), 'W': sod.WeightedFmeasure(beta=1),
               'S': sod.Smeasure(alpha=0.5), 'E': sod.Emeasure(), 'M': sod.MAE()}
    before_pred, before_gt = fingerprint(predictions), fingerprint(gt)
    if before_gt != DATA_HASHES['gt']:
        raise RuntimeError('Ground-truth contents changed after preflight')
    for number, sid in enumerate(sorted(gt), 1):
        with Image.open(predictions[sid]) as picture, Image.open(gt[sid]) as target:
            if picture.mode != 'L' or picture.size != target.size:
                raise RuntimeError('Predictions must be original-size 8-bit grayscale: ' + sid)
            pred = np.asarray(picture, dtype=np.uint8)
            truth = np.where(np.asarray(target.convert('L')) > 127, 255, 0).astype(np.uint8)
        for metric in objects.values():
            metric.step(pred=pred, gt=truth, normalize=True)
        if number % 25 == 0 or number == len(gt):
            say('METRICS_PROGRESS:', kind, number, '/', len(gt))
    metrics, curves = summarize_metrics(objects, np, len(gt))
    if fingerprint(predictions) != before_pred or fingerprint(gt) != before_gt:
        raise RuntimeError('Prediction or GT files changed during evaluation')
    write_new(run / ('metrics/' + kind + '_metrics.json'), metrics)
    write_new(run / ('metrics/' + kind + '_curves.json'), curves)
    write_new(run / ('metrics/' + kind + '_provenance.json'), {'predictions': str(pred_dir),
        'prediction_fingerprint': before_pred, 'gt_fingerprint': before_gt, 'environment': config,
        'gt_policy': 'Pillow L, >127 converted to 0/255',
        'metric_policy': 'PySODMetrics 1.6.2 step(normalize=True); PNG uint8 inputs; default library min-max',
        'resizing_during_metrics': False})
    say(kind.upper() + '_METRICS:', json.dumps(metrics, sort_keys=True))


def saliency_png(logits, size, torch, np):
    import torch.nn.functional as F
    if logits.ndim != 4 or tuple(logits.shape[:2]) != (1, 1) or not torch.isfinite(logits).all().item():
        raise RuntimeError('Expected finite batch-one saliency logits')
    resized = F.interpolate(logits, size=tuple(size), mode='bilinear', align_corners=False)
    probability = torch.sigmoid(resized[0, 0]).detach().cpu().numpy()
    return np.uint8(probability * 255.0)


def inference_worker(l, run):
    info = read_json(run / 'config/gpu.json')
    if info['index'] == 2 or info['uuid'] == l.EXCLUDED_UUID or os.environ.get('CUDA_VISIBLE_DEVICES') != info['uuid']:
        raise RuntimeError('GPU exclusion/visibility contract failed')
    import numpy as np
    import torch
    import cv2
    if Path(sys.prefix).resolve() != ENV_PYTHON.parent.parent.resolve() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected the independent training environment and exactly one visible GPU')
    torch.cuda.set_device(0)
    sys.path.insert(0, str(ROOT))
    from config.config import cfg
    torch.backends.cudnn.benchmark = bool(cfg.CUDNN.BENCHMARK)
    torch.backends.cudnn.deterministic = bool(cfg.CUDNN.DETERMINISTIC)
    torch.backends.cudnn.enabled = bool(cfg.CUDNN.ENABLED)
    runtime_hashes = read_json(run / 'config/manifest.json')['runtime_source_sha256']
    if any(sha(ROOT / rel) != digest for rel, digest in runtime_hashes.items()):
        raise RuntimeError('Inference source changed after startup')
    spec = read_json(ROOT / 'docs/mit_b1_training/expected_inputs.json')
    cfg.IS_TRAIN = False
    cfg.DATASET.ROOT = str((ROOT / TEST_REL).parent.parent)
    cfg.DATASET.TEST_SET = str(ROOT / TEST_REL)
    cfg.DATASET.MEAN_STD = str(ROOT / spec['mean_relative'])
    cfg.MODEL.NAME = 'SSBANet_MiT_B1'
    cfg.MODEL.BACKBONE = 'mit_b1_spatialpath'
    cfg.CKPT.SAVE_DIR = str(ROOT / RUN_REL / 'checkpoints')
    cfg.CKPT.SELECTED_INFER_CKPT = '80-ckpt.pth'
    cfg.TEST.SAVE_DIR1 = str(run / 'predictions') + os.sep
    cfg.TEST.FLIP_TEST = 0
    cfg.TEST.MULTI_SCALE_TEST = 0
    cfg.LOG.SAVE_DIR = str(run / 'logs')
    from model.networks.SSBANet_MiT_B1 import SSBANet_MiT_B1
    from core.data.data_loader_fetch4 import load_test_data
    checkpoint = ROOT / RUN_REL / 'checkpoints/80-ckpt.pth'
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise RuntimeError('Trained checkpoint changed')
    loaded = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    if loaded.get('epoch') != 79:
        raise RuntimeError('Wrong trained epoch')
    state_dict = loaded['net']
    del loaded
    model = SSBANet_MiT_B1(pretrained_path=str(ROOT / spec['checkpoint_relative']))
    result = model.load_state_dict(state_dict, strict=True)
    if result.missing_keys or result.unexpected_keys or len(state_dict) != 995:
        raise RuntimeError('Full network checkpoint mismatch')
    if sum(parameter.numel() for parameter in model.parameters()) != 23546483:
        raise RuntimeError('Unexpected network architecture')
    model = model.to('cuda:0').eval()
    torch.cuda.reset_peak_memory_stats(0)
    dataset = load_test_data()
    ids = read_json(run / 'config/manifest.json')['test_ids']
    if len(dataset.dataset) != 600:
        raise RuntimeError('Original test loader count differs')
    seen = []
    start = time.monotonic()
    with torch.no_grad():
        for number, (image, (height, width), ignored_name, image_path) in enumerate(dataset, 1):
            path = Path(image_path[0])
            sid = path.stem
            if number > len(ids) or sid != ids[number - 1] or path.resolve() != (ROOT / TEST_REL / 'image' / (sid + '.jpg')).resolve():
                raise RuntimeError('Original loader ID/path order differs')
            if tuple(image.shape) != (1, 3, 352, 352) or not torch.isfinite(image).all().item():
                raise RuntimeError('Unexpected normalized test image')
            h, w = int(height.item()), int(width.item())
            image = image.to('cuda:0').float()
            boundary_logits, saliency_logits = model(image)
            png = saliency_png(saliency_logits, (h, w), torch, np)
            output = run / 'predictions' / (sid + '.png')
            if output.exists() or not cv2.imwrite(str(output), png):
                raise RuntimeError('Prediction write failed/refused: ' + str(output))
            saved = cv2.imread(str(output), cv2.IMREAD_UNCHANGED)
            if saved is None or not np.array_equal(saved, png):
                raise RuntimeError('Saved PNG differs from the generated uint8 array')
            seen.append(sid)
            if number % 25 == 0 or number == 600:
                say('PREDICTION_PROGRESS:', number, '/ 600 |', sid)
    if fingerprint(file_map(ROOT / TEST_REL / 'image', '.jpg')) != DATA_HASHES['image']:
        raise RuntimeError('Test image contents changed during inference')
    if any(sha(ROOT / rel) != digest for rel, digest in runtime_hashes.items()):
        raise RuntimeError('Inference source changed during prediction')
    if seen != ids:
        raise RuntimeError('Incomplete test inference')
    if not all(torch.equal(value.detach().cpu(), state_dict[key]) for key, value in model.state_dict().items()):
        raise RuntimeError('Network state changed during evaluation')
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise RuntimeError('Trained checkpoint changed during inference')
    write_new(run / 'inference_complete.json', {'status': 'complete', 'images': 600,
        'full_network_strict_load': True, 'network_state_tensors': 995, 'state_unchanged': True,
        'gpu': info, 'visible_gpu_count': 1, 'device': 'cuda:0', 'checkpoint_sha256': CHECKPOINT_SHA,
        'elapsed_seconds': time.monotonic() - start,
        'peak_gpu_mib': torch.cuda.max_memory_allocated(0) / 1024**2,
        'loader': 'unmodified core.data.data_loader_fetch4.load_test_data',
        'postprocess': 'resize saliency logits to original H/W (bilinear, align_corners=False), sigmoid, multiply 255, uint8 truncation',
        'output_naming': 'Path(image_path).stem + .png; ignore original Windows-only name splitting',
        'inference_minmax': False, 'flip': False, 'multi_scale': False})
    say('INFERENCE_COMPLETE: 600 predictions; strict 995-tensor load; state unchanged')


def child(l, run, command, gpu=''):
    if sha(Path(__file__)) != read_json(run / 'config/manifest.json')['evaluation_script_sha256']:
        raise RuntimeError('Evaluation entry changed while running')
    say('RUN:', ' '.join(map(str, command)))
    process = subprocess.Popen(list(map(str, command)), cwd=str(ROOT), env=runtime_env(l, run, gpu),
                               stdin=subprocess.DEVNULL)
    current = read_json(run / 'status.json')['phase']
    phase(run, current, child_pid=process.pid)
    code = process.wait()
    phase(run, current, child_pid=None)
    if code:
        raise RuntimeError('Evaluation subprocess exited with code ' + str(code))


def comparisons(run):
    baseline = read_json(ORIGINAL / BASE_REL / 'metrics/metrics.json')
    new = read_json(run / 'metrics/mit_metrics.json')
    delta = {key: new[key] - baseline[key] for key in METRIC_KEYS}
    result = {'baseline': baseline, 'mit_b1': new, 'delta_mit_minus_baseline': delta,
              'baseline_reproduction': read_json(run / 'metrics/baseline_protocol_check.json'),
              'checkpoint_sha256': CHECKPOINT_SHA, 'images': 600}
    write_new(run / 'metrics/comparison.json', result)
    with (run / 'metrics/comparison.csv').open('x', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['metric', 'baseline', 'mit_b1', 'mit_minus_baseline', 'better_direction'])
        for key in METRIC_KEYS:
            writer.writerow([key, baseline[key], new[key], delta[key], 'lower' if key == 'MAE' else 'higher'])
    say('COMPARISON:', json.dumps(result, indent=2, sort_keys=True))


def worker(l, run, lock_fd):
    import fcntl
    lock = l.under(ROOT, l.LAUNCH_REL + '/isolated_training.lock')
    if os.fstat(lock_fd).st_ino != lock.stat().st_ino or os.fstat(lock_fd).st_dev != lock.stat().st_dev:
        raise RuntimeError('Invalid inherited project lock')
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    initial = read_json(run / 'config/manifest.json')
    before = l.tracked_state(ROOT)
    try:
        if sha(Path(__file__)) != initial['evaluation_script_sha256']:
            raise RuntimeError('Evaluation script changed')
        ids = preflight(l)
        if ids != initial['test_ids']:
            raise RuntimeError('Test manifest changed')
        phase(run, 'finding_evaluation_environment')
        env = find_eval_python(l, run, initial.get('eval_python'))
        write_new(run / 'config/evaluation_environment.json', env)
        phase(run, 'rechecking_baseline', evaluation_python=env['command_python'])
        command = [env['command_python']] + env['flags'] + [str(Path(__file__)), '--metrics', str(run), '--kind', 'baseline']
        child(l, run, command)
        check = compare_baseline(read_json(run / 'metrics/baseline_metrics.json'),
                                 read_json(ORIGINAL / BASE_REL / 'metrics/metrics.json'))
        write_new(run / 'metrics/baseline_protocol_check.json', check)
        say('BASELINE_PROTOCOL_REPRODUCTION: PASS')
        phase(run, 'selecting_idle_gpu')
        gpu = l.pick_gpu(l.sample_gpu())
        write_new(run / 'config/gpu.json', gpu)
        phase(run, 'predicting_test600', gpu=gpu)
        child(l, run, [ENV_PYTHON, '-I', '-B', '-u', str(Path(__file__)), '--infer', str(run)], gpu=gpu['uuid'])
        if read_json(run / 'inference_complete.json').get('images') != 600:
            raise RuntimeError('Missing full inference completion record')
        phase(run, 'evaluating_mit_predictions')
        child(l, run, [env['command_python']] + env['flags'] + [str(Path(__file__)), '--metrics', str(run), '--kind', 'mit'])
        comparisons(run)
        if l.tracked_state(ROOT) != before:
            raise RuntimeError('Tracked source changes differ after evaluation')
        phase(run, 'complete', images=600, comparison=str(run / 'metrics/comparison.json'))
    except BaseException as error:
        phase(run, 'failed', error=str(error), traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        os.close(lock_fd)


def start(l, explicit):
    import fcntl
    ids = preflight(l)
    if l.find_running(ROOT):
        raise RuntimeError('A MiT training/check process is still running in this project')
    lock = l.under(ROOT, l.LAUNCH_REL + '/isolated_training.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError('Another training/evaluation worker holds the project lock')
    try:
        token = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        run = l.under(ROOT, OUT_REL + '/test600_' + token)
        run.mkdir(parents=True, exist_ok=False)
        for folder in ('config', 'predictions', 'metrics', 'logs', 'cache'):
            (run / folder).mkdir(exist_ok=False)
        write_new(run / 'config/manifest.json', {'test_ids': ids, 'checkpoint_sha256': CHECKPOINT_SHA,
            'evaluation_script_sha256': sha(Path(__file__)), 'eval_python': explicit,
            'source_hashes': SOURCE_HASHES, 'test_fingerprints': DATA_HASHES,
            'runtime_source_sha256': {rel: sha(l.under(ROOT, rel)) for rel in RUNTIME_SOURCES},
            'training_run': str(ROOT / RUN_REL), 'excluded_gpu_index': 2, 'excluded_gpu_uuid': l.EXCLUDED_UUID})
        shutil.copyfile(str(Path(__file__)), str(run / 'config/evaluate_mit_b1_test600.source.txt'))
        with (run / 'worker.log').open('xb') as handle:
            process = subprocess.Popen(['/usr/bin/python3', '-I', '-B', '-u', str(Path(__file__)),
                        '--worker', str(run), '--lock-fd', str(fd)], cwd=str(ROOT), env=runtime_env(l, run),
                        stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                        start_new_session=True, pass_fds=(fd,))
        write_new(run / 'pid.json', {'pid': process.pid})
        print('EVALUATION_BACKGROUND_WORKER_STARTED:', process.pid)
        print('EVALUATION_DIRECTORY:', run)
        print('EXCLUDED_PHYSICAL_GPU: 2')
        print('LOG:', run / 'worker.log')
        print('Status: /usr/bin/python3 -B ./evaluate_mit_b1_test600.py --status')
    finally:
        os.close(fd)


def status(l):
    parent = l.under(ROOT, OUT_REL)
    runs = sorted((p for p in parent.glob('test600_*') if p.is_dir() and not p.is_symlink()), reverse=True)
    if not runs:
        print('No test600 evaluation run found')
        return
    run = runs[0]
    print('EVALUATION_DIRECTORY:', run)
    for name in ('pid.json', 'status.json'):
        item = run / name
        if item.is_file():
            print(name + ':', item.read_text())
    file = run / 'worker.log'
    if file.is_file():
        with file.open('rb') as handle:
            handle.seek(max(0, file.stat().st_size - 24000))
            print('LATEST_LOG:\n' + '\n'.join(handle.read().decode(errors='replace').splitlines()[-25:]))
    comparison = run / 'metrics/comparison.json'
    if comparison.is_file():
        print('COMPARISON_JSON:', comparison.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--start', action='store_true')
    actions.add_argument('--status', action='store_true')
    actions.add_argument('--worker', help=argparse.SUPPRESS)
    actions.add_argument('--infer', help=argparse.SUPPRESS)
    actions.add_argument('--metrics', help=argparse.SUPPRESS)
    parser.add_argument('--kind', choices=('baseline', 'mit'), help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--eval-python')
    args = parser.parse_args()
    if Path(__file__).resolve().parent != ROOT or ROOT.resolve(strict=True) != ROOT:
        raise RuntimeError('Upload this file to ' + str(ROOT))
    l = launcher()
    if args.start:
        start(l, args.eval_python)
    elif args.status:
        status(l)
    else:
        value = args.worker or args.infer or args.metrics
        run = Path(value)
        relative = run.relative_to(ROOT)
        checked = l.under(ROOT, str(relative))
        if checked.parent != ROOT / OUT_REL or not checked.is_dir() or not checked.name.startswith('test600_'):
            raise RuntimeError('Invalid internal evaluation run path')
        if args.worker:
            if args.lock_fd is None:
                parser.error('Missing inherited lock')
            worker(l, checked, args.lock_fd)
        elif args.infer:
            inference_worker(l, checked)
        else:
            if args.kind is None:
                parser.error('Missing metric kind')
            metrics_worker(l, checked, args.kind)


if __name__ == '__main__':
    main()
