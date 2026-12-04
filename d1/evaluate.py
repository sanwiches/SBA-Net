"""Fixed-epoch test600 inference and scoring in their separately verified environments."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from d1.common import (ROOT, base_guard, code_state, config, digest, fresh_run,
                       gpu_guard, model_guard, project_lock, read_json, write_new)
from d1 import evaluation_reference as ref


def test_files(cfg):
    spec = read_json(ROOT / 'provenance/namlab/server_inputs_20261204.lock.json')
    directory = Path(spec['dataset_root']) / 'test'
    images = ref.file_map(directory / 'image', '.jpg')
    gt = ref.file_map(directory / 'gt', '.png')
    if len(images) != 600 or images.keys() != gt.keys():
        raise ValueError('Expected identical test600 image/GT IDs')
    for kind, mapping in [('image', images), ('gt', gt)]:
        if ref.fingerprint(mapping) != ref.DATA_HASHES[kind]:
            raise ValueError('Historical test input bytes changed: ' + kind)
    manifest = Path(spec['train_manifest']['path'])
    if digest(manifest) != spec['train_manifest']['sha256']:
        raise ValueError('Training manifest changed')
    train_ids = {Path(line.strip()).stem for line in manifest.read_text().splitlines() if line.strip()}
    if train_ids & set(images):
        raise ValueError('Training/test IDs overlap')
    return directory, images, gt


def _infer(training_run):
    base_guard(); model_guard()
    training_run = Path(training_run).resolve(strict=True)
    if (ROOT / 'runs/d1').resolve() not in training_run.parents:
        raise ValueError('Select a completed run inside this experiment')
    resolved = read_json(training_run / 'resolved.json')
    cfg = resolved['config']
    completed = read_json(training_run / 'train_complete.json')
    checkpoint = training_run / 'checkpoints/80-ckpt.pth'
    if completed.get('state') != 'complete' or digest(checkpoint) != completed['checkpoint_sha256']:
        raise ValueError('Completed fixed-epoch checkpoint differs')
    if resolved['model_sources_lock_sha256'] != digest(ROOT / 'provenance/d1/mit_sources.lock.json'):
        raise ValueError('Model source differs from training')
    gpu = gpu_guard()
    import numpy as np
    import torch
    from PIL import Image
    if Path(sys.prefix).resolve() != (ROOT / 'environments/d1_mitb1_py38').resolve():
        raise ValueError('Use this experiment private training interpreter for inference')
    torch.cuda.set_device(0)
    directory, images, gt = test_files(cfg)
    sys.path.insert(0, str(ROOT / 'vendor/mit_source'))
    from config.config import cfg as legacy
    legacy.DATASET.TEST_SET = str(directory)
    spec = read_json(ROOT / 'provenance/namlab/server_inputs_20261204.lock.json')
    legacy.DATASET.MEAN_STD = spec['mean_std']['path']
    from core.data.data_loader_fetch4 import load_test_data
    from model.networks.SSBANet_MiT_B1 import SSBANet_MiT_B1
    model = SSBANet_MiT_B1(pretrained_path=cfg['pretrained']).cuda()
    state = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    model.load_state_dict(state['net'], strict=True)
    model.eval()
    run = fresh_run('evaluation_' + cfg['group'])
    predictions = run / 'predictions'
    predictions.mkdir()
    seen = set()
    with torch.no_grad():
        for image, size, _, input_paths in load_test_data():
            sid = Path(input_paths[0]).stem
            if sid not in images or sid in seen:
                raise ValueError('Unexpected/duplicate inference ID: ' + sid)
            _, logits = model(image.cuda().float())
            png = ref.saliency_png(logits, (int(size[0][0]), int(size[1][0])), torch, np)
            Image.fromarray(png, mode='L').save(str(predictions / (sid + '.png')))
            seen.add(sid)
    if seen != set(images) or digest(checkpoint) != completed['checkpoint_sha256']:
        raise ValueError('Inference/checkpoint completeness failure')
    write_new(run / 'inference.json', dict(state='complete', group=cfg['group'], training_run=str(training_run),
        checkpoint_sha256=completed['checkpoint_sha256'], code=code_state(), config=cfg, gpu=gpu,
        prediction_fingerprint=ref.fingerprint(ref.file_map(predictions, '.png')),
        image_fingerprint=ref.fingerprint(images), gt_fingerprint=ref.fingerprint(gt),
        protocol='FP32 eval/no_grad batch1; resize logits then sigmoid; uint8 truncation; no TTA/minmax'))
    print('INFERENCE_DIRECTORY:', run)


def infer(training_run):
    with project_lock():
        return _infer(training_run)


def score_directory(pred_dir, gt):
    import numpy as np
    import py_sod_metrics as sod
    from PIL import Image
    pred = ref.file_map(pred_dir, '.png')
    if pred.keys() != gt.keys() or len(pred) != 600:
        raise ValueError('Prediction IDs differ from test600')
    before = ref.fingerprint(pred)
    objects = {'F': sod.Fmeasure(beta=0.3), 'W': sod.WeightedFmeasure(beta=1),
               'S': sod.Smeasure(alpha=0.5), 'E': sod.Emeasure(), 'M': sod.MAE()}
    for sid in sorted(gt):
        with Image.open(pred[sid]) as picture, Image.open(gt[sid]) as target:
            if picture.mode != 'L' or picture.size != target.size:
                raise ValueError('Expected original-size grayscale PNG: ' + sid)
            prediction = np.asarray(picture, dtype=np.uint8)
            truth = np.where(np.asarray(target.convert('L')) > 127, 255, 0).astype(np.uint8)
        for metric in objects.values():
            metric.step(pred=prediction, gt=truth, normalize=True)
    if ref.fingerprint(pred) != before or ref.fingerprint(gt) != ref.DATA_HASHES['gt']:
        raise ValueError('Evaluation inputs changed')
    return ref.summarize_metrics(objects, np, 600)


def score(evaluation):
    base_guard()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    evaluation = Path(evaluation).resolve(strict=True)
    if (ROOT / 'runs/d1').resolve() not in evaluation.parents:
        raise ValueError('Evaluation must belong to this independent experiment')
    inference = read_json(evaluation / 'inference.json')
    if inference.get('state') != 'complete':
        raise ValueError('Inference is incomplete')
    namespace = {}
    exec(ref.METRICS_PROBE, namespace)
    ref.validate_versions({'versions': namespace['versions'], 'python_version': list(sys.version_info[:3])})
    _, _, gt = test_files(inference['config'])
    if ref.fingerprint(ref.file_map(evaluation / 'predictions', '.png')) != inference['prediction_fingerprint']:
        raise ValueError('Saved predictions changed')
    baseline = ref.ORIGINAL / ref.BASE_REL
    if digest(baseline / 'metrics/metrics.json') != ref.BASE_METRICS_SHA:
        raise ValueError('Historical baseline metrics changed')
    baseline_metrics, _ = score_directory(baseline / 'predictions', gt)
    gate = ref.compare_baseline(baseline_metrics, read_json(baseline / 'metrics/metrics.json'))
    metrics, curves = score_directory(evaluation / 'predictions', gt)
    write_new(evaluation / 'metrics.json', metrics)
    write_new(evaluation / 'curves.json', curves)
    write_new(evaluation / 'metric_provenance.json', dict(versions=namespace['versions'],
        sources={p.name: digest(p) for p in [Path(namespace['sm'].__file__), Path(namespace['utils'].__file__)]},
        baseline_protocol_check=gate, gt_policy='Pillow L >127; PySODMetrics 1.6.2 normalize=True', inference=inference))
    print(json.dumps(metrics, indent=2))


def compare(control_dir, region_dir):
    control_dir, region_dir = Path(control_dir), Path(region_dir)
    bi, ri = read_json(control_dir / 'inference.json'), read_json(region_dir / 'inference.json')
    if bi['group'] != 'B1' or ri['group'] != 'R1':
        raise ValueError('Expected paired B1 then R1')
    b = read_json(Path(bi['training_run']) / 'train_complete.json')
    r = read_json(Path(ri['training_run']) / 'train_complete.json')
    bs = read_json(Path(bi['training_run']) / 'resolved.json')
    rs = read_json(Path(ri['training_run']) / 'resolved.json')
    from d1.runtime import verify_report
    verify_report(Path(bi['training_run']) / 'train_complete.json', rs, rs['config'], 'B1')
    if b['data_trace_sha256'] != r['data_trace_sha256'] or bi['gt_fingerprint'] != ri['gt_fingerprint']:
        raise ValueError('Paired input/order provenance differs')
    bm, rm = read_json(control_dir / 'metrics.json'), read_json(region_dir / 'metrics.json')
    result = dict(control=bm, region=rm, delta_region_minus_control={k:rm[k]-bm[k] for k in ref.METRIC_KEYS},
                  control_checkpoint_sha256=bi['checkpoint_sha256'], region_checkpoint_sha256=ri['checkpoint_sha256'])
    write_new(region_dir / 'comparison.json', result)
    with (region_dir / 'comparison.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream); writer.writerow(['metric', 'B1', 'R1', 'R1_minus_B1'])
        for key in ref.METRIC_KEYS:
            writer.writerow([key, bm[key], rm[key], rm[key]-bm[key]])
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['infer', 'score', 'compare'], required=True)
    parser.add_argument('--training-run')
    parser.add_argument('--evaluation')
    parser.add_argument('--control-evaluation')
    args = parser.parse_args()
    if args.phase == 'infer':
        if not args.training_run: parser.error('--training-run required')
        infer(args.training_run)
    elif args.phase == 'score':
        if not args.evaluation: parser.error('--evaluation required')
        score(args.evaluation)
    else:
        if not args.control_evaluation or not args.evaluation: parser.error('Both evaluations required')
        compare(args.control_evaluation, args.evaluation)


if __name__ == '__main__':
    main()
