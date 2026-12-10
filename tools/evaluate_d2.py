#!/usr/bin/env python3
"""Fixed epoch-80 D2 evaluation. Run start/status/sync with system Python.

Inference and PySODMetrics use separate existing environments; no installation,
training, checkpoint selection, or changes to the training worktree.
"""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CODE = '22b97446c7592069e0f0350ab28c3adf36c2b512'
CKPT = '6a1a77a6d1a01928e7e8343ab3d3e003e08bbe4163065ee819d9c97256979666'
RUN = 'train_20261209T125540Z_f1eb783a'
PROJECT = Path('/home/data2/XintongHu/SBA-Net-Swin-S2-NAMLab')
EXPECTED_MEAN_STD = '40541d369a8730f477e9b5e62b3e0fbe5484e474e683bb03047d868397dee435'
KEYS = ['S-measure', 'Weighted-F', 'Fmax', 'Favg', 'F-adaptive', 'Emax', 'Eavg', 'E-adaptive', 'MAE']


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(argv, cwd=None, env=None):
    p = subprocess.run([str(x) for x in argv], cwd=cwd, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    require(p.returncode == 0, 'Command failed: ' + str(argv[0]) + ' ' + str(argv[1]) + '\n' + p.stderr[-3000:])
    return p.stdout.strip()


def git(*args, env=None, data=None):
    e = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    if env:
        e.update(env)
    p = subprocess.run(['git', '-C', str(REPO), *args], env=e, input=data,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(p.returncode == 0, 'Git operation failed: ' + args[0] + '; check the original terminal for authentication/configuration.')
    return p.stdout.decode().strip()


def validate_training(project):
    project = project.resolve()
    run = project / 'runs' / RUN
    status = read(run / 'status.json')
    require(status.get('state') == 'complete' and status.get('epoch_completed') == 80 and
            status.get('optimizer_updates') == 28000 and status.get('code_commit') == CODE,
            'Expected completed, pinned D2 run; no evaluation was started.')
    checkpoint = run / 'checkpoints/80-ckpt.pth'
    require(digest(checkpoint) == CKPT and status['final_checkpoint_sha256'] == CKPT, 'Epoch-80 checkpoint hash mismatch.')
    source = read(REPO / 'archive/data/source_manifest.json')['files']
    # The worker imports this training source, so verify every recorded source file.
    for name, expected in source.items():
        require(digest(project / name) == expected, 'Training source changed: ' + name)
    inputs = read(project / 'provenance/local_inputs.json')
    require(digest(inputs['mean_std']) == EXPECTED_MEAN_STD, 'Dataset normalization file changed.')
    return run, checkpoint, inputs


def select_gpu(rows, processes, index=4):
    """Check the explicitly selected GPU; never fall back to another device."""
    require(index in (4, 5), 'Only physical GPU4 or GPU5 may be selected.')
    gpu_rows = {int(r[0].strip()): r for r in csv.reader(rows.splitlines())}
    row = gpu_rows.get(index)
    busy = {line.strip() for line in processes.splitlines()}
    require(row is not None and int(row[2]) >= 8000 and int(row[3]) <= 5 and
            row[1].strip() not in busy, 'Physical GPU{} is unavailable or busy; no inference was started.'.format(index))
    return row[1].strip()


def current_gpu(index):
    rows = command(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'])
    processes = command(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'])
    return select_gpu(rows, processes, index)


def find_eval_python(explicit=None):
    if explicit:
        candidates = [Path(explicit)]
    else:
        home = Path.home()
        candidates = [Path(sys.executable)]
        for prefix in [home / 'anaconda3', home / 'miniconda3', Path('/opt/conda')]:
            candidates += list((prefix / 'envs').glob('*/bin/python'))
        for base in [PROJECT.parent / 'GeleNet', PROJECT.parent / 'SBA-Net', PROJECT.parent]:
            candidates += list((base / 'envs').glob('*/bin/python'))
        # conda installations may have custom envs_dirs.
        import shutil
        conda = shutil.which('conda')
        if conda:
            try:
                envs = json.loads(command([conda, 'env', 'list', '--json']))['envs']
                candidates += [Path(p) / 'bin/python' for p in envs]
            except (RuntimeError, ValueError, KeyError):
                pass
    for python in dict.fromkeys(candidates):
        if python.is_file():
            p = subprocess.run([str(python), '-c',
                'import importlib.metadata as m; import py_sod_metrics, numpy, scipy; from PIL import Image; '
                'assert m.version("pysodmetrics")=="1.6.2"'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if p.returncode == 0:
                return python
    raise RuntimeError('Cannot find the existing PySODMetrics 1.6.2 environment. Pass --eval-python /absolute/path/to/bin/python; no packages were changed.')


def infer(config):
    # Set CUDA visibility before importing torch, including the CPU branch.
    os.environ['CUDA_VISIBLE_DEVICES'] = config['gpu_uuid'] or ''
    import numpy as np
    import cv2
    import scipy.io
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from d2_visual_helpers import file_map
    project = Path(config['project'])
    sys.path.insert(0, str(project / 'src'))
    from sbanet_swin.network import SSBANetSwinTiny
    require(torch.__version__ == '2.1.2+cu118', 'Inference Torch version differs from D2 training.')
    model = SSBANetSwinTiny(pretrained=False)
    state = torch.load(config['checkpoint'], map_location='cpu')
    require(state['s2']['epoch_completed'] == 80 and state['s2']['code_commit'] == CODE, 'Checkpoint metadata mismatch.')
    model.load_state_dict(state['net'], strict=True)
    del state
    device = torch.device('cuda:0' if config['gpu_uuid'] else 'cpu')
    torch.set_num_threads(4)
    if config['gpu_uuid']:
        require(current_gpu(int(config['gpu'])) == config['gpu_uuid'],
                'Selected GPU changed before CUDA initialization.')
    model.to(device).eval()
    mean_std = scipy.io.loadmat(config['mean_std'])
    mean = np.asarray(mean_std['mean'], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(mean_std['std'], dtype=np.float32).reshape(1, 1, 3)
    require(np.all(std > 0), 'Invalid standard deviation.')
    images = file_map(Path(config['images']))
    manifest = []
    out = Path(config['out']) / 'predictions'
    out.mkdir()
    with torch.inference_mode():
        for index, sid in enumerate(config['ids'], 1):
            # Use D2/S1's OpenCV RGB -> normalize -> bilinear resize order.
            rgb = cv2.cvtColor(cv2.imread(str(images[sid]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            x = (rgb.astype(np.float32) / np.float32(255) - mean) / std
            x = cv2.resize(x, (352, 352), interpolation=cv2.INTER_LINEAR)
            x = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
            _, logits = model(x)
            require(torch.isfinite(logits).all().item(), 'Non-finite logits for ' + sid)
            logits = F.interpolate(logits, size=rgb.shape[:2], mode='bilinear', align_corners=False)
            p = logits[0, 0].sigmoid().cpu().numpy()
            pred = (p * 255).astype(np.uint8)
            destination = out / (sid + '.png')
            Image.fromarray(pred).save(destination)
            manifest.append({'id': sid, 'image_sha256': digest(images[sid]), 'prediction_sha256': digest(destination),
                             'width': rgb.shape[1], 'height': rgb.shape[0]})
            if index % 25 == 0:
                print('Inference {}/600'.format(index), flush=True)
    write(Path(config['out']) / 'inference.json', {'state': 'complete', 'count': len(manifest),
        'device': str(device), 'gpu_uuid': config['gpu_uuid'], 'torch': torch.__version__,
        'checkpoint_sha256': CKPT, 'strict_load': True, 'manifest': manifest,
        'policy': 'RGB /255, dataset mean/std, OpenCV resize352; resize logits to original, bilinear align_corners=False; sigmoid *255 then truncate uint8; no TTA, min-max or postprocess'})


def metrics(config):
    import numpy as np
    import py_sod_metrics as M
    from PIL import Image
    from d2_visual_helpers import file_map, load_sample, measure, write_csv, panel, contact, choose
    require(importlib.metadata.version('pysodmetrics') == '1.6.2', 'Use PySODMetrics 1.6.2.')
    out = Path(config['out'])
    figures = out / 'figures'
    figures.mkdir()
    images, gts = file_map(Path(config['images'])), file_map(Path(config['gt']))
    models = {'D2': out / 'predictions'}
    if config.get('s1_preds'):
        models = {'S1': Path(config['s1_preds']), **models}
    if config.get('vgg_preds'):
        models = {'VGG': Path(config['vgg_preds']), **models}
    all_metrics, all_rows, curves, maps_all = {}, {}, {}, {}
    for name, pred_dir in models.items():
        maps = {'image': images, 'gt': gts, 'prediction': file_map(pred_dir)}
        require(set(maps['prediction']) == set(config['ids']), name + ' prediction ID mismatch.')
        evaluators = {key: cls() for key, cls in [('sm', M.Smeasure), ('wfm', M.WeightedFmeasure),
                     ('fm', M.Fmeasure), ('em', M.Emeasure), ('mae', M.MAE)]}
        rows = []
        for index, sid in enumerate(config['ids'], 1):
            _, gt, pred, hashes = load_sample({k: v[sid] for k, v in maps.items()})
            gt_u8 = gt.astype(np.uint8) * 255
            for evaluator in evaluators.values():
                evaluator.step(pred=pred, gt=gt_u8, normalize=True)
            row = {'id': sid, **measure(gt, pred, .5), **hashes}
            # Additional foreground/background conditional errors at saved scale.
            p = pred.astype(np.float64) / 255
            row['foreground_error_saved'] = float(np.mean(1 - p[gt])) if gt.any() else None
            row['background_error_saved'] = float(np.mean(p[~gt])) if (~gt).any() else None
            rows.append(row)
            if index % 100 == 0:
                print(name + ' metrics {}/600'.format(index), flush=True)
        fm, em = evaluators['fm'].get_results(), evaluators['em'].get_results()
        fcurve, ecurve = fm['fm']['curve'], em['em']['curve']
        all_metrics[name] = {'Images': len(rows),
            'S-measure': float(evaluators['sm'].get_results()['sm']),
            'Weighted-F': float(evaluators['wfm'].get_results()['wfm']),
            'Fmax': float(fcurve.max()), 'Favg': float(fcurve.mean()), 'F-adaptive': float(fm['fm']['adp']),
            'Emax': float(ecurve.max()), 'Eavg': float(ecurve.mean()), 'E-adaptive': float(em['em']['adp']),
            'MAE': float(evaluators['mae'].get_results()['mae'])}
        require(all(np.isfinite(all_metrics[name][k]) for k in KEYS), 'Non-finite formal metric.')
        curves[name] = {'F': fcurve.tolist(), 'E': ecurve.tolist(),
                        'precision': fm['pr']['p'].tolist(), 'recall': fm['pr']['r'].tolist()}
        all_rows[name], maps_all[name] = rows, maps
        write_csv(out / ('per_image_' + name + '.csv'), rows)
    write(out / 'metrics.json', all_metrics)
    write(out / 'curves.json', curves)
    diagnostics = {}
    for name, rows in all_rows.items():
        positives = [r for r in rows if r['gt_pixels']]
        empty = [r for r in rows if not r['gt_pixels']]
        diagnostics[name] = {'positive_images': len(positives), 'empty_images': len(empty),
            'positive_mean_iou_050': float(np.mean([r['iou_050'] for r in positives])) if positives else None,
            'positive_zero_tp': sum(r['tp'] == 0 for r in positives),
            'positive_low_recall_050': sum(r['recall_050'] < .5 for r in positives),
            'empty_with_fp': sum(r['fp'] > 0 for r in empty), 'empty_fp_pixels': sum(r['fp'] for r in empty),
            'mean_mae_saved': float(np.mean([r['mae_saved'] for r in rows]))}
        diagnostics[name]['area_groups'] = {}
        for label, lo, hi in [('(0,1%]', 0, .01), ('(1%,10%]', .01, .10), ('>10%', .10, 1)]:
            group = [r for r in positives if lo < r['gt_fraction'] <= hi]
            diagnostics[name]['area_groups'][label] = {'count': len(group),
                'mean_iou_050': float(np.mean([r['iou_050'] for r in group])) if group else None,
                'mean_recall_050': float(np.mean([r['recall_050'] for r in group])) if group else None,
                'mean_foreground_error_saved': float(np.mean([r['foreground_error_saved'] for r in group])) if group else None}
    write(out / 'diagnostics.json', diagnostics)
    write(out / 'comparison.json', {name: {k: all_metrics['D2'][k] - m[k] for k in KEYS}
        for name, m in all_metrics.items() if name != 'D2'})
    row_maps = {name: {r['id']: r for r in rows} for name, rows in all_rows.items()}
    if 'S1' in row_maps:
        pairs = []
        for sid in config['ids']:
            a, b = row_maps['S1'][sid], row_maps['D2'][sid]
            require(a['image_sha256'] == b['image_sha256'] and a['gt_sha256'] == b['gt_sha256'], 'Unpaired image/GT.')
            pairs.append({'id': sid, 'gt_pixels': a['gt_pixels'],
                'delta_iou_050': b['iou_050'] - a['iou_050'] if a['gt_pixels'] else None,
                'delta_mae_saved': b['mae_saved'] - a['mae_saved'],
                'delta_fp': b['fp'] - a['fp'], 'delta_fn': b['fn'] - a['fn']})
        write_csv(out / 'paired_D2_minus_S1.csv', pairs)
    predefined = ['0015','0054','0060','0061','0192','0249','0387','0388','0434','0738','0739',
                  '0820','0825','0947','0989','1033','1039','1856','1863','1927','1935','1973','1994']
    fixed = [sid for sid in predefined if sid in row_maps['D2']]
    import random
    random_ids = random.Random(20261204).sample(config['ids'], 12)
    chosen = choose(all_rows['D2'], 20261204)
    chosen_ids = sorted(set(chosen) | set(fixed) | set(random_ids))
    # Export native saved predictions only for review, in the local packet; not Git.
    for sid in chosen_ids:
        for name in maps_all:
            panel({k: v[sid] for k, v in maps_all[name].items()}, row_maps[name][sid],
                  figures / ('panel_' + name + '_' + sid + '.png'), .5)
    for name in maps_all:
        contact(fixed, maps_all[name], row_maps[name], figures / ('fixed23_' + name + '.jpg'), .5)
        contact(random_ids, maps_all[name], row_maps[name], figures / ('random12_' + name + '.jpg'), .5)
    # One row per ID: original, GT, S1, D2, D2 FP/FN; common display scale.
    from d2_visual_helpers import font, put, error_images
    from PIL import ImageDraw
    for group, ids in [('fixed23', fixed), ('random12', random_ids)]:
        cols = 5 if 'S1' in maps_all else 4
        canvas = Image.new('RGB', (cols * 190, 35 + len(ids) * 180), '#171b23')
        draw = ImageDraw.Draw(canvas)
        titles = ['Original', 'GT'] + (['S1'] if 'S1' in maps_all else []) + ['D2', 'D2: TP/FP/FN']
        for j, title in enumerate(titles):
            draw.text((j * 190 + 5, 5), title, fill='white', font=font(16))
        for i, sid in enumerate(ids):
            rgb, gt, pred, _ = load_sample({k: v[sid] for k, v in maps_all['D2'].items()})
            arrays = [rgb, gt.astype(np.uint8) * 255]
            if 'S1' in maps_all:
                arrays.append(np.asarray(Image.open(maps_all['S1']['prediction'][sid]).convert('L')))
            arrays += [pred, error_images(rgb, gt, pred, .5)[0]]
            for j, a in enumerate(arrays):
                y = 35 + i * 180
                draw.text((j * 190 + 5, y), sid, fill='white', font=font(13))
                put(canvas, Image.fromarray(a).convert('RGB'), j * 190 + 3, y + 22, 184, 152, j == 1 or j == cols - 1)
        canvas.save(figures / ('paired_' + group + '.jpg'), quality=93)
    write(out / 'visual_selection.json', {'predefined_ids': fixed, 'random_seed': 20261204,
        'random_ids': random_ids, 'candidate_ids': chosen_ids, 'review_status': 'pending_human_visual_review',
        'selection_warning': 'Purposive cases cannot estimate error prevalence; fixed random12 is supplemental.'})
    lines = ['# D2 固定第 80 轮：600 张测试评价', '',
        '事件时间：' + now(), '',
        '所有正式指标均为本次重新计算。PySODMetrics 1.6.2，normalize=True；GT 使用 Pillow L 后 >127。',
        '原始保存尺度诊断独立计算：预测/255，固定阈值 0.5，不逐图拉伸，不做形态学修补。', '',
        '| 指标 | ' + ' | '.join(all_metrics) + ' |',
        '| --- | ' + ' | '.join(['---:'] * len(all_metrics)) + ' |']
    for key in KEYS:
        lines.append('| ' + key + ' | ' + ' | '.join('{:.8f}'.format(m[key]) for m in all_metrics.values()) + ' |')
    pairing = read(out / 'pairing.json')
    lines += ['', '测试划分来源：' + pairing['test_split_evidence']['source'] + '。']
    if not pairing['test_manifest_verified']:
        lines += ['**未找到已有 test 清单。** 本次评价覆盖现有 test/image 与 test/gt 严格配对的600张；'
                  '与原始官方测试清单的身份一致性尚未验证。完整ID及来源已记入 pairing.json；未创建或伪造官方清单。']
    else:
        lines += ['已有test清单与本次600张图像ID一致；尚无独立固定的官方测试清单指纹，官方划分身份未独立确认。']
    if 'S1' in all_metrics:
        better = [k for k in KEYS if (all_metrics['D2'][k] - all_metrics['S1'][k]) * (-1 if k == 'MAE' else 1) > 0]
        lines += ['', 'D2 相对 S1 改善的指标：' + ('、'.join(better) or '无') + '。',
            '这是同一测试输入与评价协议下的一次训练对比，不能据此宣称统计显著性或唯一因果。']
    else:
        lines += ['', '**尚缺 S1 同图预测，未完成 NAMLab 增益对照。** 不用历史四舍五入数值代替配对复算。']
    lines += ['', '![正式指标](figures/formal_metrics.png)', '', '![同图固定案例](figures/paired_fixed23.jpg)', '',
        '![固定随机12例](figures/paired_random12.jpg)', '',
        '六联面板含原图、GT、原始灰度预测、固定阈值预测、误差图及叠加图；绿色 TP、红色 FP、蓝色 FN。',
        '图已自动生成，细长结构连通性、飞机细部及定位语义仍待人工查看。连通块减少不自动等于断裂改善。',
        '无测试集选模：仅第 80 轮。原始预测、checkpoint、测试数据保留在服务器，Git 仅收录指标、索引及展示图。']
    (out / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(config['out'])
    result = read(out / 'metrics.json')
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    for ax, key in zip(axes.flat, KEYS):
        ax.bar(list(result), [m[key] for m in result.values()], color=['#64748b', '#0891b2', '#d97706'][-len(result):])
        ax.set_title(key + (' (lower better)' if key == 'MAE' else ' (higher better)'))
        ax.set_ylim(0, max(m[key] for m in result.values()) * 1.18 + .00001)
        ax.grid(axis='y', alpha=.2)
        for i, m in enumerate(result.values()):
            ax.text(i, m[key], '{:.5f}'.format(m[key]), ha='center', va='bottom', fontsize=9)
    fig.suptitle('Fixed epoch 80 | test600 | PySODMetrics 1.6.2 normalize=True')
    for ext in ('png', 'svg'):
        fig.savefig(out / 'figures' / ('formal_metrics.' + ext), dpi=160)
    plt.close(fig)


def archive(out):
    require(read(out / 'status.json')['state'] in ('evaluated', 'complete', 'archive_failed'), 'Evaluation is not complete.')
    origin = git('remote', 'get-url', 'origin')
    # Reuse the source clone's authenticated transport; only this repository is allowed.
    require(origin.endswith('sanwiches/SBA-Net.git') or origin.endswith('sanwiches/SBA-Net'), 'Unexpected archive repository.')
    base = git('rev-parse', 'HEAD')
    branch = 'results/d2-evaluation-' + out.name
    prefix = 'docs/evaluation/d2/' + out.name + '/'
    selected = [p for p in out.iterdir() if p.is_file() and p.suffix in ('.json', '.csv', '.md')
                and p.name not in ('status.json', 'sync_receipt.json', 'config.json')]
    selected += list((out / 'figures').glob('*'))
    selected = [p for p in selected if p.suffix in ('.json', '.csv', '.md', '.png', '.jpg', '.svg')]
    require(all(not p.is_symlink() and p.stat().st_size < 10 * 1024**2 for p in selected), 'Unexpected archive file.')
    with tempfile.TemporaryDirectory(prefix='d2_archive_') as temp:
        env = {'GIT_INDEX_FILE': str(Path(temp) / 'index'), 'GIT_AUTHOR_NAME': 'sanwiches',
               'GIT_AUTHOR_EMAIL': '184590459+sanwiches@users.noreply.github.com',
               'GIT_COMMITTER_NAME': 'sanwiches', 'GIT_COMMITTER_EMAIL': '184590459+sanwiches@users.noreply.github.com'}
        git('read-tree', base, env=env)
        records = []
        for path in sorted(selected):
            rel = prefix + path.relative_to(out).as_posix()
            blob = git('hash-object', '-w', str(path))
            git('update-index', '--add', '--cacheinfo', '100644,' + blob + ',' + rel, env=env)
            records.append({'path': rel, 'sha256': digest(path), 'bytes': path.stat().st_size})
        tree = git('write-tree', env=env)
        commit = git('commit-tree', tree, '-p', base, env=env,
                     data=b'Archive fixed epoch-80 D2 test600 evaluation and visual diagnostics\n')
        # New branch only. Git rejects collisions and non-fast-forward updates.
        existing = git('ls-remote', '--heads', 'origin', 'refs/heads/' + branch)
        if existing:
            remote_commit = existing.split()[0]
            git('fetch', '--no-tags', 'origin', 'refs/heads/' + branch)
            require(git('rev-parse', remote_commit + '^{tree}') == tree and
                    git('rev-parse', remote_commit + '^') == base,
                    'Result branch contains different content; inspect it before retrying.')
            commit = remote_commit
        else:
            git('push', 'origin', commit + ':refs/heads/' + branch)
        verified = git('ls-remote', '--heads', 'origin', 'refs/heads/' + branch)
        require(verified.split()[0] == commit, 'Remote archive verification failed.')
    write(out / 'sync_receipt.json', {'state': 'synced', 'branch': branch, 'commit': commit,
         'url': 'https://github.com/sanwiches/SBA-Net/tree/' + branch + '/' + prefix.rstrip('/'),
         'files': records, 'verified_at': now()})
    print('ARCHIVE_URL=https://github.com/sanwiches/SBA-Net/tree/' + branch + '/' + prefix.rstrip('/'), flush=True)


def discover_predictions(root, ids):
    from d2_visual_helpers import file_map
    if not root.is_dir():
        return None
    found = []
    visited = 0
    for directory, dirs, files in os.walk(root):
        visited += 1
        require(visited < 8000, 'Prediction discovery exceeded bound; pass --s1-preds or --vgg-preds.')
        dirs[:] = [d for d in dirs if d not in ('envs', 'cache', '.git', '__pycache__', 'checkpoints', 'frozen_supervision')]
        if len([f for f in files if Path(f).suffix.lower() in ('.jpg', '.jpeg', '.png')]) == len(ids):
            mapping = file_map(Path(directory))
            if set(mapping) == set(ids):
                found.append(Path(directory))
    require(len(found) <= 1, 'Several prediction sets found under ' + str(root) + '; specify an explicit prediction directory.')
    return str(found[0]) if found else None


def worker(config):
    out = Path(config['out'])
    status = {'state': 'running', 'phase': 'preflight', 'pid': os.getpid(), 'started_at': now()}
    write(out / 'status.json', status)
    try:
        project = Path(config['project'])
        run, checkpoint, inputs = validate_training(project)
        # Import NumPy/Pillow helpers only in the inference environment, via a small subprocess.
        train_python = project / 'envs/swin_s2_namlab/bin/python'
        require(train_python.is_file(), 'Missing existing D2 inference Python.')
        eval_python = find_eval_python(config.get('eval_python'))
        dataset = Path(inputs['train_set']).parent
        config.update(checkpoint=str(checkpoint), mean_std=inputs['mean_std'],
                      images=str(dataset / 'test/image'), gt=str(dataset / 'test/gt'),
                      train_manifest_sha256=inputs['manifest_sha256'],
                      train_python=str(train_python), eval_python=str(eval_python))
        # Dataset pairing and optional baseline discovery run in the training environment.
        write(out / 'config.json', config)
        command([train_python, '-B', __file__, 'pair', '--out', out])
        config = read(out / 'config.json')
        if config.get('gpu') in ('4', '5'):
            config['gpu_uuid'] = current_gpu(int(config['gpu']))
        else:
            require(config.get('gpu') == 'cpu', 'Select physical GPU4/GPU5 or explicit CPU.')
            config['gpu_uuid'] = None
        write(out / 'config.json', config)
        for phase, python in [('infer', train_python), ('metrics', eval_python), ('plot', train_python)]:
            status.update(phase=phase, updated_at=now())
            write(out / 'status.json', status)
            with (out / (phase + '.log')).open('x', encoding='utf-8') as log:
                p = subprocess.run([str(python), '-B', __file__, phase, '--out', str(out)],
                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                     env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
            require(p.returncode == 0, phase + ' failed; see ' + str(out / (phase + '.log')))
        status.update(state='evaluated', phase='archive', updated_at=now())
        write(out / 'status.json', status)
        import zipfile
        with zipfile.ZipFile(out / 'review_packet.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.rglob('*')):
                if path.is_file() and path.name != 'review_packet.zip' and 'predictions' not in path.relative_to(out).parts:
                    z.write(path, path.relative_to(out))
        if config['push']:
            try:
                archive(out)
            except Exception:
                status.update(state='archive_failed', phase='archive', updated_at=now())
                write(out / 'status.json', status)
                raise
        status.update(state='complete', phase='complete', finished_at=now(),
                      metrics=read(out / 'metrics.json'), sync=read(out / 'sync_receipt.json') if config['push'] else None)
        write(out / 'status.json', status)
    except Exception as exc:
        status.update(state='archive_failed' if status.get('state') == 'archive_failed' else 'failed',
                      error=str(exc), traceback=traceback.format_exc(), updated_at=now())
        write(out / 'status.json', status)
        print(traceback.format_exc(), flush=True)
        raise


def split_inventory(dataset, split, image_ids, explicit=None, required=False):
    """Validate existing split lists; never invent a missing official manifest."""
    dataset = Path(dataset)
    if explicit:
        paths = [Path(explicit).expanduser().resolve()]
        require(paths[0].is_file(), 'Explicit ' + split + ' list does not exist: ' + str(paths[0]))
    else:
        candidates = [dataset / (split + '.txt'), dataset / split / (split + '.txt'),
                      dataset / 'ImageSets' / (split + '.txt'),
                      dataset / 'ImageSets/Main' / (split + '.txt'),
                      dataset / 'splits' / (split + '.txt')]
        paths = [p for p in candidates if p.is_file()]
    require(paths or not required, 'Missing ' + split + ' manifest; pass --' + split + '-list /absolute/path.')
    records = []
    for path in paths:
        rows = [Path(line.strip().replace('\\', '/')).stem
                for line in path.read_text('utf-8-sig').splitlines() if line.strip()]
        require(len(rows) == len(set(rows)) == len(image_ids) and set(rows) == set(image_ids),
                split + ' manifest has duplicate, missing or extra IDs: ' + str(path))
        records.append({'path': str(path.resolve()), 'sha256': digest(path)})
    return {'source': 'existing_manifest' if records else 'existing_split_directory_inventory',
            'manifest_verified': bool(records), 'manifests': records,
            'count': len(image_ids),
            'ids_sha256': hashlib.sha256(('\n'.join(sorted(image_ids)) + '\n').encode('utf-8')).hexdigest()}


def pair(config):
    from d2_visual_helpers import file_map
    images, gts = file_map(Path(config['images'])), file_map(Path(config['gt']))
    ids = sorted(images)
    require(len(ids) == 600 and set(gts) == set(ids), 'Expected exactly 600 image/GT pairs.')
    dataset = Path(config['images']).parent.parent
    test_evidence = split_inventory(dataset, 'test', ids, config.get('test_list'))
    train_ids = sorted(file_map(dataset / 'train/image'))
    require(len(train_ids) == 1400 and not set(ids) & set(train_ids), 'Train/test overlap or train count mismatch.')
    train_evidence = split_inventory(dataset, 'train', train_ids, config.get('train_list'), required=True)
    require(config['train_manifest_sha256'] in [r['sha256'] for r in train_evidence['manifests']],
            'Training manifest differs from the pinned D2 training input.')
    if not test_evidence['manifest_verified']:
        print('No test list found: evaluating the existing 600 paired test/image and test/gt IDs; '
              'official test-manifest identity remains unverified. No dataset file was created.', flush=True)
    config['ids'] = ids
    # Discover only under known historical evaluation directories, not train/image or dataset roots.
    for name, root in [('s1_preds', PROJECT.parent / 'SBA-Net-Swin-S1'),
                       ('vgg_preds', PROJECT.parent / 'SBA-Net/results/sbanet_s_eor_normfix_tf030_20261203_061450')]:
        if not config.get(name):
            config[name] = discover_predictions(root, ids)
    write(Path(config['out']) / 'config.json', config)
    write(Path(config['out']) / 'pairing.json', {'count': 600, 'train_count': 1400, 'overlap': 0,
        'test_split_evidence': test_evidence, 'train_split_evidence': train_evidence,
        'test_manifest_verified': test_evidence['manifest_verified'],
        'official_test_manifest_identity_verified': False,
        'test_ids': ids, 's1_predictions': config.get('s1_preds'), 'vgg_predictions': config.get('vgg_preds'),
        'gt_policy': 'Pillow L then >127', 'prediction_policy': 'uint8 PNG, original resolution, no saving min-max',
        'official_policy': 'PySODMetrics 1.6.2 normalize=True', 'diagnostic_policy': 'saved /255, fixed threshold .5'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'status', 'sync', 'worker', 'pair', 'infer', 'metrics', 'plot'))
    parser.add_argument('--project', type=Path, default=PROJECT)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--eval-python')
    parser.add_argument('--s1-preds')
    parser.add_argument('--vgg-preds')
    parser.add_argument('--test-list', help='Explicit existing test-ID manifest; optional when absent from dataset')
    parser.add_argument('--train-list', help='Explicit existing training-ID manifest; must match D2 training hash')
    parser.add_argument('--gpu', choices=('cpu', '4', '5'), default='4')
    parser.add_argument('--push', action='store_true')
    args = parser.parse_args()
    pointer = REPO / 'evaluations/latest.json'
    if args.action == 'start':
        # One evaluation controller at a time. The lock is held by the worker.
        import fcntl
        (REPO / 'evaluations').mkdir(exist_ok=True)
        lock = (REPO / 'evaluations/controller.lock').open('a+')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = args.out or REPO / 'evaluations' / ('test600_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
        out = out.resolve()
        require(not out.exists(), 'Output exists; use status/sync instead of overwriting.')
        out.mkdir(parents=True)
        config = dict(project=str(args.project.resolve()), out=str(out), eval_python=args.eval_python,
                      test_list=args.test_list, train_list=args.train_list,
                      s1_preds=args.s1_preds, vgg_preds=args.vgg_preds, gpu=args.gpu, push=args.push)
        write(out / 'config.json', config)
        write(out / 'status.json', {'state': 'queued', 'started_at': now()})
        env = dict(os.environ, D2_EVALUATION_LOCK_FD=str(lock.fileno()))
        with (out / 'controller.log').open('x') as log:
            p = subprocess.Popen([sys.executable, '-B', __file__, 'worker', '--out', str(out)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lock.fileno(),), env=env)
        write(pointer, {'out': str(out), 'pid': p.pid})
        print('D2_EVALUATION_PID=' + str(p.pid))
        print('D2_EVALUATION_OUT=' + str(out))
        print('Selected device: {}. A busy selected GPU stops evaluation; no automatic GPU fallback.'.format(args.gpu))
    else:
        out = args.out or Path(read(pointer)['out'])
        if args.action == 'status':
            print(json.dumps(read(out / 'status.json'), ensure_ascii=False, indent=2))
        elif args.action == 'sync':
            archive(out)
            status = read(out / 'status.json')
            status.update(state='complete', phase='complete', finished_at=now(),
                          metrics=read(out / 'metrics.json'), sync=read(out / 'sync_receipt.json'))
            write(out / 'status.json', status)
        else:
            globals()[args.action](read(out / 'config.json'))


if __name__ == '__main__':
    main()
