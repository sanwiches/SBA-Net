"""CPU-only independent rescoring of the supplied TransNeXt masks."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / '.sba_scoring_deps'))
import csv
import hashlib
import json
import math
import warnings
import types
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
from scipy.ndimage import distance_transform_edt
import cv2
from PIL import Image, __version__ as pillow_version
# The upstream package root eagerly imports unused context scorers. Load the
# original, unmodified scoring module directly; verify its source hashes below.
package = types.ModuleType('py_sod_metrics')
package.__path__ = [str(ROOT / '.sba_scoring_deps/py_sod_metrics')]
sys.modules['py_sod_metrics'] = package
import py_sod_metrics.sod_metrics as sod
import py_sod_metrics.sod_metrics as metrics_source
import py_sod_metrics.utils as utils_source

DATA = HERE / 'inputs'
cv2.setNumThreads(1)
warnings.filterwarnings('ignore', message='This class will be removed in the future, please use FmeasureV2 instead!')


def write_json(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def write_csv(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_gray(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(),dtype='uint8'),cv2.IMREAD_GRAYSCALE)


def one_score(pred, gt):
    fm, wf, sm, em, mae = sod.Fmeasure(), sod.WeightedFmeasure(), sod.Smeasure(), sod.Emeasure(), sod.MAE()
    for metric in (fm, wf, sm, em, mae):
        metric.step(pred=pred, gt=gt)
    f, e = fm.get_results()['fm'], em.get_results()['em']
    return {'S-measure': float(sm.get_results()['sm']),
            'Weighted-F': float(wf.get_results()['wfm']),
            'MAE': float(mae.get_results()['mae']),
            'F-adaptive': float(f['adp']), 'E-adaptive': float(e['adp']),
            'fcurve': f['curve'], 'ecurve': e['curve']}


def aggregate(results, key):
    rows = [r[key] for r in results]
    fc = np.mean(np.stack([r['fcurve'] for r in rows]), axis=0)
    ec = np.mean(np.stack([r['ecurve'] for r in rows]), axis=0)
    return {'S-measure': float(np.mean([r['S-measure'] for r in rows])),
            'Weighted-F': float(np.mean([r['Weighted-F'] for r in rows])),
            'Fmax': float(fc.max()), 'Favg': float(fc.mean()),
            'F-adaptive': float(np.mean([r['F-adaptive'] for r in rows])),
            'Emax': float(ec.max()), 'Eavg': float(ec.mean()),
            'E-adaptive': float(np.mean([r['E-adaptive'] for r in rows])),
            'MAE': float(np.mean([r['MAE'] for r in rows]))}


def binary_stats(pred, gt, threshold):
    p = pred >= threshold
    tp, fp, fn = int((p & gt).sum()), int((p & ~gt).sum()), int((~p & gt).sum())
    return {'TP': tp, 'FP': fp, 'FN': fn,
            'iou': tp/(tp+fp+fn) if tp+fp+fn else None,
            'recall': tp/(tp+fn) if tp+fn else None}


def array_summary(arr):
    if not arr.size:
        return {'min': None, 'max': None, 'mean': None, 'median': None, 'p95': None, 'p99': None}
    return {'min': int(arr.min()), 'max': int(arr.max()), 'mean': float(arr.mean()),
            'median': float(np.median(arr)), 'p95': float(np.quantile(arr, .95)),
            'p99': float(np.quantile(arr, .99))}


def task(sid):
    pp = DATA / 'predictions/transnext_micro' / (sid+'.png')
    gp = DATA / 'gt' / (sid+'.png')
    pred = read_gray(pp)
    cv_gt = read_gray(gp)
    with Image.open(gp) as im:
        gt_mode = im.mode
        pil_gt = np.array(im.convert('L'))
    assert pred is not None and cv_gt is not None and pred.shape == cv_gt.shape == pil_gt.shape
    current, historical = cv_gt > 128, pil_gt > 127
    score_current = one_score(pred, cv_gt)
    policies = {'current': score_current}
    known = [(current, score_current)]
    for label, gt in [('pillow_gt127', historical), ('opencv_gt127', cv_gt > 127), ('pillow_gt128', pil_gt > 128)]:
        reused = next((score for mask, score in known if np.array_equal(mask, gt)), None)
        if reused is None:
            reused = one_score(pred, gt.astype('uint8')*255)
            known.append((gt, reused))
        policies[label] = reused
    delta = {'id': sid, 'mode': gt_mode,
             'current_fg': int(current.sum()), 'historical_fg': int(historical.sum()),
             'symmetric_difference': int((current != historical).sum()),
             'old_only_pixels': int((historical & ~current).sum()),
             'new_only_pixels': int((current & ~historical).sum()),
             'reader_difference_at128': int(((pil_gt > 128) != current).sum()),
             'threshold_difference_opencv': int(((cv_gt > 127) != current).sum()),
             'reader_difference_at127': int(((cv_gt > 127) != historical).sum())}
    stat = binary_stats(pred, current, 128)
    gh, gw = current.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(current.astype('uint8'), connectivity=8)
    tp_per_label = np.bincount(labels[pred >= 128].ravel(), minlength=n)
    components = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        equivalent = area/(gh*gw)*352*352
        group = '<=4' if equivalent <= 4 else '(4,16]' if equivalent <= 16 else '(16,64]' if equivalent <= 64 else '>64'
        components.append({'id': sid, 'component': idx, 'area_original': area,
                           'equivalent_352_area': equivalent, 'size_bin': group,
                           'covered_pixels': int(tp_per_label[idx]),
                           'coverage': float(tp_per_label[idx]/area)})
    return {'id': sid, **policies, 'gt_policy_difference': delta,
            'binary': stat, 'fg_ratio': float(current.mean()),
            'GT_pixels': int(current.sum()), 'raw_MAE': float(np.abs(pred.astype(float)/255-current).mean()),
            'pred_min': int(pred.min()), 'pred_max': int(pred.max()),
            'components': components}


def case_analysis():
    selected = json.loads((DATA / 'selection.json').read_text())['ids']
    thresholds, summaries = [], []
    for sid in selected:
        gt = read_gray(DATA/'gt'/(sid+'.png'))>128
        dist = distance_transform_edt(~gt)
        for model in ['smt_tiny','pvtv2_b2','transnext_micro','p2t_base']:
            pred = read_gray(DATA/'predictions'/model/(sid+'.png'))
            fg_hist = np.bincount(pred[gt], minlength=256)
            bg_hist = np.bincount(pred[~gt], minlength=256)
            tp = np.cumsum(fg_hist[::-1])[::-1]
            fp = np.cumsum(bg_hist[::-1])[::-1]
            fn = int(gt.sum())-tp
            ious = tp / np.maximum(tp+fp+fn, 1)
            best = int(np.argmax(ious[1:])+1)
            binary = pred>=128
            fps = binary & ~gt
            summary = {'id': sid, 'model': model,
                       **{'pred_'+k:v for k,v in array_summary(pred).items()},
                       **{'foreground_'+k:v for k,v in array_summary(pred[gt]).items()},
                       **{'background_'+k:v for k,v in array_summary(pred[~gt]).items()},
                       **binary_stats(pred, gt, 128),
                       'FP_farther_than5px': int((fps & (dist>5)).sum()),
                       'FP_farther_than10px': int((fps & (dist>10)).sum()),
                       'oracle_best_raw_threshold': best, 'oracle_best_iou': float(ious[best]),
                       'oracle_is_diagnostic_only': True}
            summaries.append(summary)
            for threshold in [1,3,13,26,51,77,128,179,230]:
                thresholds.append({'id':sid,'model':model,'gray_threshold':threshold,
                                   **binary_stats(pred,gt,threshold)})
    write_csv('case_gray_statistics.csv', summaries)
    write_csv('case_threshold_diagnostics.csv', thresholds)
    return summaries


def main():
    environment = {'numpy': np.__version__, 'scipy': scipy.__version__, 'opencv': cv2.__version__,
                   'Pillow': pillow_version, 'python': sys.version,
                   'module_loading': 'unmodified sod_metrics.py and utils.py, bypassing unused package-root context scorers',
                   'sources': {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                               for m in [metrics_source, utils_source]}}
    exported = json.loads((DATA/'scoring_environment.json').read_text())
    assert environment['sources'] == exported['source_sha256']
    history = {r['id']:r for r in csv.DictReader((ROOT/'SBA_audit_seed10_20261216/historical_early_mit_per_image.csv').open(encoding='utf-8-sig',newline=''))}
    with (DATA/'records/transnext_micro/test600.csv').open(encoding='utf8',newline='') as stream:
        original_rows = {r['id']:r for r in csv.DictReader(stream)}
    ids = sorted(original_rows)
    assert len(ids) == 600
    assert {p.stem for p in (DATA/'gt').glob('*.png')} == set(ids)
    assert {p.stem for p in (DATA/'predictions/transnext_micro').glob('*.png')} == set(ids)
    for sid in ids:
        assert hashlib.sha256((DATA/'gt'/(sid+'.png')).read_bytes()).hexdigest() == history[sid]['gt_sha256']
    for p in (DATA/'images').glob('*.jpg'):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == history[p.stem]['image_sha256']
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(task,ids,chunksize=1),1):
            rows.append(result)
            if i%25==0:
                print('Scored {}/600'.format(i),flush=True)
    expected = json.loads((DATA/'records/transnext_micro/metrics.json').read_text())['metrics']
    scores = {p:aggregate(rows,p) for p in ['current','pillow_gt127','opencv_gt127','pillow_gt128']}
    deltas = {k:scores['current'][k]-expected[k] for k in expected}
    scalar_rows = []
    for row in rows:
        orig = original_rows[row['id']]
        for key in ['TP','FP','FN']:
            assert row['binary'][key] == int(orig[key])
        if row['GT_pixels']:
            for key in ['iou','recall']:
                assert abs(row['binary'][key]-float(orig[key])) < 1e-12
        scalar_rows.append({'id':row['id'],'GT_pixels':row['GT_pixels'], 'fg_ratio':row['fg_ratio'],
                            'pred_min':row['pred_min'],'pred_max':row['pred_max'],'raw_MAE':row['raw_MAE'],
                            **row['binary'], **{k:v for k,v in row['current'].items() if not k.endswith('curve')},
                            **{'historical_'+k:v for k,v in row['pillow_gt127'].items() if not k.endswith('curve')}})
    write_csv('transnext_600_recomputed.csv',scalar_rows)
    components = [c for row in rows for c in row['components']]
    write_csv('connected_component_proxy.csv',components)
    component_groups = {}
    for label in ['<=4','(4,16]','(16,64]','>64']:
        cs=[c for c in components if c['size_bin']==label]
        component_groups[label]={'count':len(cs),'no_overlap_count':sum(c['covered_pixels']==0 for c in cs),
                                'coverage_at_least_half_count':sum(c['coverage']>=.5 for c in cs),
                                'mean_coverage':float(np.mean([c['coverage'] for c in cs])) if cs else None}
    cases=case_analysis()
    changed=[r['gt_policy_difference'] for r in rows if r['gt_policy_difference']['symmetric_difference']]
    previous=json.loads((ROOT/'sba_five/validation/reported_suite_seed10_20261216.json').read_text())['historical_reference']['metrics']
    report={'verification_status':'VERIFIED_FOR_MASK_RESCORING_ONLY',
            'scope':'independent CPU scoring of supplied masks, not training/inference reproduction',
            'environment':environment,'images_scored':600,'original_metrics':expected,
            'recomputed_metrics':scores,'delta_current_recomputed_minus_reported':deltas,
            'max_abs_metric_difference':max(abs(v) for v in deltas.values()),
            'GT_policy_differences':changed,
            'gt_pixel_symmetric_difference_total':sum(r['symmetric_difference'] for r in changed),
            'same_GT_files_as_historical':True,'all_600_binary_CSV_counts_recomputed':True,
            'historical_MiT_control_metrics':previous,
            'delta_harmonized_transnext_minus_historical_MiT':{k:scores['pillow_gt127'][k]-previous[k] for k in expected},
            'connected_component_proxy':component_groups,
            'cases':cases,
            'notes':['Oracle case thresholds use test GT for diagnosis only; not chosen model settings or valid improved test scores.',
                     'Connected components are annotation proxies, not semantic object instances.',
                     'Matching mask scores does not verify training weights or random-seed robustness.']}
    write_json('rescore.json',report)
    np.savez_compressed(HERE/'metric_curves.npz',ids=np.array(ids),
                        fcurve_current=np.stack([r['current']['fcurve'] for r in rows]),
                        ecurve_current=np.stack([r['current']['ecurve'] for r in rows]),
                        fcurve_historical=np.stack([r['pillow_gt127']['fcurve'] for r in rows]),
                        ecurve_historical=np.stack([r['pillow_gt127']['ecurve'] for r in rows]))
    assert report['max_abs_metric_difference']<1e-9
    print(json.dumps({'scoring':'passed','max_abs_difference':report['max_abs_metric_difference'],
                      'current':scores['current'],'historical_GT_policy':scores['pillow_gt127'],
                      'GT_changed_images':len(changed),'GT_symmetric_difference':report['gt_pixel_symmetric_difference_total'],
                      'component_proxy':component_groups}),flush=True)


if __name__=='__main__':
    main()
