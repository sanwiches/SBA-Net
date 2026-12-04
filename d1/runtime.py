"""MiT-B1 + SpatialPath training; preserve the frozen baseline loss AST."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types
import traceback
from d1.common import (ROOT, base_guard, code_state, config, digest, environment_record,
                       fingerprint, fresh_run, gpu_guard, implementation_digest, model_guard, preparation,
                       project_lock, read_json, write_new)

UNUSED = {'edge_lager', 'rcab_feat', 'sal_conv', 'edge_conv', 'rcab_sal_edge', 'fuse_semantic_boundary', 'fused_edge_sal'}
GROUPS = ['backbone.spatial', 'backbone.project_stage1', 'backbone.project_stage2',
          'backbone.project_stage3', 'backbone.project_stage4', 'backbone.fuse',
          'BEM', 'DA0', 'DA1', 'final_sal_seg', 'fc_boundary_out'] + ['backbone.mit.block%d' % i for i in range(1, 5)]


def bootstrap(cfg, run):
    gpu = gpu_guard()
    expected_prefix = (ROOT / 'environments/d1_mitb1_py38').resolve()
    from d1.environment_snapshot_reference import verify_manifest
    verify_manifest(expected_prefix, read_json(expected_prefix / 'snapshot_manifest.json'))
    import numpy as np
    import torch
    if Path(sys.prefix).resolve() != expected_prefix:
        raise RuntimeError('Use this experiment independent environments/d1_mitb1_py38/bin/python')
    if torch.__version__ != '2.1.2+cu118' or np.__version__ != '1.24.1':
        raise RuntimeError('Verified MiT dependency versions differ')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible CUDA device required')
    torch.cuda.set_device(0)
    vendor = ROOT / 'vendor/mit_source'
    sys.path.insert(0, str(vendor))
    from config.config import cfg as legacy
    spec, records, prep = preparation(cfg)
    legacy.TRAIN.BATCH_SIZE = cfg['batch_size']
    legacy.TRAIN.TRAIN_IMG_SIZE = cfg['input_size']
    legacy.TRAIN.BASE_LR = cfg['optimizer']['lr']
    legacy.TRAIN.WEIGHT_DECAY = cfg['optimizer']['weight_decay']
    legacy.TRAIN.EPOCHS = cfg['epochs']
    legacy.TRAIN.OPTIMIZER = 'adam'
    legacy.TRAIN.LR_SCHEDULE = 'exponential'
    legacy.TRAIN.LR_POWER = 0.9
    legacy.TRAIN.DEVICE = 'cuda:0'
    legacy.MODEL.NAME = 'SSBANet_MiT_B1'
    legacy.MODEL.BACKBONE = 'mit_b1_spatialpath'
    legacy.DATASET.TRAIN_SET = str(Path(spec['dataset_root']) / 'train')
    legacy.DATASET.MEAN_STD = spec['mean_std']['path']
    legacy.LOG.SAVE_DIR = str(run / 'logs')
    legacy.CKPT.SAVE_DIR = str(run / 'checkpoints')
    os.environ['SBANET_BOUNDARY_DIR'] = spec['boundary_bank']['path']
    from namlab.compat import prepare_tensorboard_import
    prepare_tensorboard_import()
    from core.data.data_loader_fetch4 import MyDataSet
    from model.networks.SSBANet_MiT_B1 import SSBANet_MiT_B1
    from model.loss_function import train_loss
    from core.train import trainer_SSBANet
    from namlab.data import region_dataset
    from namlab.losses import baseline_loss_function
    from namlab.check_runtime import dataset_checks
    # Imports in the original loader/trainer reset seeds. Set all seeds after imports.
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark = cfg['cudnn']['benchmark']
    torch.backends.cudnn.deterministic = cfg['cudnn']['deterministic']
    model = SSBANet_MiT_B1(pretrained_path=cfg['pretrained']).cuda()
    source_file = Path(sys.modules[SSBANet_MiT_B1.__module__].__file__).resolve()
    if vendor.resolve() not in source_file.parents:
        raise RuntimeError('Model did not come from the captured user source')
    initial = fingerprint(model.state_dict().items())
    dataset = region_dataset(MyDataSet, legacy.DATASET.TRAIN_SET, prep / 'targets', records)
    base_dataset = MyDataSet(dataset_dir=legacy.DATASET.TRAIN_SET)
    edge_checks = dataset_checks(dataset, base_dataset, ['0046', '0467', '0736', '1034'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=True,
                num_workers=0, drop_last=True, pin_memory=True, generator=generator)
    context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
        smooth_loss=train_loss.smoothness_loss(size_average=True),
        loss_lsc=train_loss.LocalSaliencyCoherence().cuda(),
        loss_lsc_kernels_desc_defaults=[{'weight': 1, 'xy': 6, 'rgb': 0.1}], loss_lsc_radius=5)
    trainer_path = ROOT / 'core/train/trainer_SSBANet.py'
    calculate = baseline_loss_function(trainer_path, digest(trainer_path))
    optimizer = trainer_SSBANet.parser_optimizer(legacy, model)
    state = dict(config=cfg, implementation_sha256=implementation_digest(), initial_model_state_sha256=initial,
                 model_sources_lock_sha256=digest(ROOT / 'provenance/d1/mit_sources.lock.json'),
                 inputs_lock_sha256=digest(ROOT / 'provenance/namlab/server_inputs_20261204.lock.json'),
                 preparation_lock_sha256=digest(ROOT / 'provenance/namlab/preparation_20261204.lock.json'),
                 pretrained_sha256=digest(cfg['pretrained']), environment=environment_record(),
                 environment_snapshot_sha256=digest(expected_prefix / 'snapshot_manifest.json'),
                 gpu=gpu, edge_case_and_flip_checks=edge_checks)
    return torch, model, loader, context, calculate, optimizer, trainer_SSBANet, state


def move_batch(batch, torch):
    baseline = [v.cuda().float() for v in batch['baseline']]
    return baseline, batch['region_targets'].cuda().float(), batch['region_masks'].cuda().float()


def finite_gradients(model, torch, require_groups=True):
    norms = {}
    for name, value in model.named_parameters():
        if not value.requires_grad:
            continue
        if value.grad is None and name.split('.')[0] not in UNUSED:
            raise AssertionError('Active parameter missing gradient: ' + name)
        if value.grad is not None and not torch.isfinite(value.grad).all():
            raise AssertionError('Nonfinite gradient: ' + name)
    if require_groups:
        for group in GROUPS:
            norms[group] = sum(float(p.grad.abs().sum()) for name, p in model.named_parameters()
                               if name.startswith(group + '.') and p.grad is not None)
            if norms[group] <= 0:
                raise AssertionError('No gradient reached ' + group)
    return norms


def compute(context, calculate, baseline, outputs, targets, masks, weights):
    from namlab.losses import auxiliary_loss
    parts = calculate(context, baseline[0], baseline[1], baseline[2], baseline[3].squeeze(1), baseline[4], *outputs)
    extra, terms = auxiliary_loss(outputs[1], targets, masks, weights)
    return parts['loss'] + extra, parts, extra, terms


def check_batch(torch, model, loader, context, calculate, optimizer, trainer_module, cfg):
    from namlab.check_runtime import original_reference
    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    old_buffers = {n: p.detach().cpu().clone() for n, p in model.named_buffers()}
    batch = next(iter(loader))
    baseline, targets, masks = move_batch(batch, torch)
    if baseline[1].sum() <= 0 or masks.sum() <= 0:
        raise AssertionError('Selected batch must exercise scribble and region supervision')
    def forbidden(*args, **kwargs):
        raise AssertionError('Check mode forbids optimizer updates')
    optimizer.step = forbidden
    reference, outputs = original_reference(trainer_module, model, baseline, context, optimizer)
    zero, parts, _, _ = compute(context, calculate, baseline, outputs, targets, masks, [0., 0., 0.])
    torch.testing.assert_close(zero, reference, rtol=0, atol=0)
    expected = torch.autograd.grad(reference, outputs, retain_graph=True)
    actual = torch.autograd.grad(zero, outputs, retain_graph=True)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    total, parts, extra, terms = compute(context, calculate, baseline, outputs, targets, masks, cfg['region_weights'])
    # Test the nonzero auxiliary path even in the control group's check.
    from namlab.losses import auxiliary_loss
    active_extra, _ = auxiliary_loss(outputs[1], targets, masks)
    aux_grad = torch.autograd.grad(active_extra, outputs[1], retain_graph=True)[0]
    if not torch.isfinite(aux_grad).all() or aux_grad.abs().sum() <= 0:
        raise AssertionError('Auxiliary gradient is invalid')
    if not all(torch.isfinite(v).all() for v in [total, extra] + list(parts.values()) + terms):
        raise AssertionError('Nonfinite loss')
    scaler = torch.cuda.amp.GradScaler()
    scaler.scale(total).backward()
    scaler.unscale_(optimizer)
    norms = finite_gradients(model, torch)
    if optimizer.state:
        raise AssertionError('Check mode created optimizer state')
    for name, value in model.named_parameters():
        if not torch.equal(value.detach().cpu(), before[name]):
            raise AssertionError('Check changed learnable parameter: ' + name)
    return dict(state='passed', optimizer_updates=0, training_started=False,
                learnable_parameters_unchanged=True, original_loss_value_equal=True,
                original_logit_gradients_equal=True, batch_IDs=list(batch['image_id']),
                baseline_losses={k: float(v.detach()) for k, v in parts.items()},
                auxiliary_raw_BCE=[float(v.detach()) for v in terms], auxiliary_weighted=float(extra.detach()),
                total_loss=float(total.detach()), active_branch_gradient_L1=norms,
                batchnorm_buffers_changed=[n for n, p in model.named_buffers() if not torch.equal(p.detach().cpu(), old_buffers[n])])


def verify_report(report, state, cfg, group):
    report = Path(report)
    result = read_json(report)
    resolved = read_json(report.parent / 'resolved.json')
    if group == 'check':
        if result.get('state') != 'passed' or result.get('optimizer_updates') != 0 or not result.get('learnable_parameters_unchanged'):
            raise ValueError('A passed zero-update check is required')
        if resolved['config'] != cfg:
            raise ValueError('Check configuration differs')
    elif resolved['config']['group'] != 'B1' or result.get('state') != 'complete':
        raise ValueError('R1 requires a completed paired B1 control')
    for key in ('implementation_sha256', 'initial_model_state_sha256', 'model_sources_lock_sha256', 'inputs_lock_sha256',
                'preparation_lock_sha256', 'pretrained_sha256', 'environment_snapshot_sha256'):
        if resolved[key] != state[key]:
            raise ValueError('Paired/check provenance differs: ' + key)
    return result


def train(torch, model, loader, context, calculate, optimizer, cfg, run):
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler()
    traces = []
    updates = 0
    with (run / 'epochs.jsonl').open('x', encoding='utf-8') as stream:
        for epoch in range(1, 81):
            model.train()
            trace = hashlib.sha256()
            sums = [0., 0., 0.]
            lr = optimizer.param_groups[0]['lr']
            for batch in loader:
                trace.update(json.dumps([batch['image_id'], batch['flipped'].tolist()], separators=(',', ':')).encode())
                baseline, targets, masks = move_batch(batch, torch)
                optimizer.zero_grad()
                outputs = model(baseline[0])
                total, parts, extra, terms = compute(context, calculate, baseline, outputs, targets, masks, cfg['region_weights'])
                if not torch.isfinite(total):
                    raise FloatingPointError('Nonfinite total loss')
                scaler.scale(total).backward()
                scaler.unscale_(optimizer)
                finite_gradients(model, torch, require_groups=False)
                scaler.step(optimizer); scaler.update(); updates += 1
                for i, value in enumerate((total, parts['loss'], extra)):
                    sums[i] += float(value.detach())
            traces.append(trace.hexdigest())
            row = dict(epoch=epoch, lr=lr, mean_total=sums[0]/len(loader),
                       mean_baseline=sums[1]/len(loader), mean_aux=sums[2]/len(loader),
                       data_trace_sha256=traces[-1], optimizer_updates=updates)
            stream.write(json.dumps(row) + '\n'); stream.flush()
            print(json.dumps(row), flush=True)
            if epoch >= cfg['save_from_epoch']:
                checkpoint = run / 'checkpoints' / ('%d-ckpt.pth' % epoch)
                checkpoint.parent.mkdir(exist_ok=True)
                if checkpoint.exists():
                    raise FileExistsError(str(checkpoint))
                torch.save({'net': model.state_dict(), 'adam': optimizer.state_dict(), 'epoch': epoch - 1}, str(checkpoint))
                # Preserve original placement: step only after a saved epoch (20..80).
                scheduler.step()
    final = run / 'checkpoints/80-ckpt.pth'
    return dict(state='complete', checkpoint=str(final), checkpoint_sha256=digest(final),
                checkpoint_bytes=final.stat().st_size, optimizer_updates=updates, data_trace_sha256=traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/d1/region.json')
    parser.add_argument('--mode', choices=['plan', 'check', 'train'], default='check')
    parser.add_argument('--check-report')
    parser.add_argument('--pair-report', help='B1 train_complete.json, required for R1 training')
    args = parser.parse_args()
    cfg = config(args.config)
    base_guard()
    if args.mode == 'plan':
        print(json.dumps(dict(config=cfg, training_started=False, model_source_available=(ROOT / 'provenance/d1/mit_sources.lock.json').exists()), indent=2))
        return
    model_guard()
    code = code_state()
    if args.mode == 'train' and (code['status'] or not args.check_report or (cfg['group'] == 'R1' and not args.pair_report)):
        parser.error('Formal training requires clean committed source, a passed --check-report, and R1 paired B1 --pair-report')
    run = fresh_run(args.mode + '_' + cfg['group'])
    write_new(run / 'request.json', dict(mode=args.mode, code=code, config=cfg))
    try:
        with project_lock():
            torch, model, loader, context, calculate, optimizer, trainer_module, resolved = bootstrap(cfg, run)
            resolved.update(code=code, config_sha256=digest(args.config), mode=args.mode)
            write_new(run / 'resolved.json', resolved)
            if args.mode == 'check':
                result = check_batch(torch, model, loader, context, calculate, optimizer, trainer_module, cfg)
                base_guard(); model_guard()
                if digest(cfg['pretrained']) != cfg['pretrained_sha256']:
                    raise AssertionError('Initialization file changed during check')
                write_new(run / 'check.json', result)
                print('ORIGINAL_LOSS_AND_GRADIENTS: PASS | OPTIMIZER_UPDATES: 0 | TRAINING_STARTED: NO')
            else:
                verify_report(args.check_report, resolved, cfg, 'check')
                pair = verify_report(args.pair_report, resolved, cfg, 'B1') if cfg['group'] == 'R1' else None
                result = train(torch, model, loader, context, calculate, optimizer, cfg, run)
                if pair and result['data_trace_sha256'] != pair['data_trace_sha256']:
                    raise AssertionError('B1/R1 data order or augmentation trajectory differs')
                base_guard(); model_guard()
                write_new(run / 'train_complete.json', result)
            print('RESULT_DIRECTORY:', run)
    except Exception as exc:
        write_new(run / 'failure.json', dict(state='failed', mode=args.mode, error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
