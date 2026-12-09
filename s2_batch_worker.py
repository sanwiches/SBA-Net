"""Real B=4 S2 forward/backward; no optimizer update, checkpoint or training loop."""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import sys
import traceback
import types

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
from s2_common import (require, project_root, source_guard, file_hash, write_json,
                       within, relative_path, gpu_sample, idle_gpus, git)
from s2_checks import original_reference, tensor_fingerprint, dataset_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    root = project_root(ROOT)
    run = args.run_dir.resolve()
    require(run.parent == root / 'runs' and run.name.startswith('check_') and not run.is_symlink(), 'Unexpected worker output')
    status = {'state': 'checking', 'training_started': False, 'optimizer_updates': 0}
    write_json(run / 'worker_status.json', status)
    try:
        manifest = source_guard(root)
        start_commit = git(root, 'rev-parse', 'HEAD')
        config = json.loads((root / 'configs/s2.json').read_text('utf-8'))
        require(config['region_weights'] == [0, 0.15, 0.35] and config['original_loss_weight'] == 1 and
                config['batch_size'] == 4 and config['input_size'] == 352, 'Unexpected S2 recipe')
        records = {r['image_id']: r for r in json.loads((root / 'cache/preparation/per_image.json').read_text('utf-8'))}
        require(len(records) == 1400, 'Expected all 1400 cache records')
        assets = json.loads((root / 'provenance/assets.json').read_text('utf-8'))
        for rel, expected in assets['weights'].items():
            require(file_hash(relative_path(root, rel)) == expected, 'Pretrained weight changed: ' + rel)
        # This check happens before torch/config is imported or a CUDA context is created.
        selection = json.loads((run / 'gpu_selection.json').read_text('utf-8'))['selected']
        require(selection and selection['index'] in (2, 3, 4, 5), 'GPU1 and GPUs outside 2-5 are forbidden')
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == selection['uuid'], 'Visible CUDA device is not the selected UUID')
        fresh = gpu_sample()
        eligible = idle_gpus(fresh)
        require(selection['index'] in eligible and eligible[selection['index']]['uuid'] == selection['uuid'],
                'Selected GPU is no longer idle; no CUDA work was started')
        write_json(run / 'gpu_immediately_before_cuda.json', fresh)
        import numpy as np
        import torch
        import torchvision
        import timm
        import cv2
        require(torch.__version__ == '2.1.2+cu118' and torchvision.__version__ == '0.16.2+cu118' and
                timm.__version__ == '0.9.16' and np.__version__ == '1.23.5', 'S2 environment differs from S1')
        for mod in (torch, torchvision, timm, np, cv2):
            require(within(mod.__file__, root / 'envs/swin_s2_namlab'), 'Package resolves outside S2 environment')
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected exactly one selected CUDA GPU')
        torch.cuda.set_device(0)
        require(torch.cuda.mem_get_info()[0] >= 22000 * 1024 ** 2, 'Selected GPU lacks memory after context initialization')
        from config.config import cfg
        saved = json.loads((root / 'provenance/s1_run_config.json').read_text('utf-8'))
        for category, values in saved['resolved_config'].items():
            if hasattr(cfg, category):
                for name, value in values.items():
                    setattr(getattr(cfg, category), name, value)
        local = json.loads((root / 'provenance/local_inputs.json').read_text('utf-8'))
        cfg.DATASET.TRAIN_SET = local['train_set']
        cfg.DATASET.MEAN_STD = local['mean_std']
        cfg.MODEL.NAME = 'SSBANet_SwinTiny_NAMLab_S2'
        cfg.LOG.SAVE_DIR = str(run / 'logs')
        cfg.CKPT.SAVE_DIR = str(run / 'checkpoints_not_created')
        cfg.IS_TRAIN = True
        os.environ['SBANET_BOUNDARY_DIR'] = str(root / 'frozen_supervision/boundary')
        trainer = importlib.import_module('core.train.trainer_SSBANet')
        loader = importlib.import_module('core.data.data_loader_fetch4')
        loss_module = importlib.import_module('model.loss_function.train_loss')
        from sbanet_swin import SSBANetSwinTiny
        from namlab.data import region_dataset
        from namlab.losses import auxiliary_loss, baseline_loss_function
        random.seed(10); np.random.seed(10); torch.manual_seed(10); torch.cuda.manual_seed_all(10)
        torch.backends.cudnn.benchmark = saved['resolved_config']['CUDNN']['BENCHMARK']
        torch.backends.cudnn.deterministic = saved['resolved_config']['CUDNN']['DETERMINISTIC']
        model = SSBANetSwinTiny(pretrained=True,
            swin_checkpoint=str(root / 'assets/weights/swin_tiny_patch4_window7_224.pth'),
            stem_checkpoint=str(root / 'assets/weights/vgg16_bn-6c64b313.pth'))
        initial_state = tensor_fingerprint(model.state_dict().items())
        parameters_before = tensor_fingerprint(model.named_parameters())
        from s2_training_support import validate_initial_state
        parent_proof = json.loads((root / 'provenance/accepted_batch_check.json').read_text('utf-8'))
        validate_initial_state(parent_proof, initial_state, parameters_before)
        buffers_before = {k: v.detach().cpu().clone() for k, v in model.named_buffers()}
        model = model.cuda()
        dataset = region_dataset(loader.MyDataSet, cfg.DATASET.TRAIN_SET,
            root / 'cache/region_targets', records, p=cfg.TRAIN.DEFAULT_AUG_P)
        base_dataset = loader.MyDataSet(cfg.DATASET.TRAIN_SET, p=cfg.TRAIN.DEFAULT_AUG_P)
        edge_cases = dataset_checks(dataset, base_dataset, ['0046', '0467', '0736', '1034'])
        require(all(not any(r['aux_valid_pixels']) for r in edge_cases if r['image_id'] in ('0467', '0736')),
                'An empty-scribble sample acquired auxiliary supervision')
        generator = torch.Generator().manual_seed(10)
        order = torch.randperm(len(dataset), generator=generator).tolist()
        positive, positive_pixels = None, 0
        for index, value in enumerate(dataset.edge_list):
            im = cv2.imread(str(value), cv2.IMREAD_GRAYSCALE)
            require(im is not None, 'Cannot read copied frozen boundary')
            im = cv2.resize(im, (352, 352), interpolation=cv2.INTER_NEAREST)
            amount = int(np.isin(im, [100, 150]).sum())
            if amount:
                positive, positive_pixels = index, amount
                break
        require(positive is not None, 'No positive boundary remains at 352')
        order = [positive] + [i for i in order if i != positive]
        check_loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, order[:4]), batch_size=4,
            shuffle=False, num_workers=0, pin_memory=True, generator=torch.Generator().manual_seed(10))
        batch = next(iter(check_loader))
        baseline = tuple(t.cuda().float() for t in batch['baseline'])
        targets, masks = batch['region_targets'].cuda(), batch['region_masks'].cuda()
        require(tuple(baseline[0].shape) == (4, 3, 352, 352) and baseline[1].sum() > 0 and masks.sum() > 0,
                'Expected a real B=4 batch exercising both supervision paths')
        require(int(torch.isin(baseline[3], torch.tensor([100., 150.], device='cuda')).sum()) > 0,
                'Boundary-positive coverage missing')
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
            smooth_loss=loss_module.smoothness_loss(size_average=True), loss_lsc=loss_module.LocalSaliencyCoherence().cuda(),
            loss_lsc_kernels_desc_defaults=[{'weight': 1, 'xy': 6, 'rgb': 0.1}], loss_lsc_radius=5)
        optimizer = trainer.parser_optimizer(cfg, model)
        steps = {'actual': 0}
        def forbidden_step(*args, **kwargs):
            steps['actual'] += 1
            raise AssertionError('Optimizer updates are forbidden in this check')
        optimizer.step = forbidden_step
        feature_shapes = []
        hook = model.backbone.register_forward_hook(lambda mod, inputs, outputs: feature_shapes.extend([list(t.shape) for t in outputs]))
        torch.cuda.reset_peak_memory_stats(0)
        reference, (edge_logits, sal_logits) = original_reference(trainer, model, baseline, context, optimizer)
        hook.remove()
        expected_shapes = [[4, c, size, size] for c, size in zip((64, 128, 256, 512, 512), (352, 176, 88, 44, 22))]
        require(feature_shapes == expected_shapes and tuple(edge_logits.shape) == tuple(sal_logits.shape) == (4, 1, 352, 352),
                'S1 feature/output interface changed')
        original_sha = manifest['files']['src/core/train/trainer_SSBANet.py']
        calculate = baseline_loss_function(root / 'src/core/train/trainer_SSBANet.py', original_sha)
        parts = calculate(context, *baseline[:3], baseline[3].squeeze(1), baseline[4], edge_logits, sal_logits)
        zero_aux, zero_terms = auxiliary_loss(sal_logits, targets, masks, (0., 0., 0.))
        torch.testing.assert_close(parts['loss'] + zero_aux, reference, rtol=0, atol=0)
        expected_grads = torch.autograd.grad(reference, (edge_logits, sal_logits), retain_graph=True)
        actual_grads = torch.autograd.grad(parts['loss'] + zero_aux, (edge_logits, sal_logits), retain_graph=True)
        for actual, expected in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        del reference, zero_aux, zero_terms, expected_grads, actual_grads
        auxiliary, terms = auxiliary_loss(sal_logits, targets, masks, config['region_weights'])
        manual = 0.15 * terms[1] + 0.35 * terms[2]
        torch.testing.assert_close(auxiliary, manual, rtol=0, atol=0)
        # Altering the ignored coarse channel must not change loss or gradients.
        altered = targets.clone()
        altered[:, 0] = 1 - altered[:, 0]
        alternative, _ = auxiliary_loss(sal_logits, altered, masks, config['region_weights'])
        torch.testing.assert_close(auxiliary, alternative, rtol=0, atol=0)
        first_grad = torch.autograd.grad(auxiliary, sal_logits, retain_graph=True)[0]
        second_grad = torch.autograd.grad(alternative, sal_logits, retain_graph=True)[0]
        torch.testing.assert_close(first_grad, second_grad, rtol=0, atol=0)
        del altered, alternative, first_grad, second_grad, manual
        aux_gradient = torch.autograd.grad(auxiliary, sal_logits, retain_graph=True)[0]
        require(torch.isfinite(aux_gradient).all() and aux_gradient.abs().sum() > 0, 'Auxiliary saliency gradient invalid')
        del aux_gradient
        total = parts['loss'] + auxiliary
        require(all(torch.isfinite(t).all() for t in list(parts.values()) + terms + [total]), 'Nonfinite loss')
        scaler = torch.cuda.amp.GradScaler()
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        unused = json.loads((root / 'provenance/s1_unused_parameters.json').read_text('utf-8'))
        allowed = {n for n, p in model.named_parameters() if n.split('.')[0] in unused['roots']}
        require(len(allowed) == unused['parameter_tensor_count'], 'Historical unused-parameter scope changed')
        missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None and n not in allowed]
        nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        require(not missing and not nonfinite, 'Missing or nonfinite gradients: ' + str({'missing': missing, 'nonfinite': nonfinite}))
        groups = ['backbone.stem', 'backbone.patch_embed'] + ['backbone.stages.' + str(i) for i in range(4)] + \
                 ['backbone.projections.' + str(i) for i in range(4)] + ['BEM', 'DA0', 'DA1', 'fc_boundary_out', 'final_sal_seg']
        norms = {group: sum(float(p.grad.abs().sum()) for name, p in model.named_parameters()
                           if name.startswith(group + '.') and p.grad is not None) for group in groups}
        require(all(v > 0 for v in norms.values()), 'No gradient reached an active model branch')
        require(tensor_fingerprint(model.named_parameters()) == parameters_before and not steps['actual'] and not optimizer.state,
                'Learnable parameters or optimizer state changed')
        for name, module in list(sys.modules.items()):
            if name.split('.')[0] in ('core', 'config', 'model', 'namlab', 'sbanet_swin') and getattr(module, '__file__', None):
                require(within(module.__file__, root / 'src'), 'Project import escaped S2: ' + name)
        source_guard(root)
        for rel, expected in assets['weights'].items():
            require(file_hash(relative_path(root, rel)) == expected, 'Pretrained weight changed during check')
        require(git(root, 'rev-parse', 'HEAD') == start_commit and not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'S2 Git source state changed during check')
        result = {'state': 'passed', 'training_started': False, 'optimizer_updates': 0,
            'code_commit': start_commit, 'seed': 10, 'batch_size': 4,
            'image_ids': list(batch['image_id']), 'flipped': batch['flipped'].tolist(),
            'batch_policy': 'Check-only positive-boundary coverage; does not claim historical S1 shuffle replay.',
            'coverage_positive_pixels_at_352': positive_pixels, 'feature_shapes': feature_shapes,
            'output_shapes': [list(edge_logits.shape), list(sal_logits.shape)],
            'baseline_loss_equal_at_zero_region_weights': True, 'baseline_logit_gradients_equal': True,
            'auxiliary_gradient_finite_nonzero': True, 'all_active_gradients_finite': True,
            'active_branch_gradient_L1': norms, 'learnable_parameters_unchanged': True,
            'original_Trainer_constructor_or_run_called': False, 'original_private_method_reference_used': True,
            'baseline_losses': {k: float(v.detach()) for k, v in parts.items()},
            'auxiliary_raw_BCE': [float(v.detach()) for v in terms], 'auxiliary_weighted': float(auxiliary.detach()),
            'total_loss': float(total.detach()), 'region_weights': config['region_weights'],
            'coarse_zero_and_weight_transfer_verified': True,
            'aux_valid_pixels_by_slot': masks.sum(dim=(0, 2, 3)).tolist(),
            'initial_model_state_sha256': initial_state, 'initial_parameter_sha256': parameters_before,
            'initialization': model.backbone.initialization,
            'initialization_comparison': 'Same audited model sources, seed10 and ImageNet files as S1. No historical S1 initial-state hash was recorded; byte identity is not asserted.',
            'empty_and_flip_checks': edge_cases, 'original_unused_parameter_tensors': len(allowed),
            'batchnorm_buffers_changed_in_disposable_process': [k for k, v in model.named_buffers() if not torch.equal(v.detach().cpu(), buffers_before[k])],
            'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated(0) / 1024 ** 2,
            'physical_gpu': selection, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
            'environment': {'torch': torch.__version__, 'torchvision': torchvision.__version__, 'timm': timm.__version__, 'numpy': np.__version__}}
        write_json(run / 'batch_check.json', result)
        status['state'] = 'passed'
        print('S2 REAL B=4 FORWARD/BACKWARD: PASS | OPTIMIZER UPDATES: 0', flush=True)
    except Exception as e:
        status.update(state='failed', error='{}: {}'.format(type(e).__name__, e))
        write_json(run / 'failure.json', {'error': status['error'], 'traceback': traceback.format_exc(),
                   'training_started': False, 'optimizer_updates': 0})
        raise
    finally:
        write_json(run / 'worker_status.json', status)


if __name__ == '__main__':
    main()
