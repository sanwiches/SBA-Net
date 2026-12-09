"""Fresh, fixed-protocol 80-epoch Swin-S2 training in the independent S2 environment."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'src'))
from s2_common import (require, project_root, source_guard, file_hash, write_json, relative_path,
    within, gpu_sample, idle_gpus, git, verify_git_target, now)
from s2_training_support import (validate_protocol, accepted_check, validate_initial_state,
    run_path, milestone_snapshot, sync_results)
from s2_train_loop import train_one_epoch, finish_epoch
from s2_checks import tensor_fingerprint


def validate_inputs(root, report):
    local = json.loads((root / 'provenance/local_inputs.json').read_text('utf-8'))
    assets = json.loads((root / 'provenance/assets.json').read_text('utf-8'))
    old = json.loads((root / 'provenance/s1_inputs.json').read_text('utf-8'))
    train = Path(local['train_set'])
    require(within(train, root.parent), 'Shared dataset must remain inside the audited base')
    require(file_hash(train.parent / 'train.txt') == old['manifest_sha256'] and
            file_hash(local['mean_std']) == old['mean_std_sha256'], 'Training manifest or normalization changed')
    preparation_lock = json.loads((root / 'provenance/preparation.lock.json').read_text('utf-8'))
    for name, record in preparation_lock['metadata'].items():
        require(file_hash(root / 'cache/preparation' / name) == record['sha256'], 'Accepted preparation metadata changed: ' + name)
    rows = json.loads((root / 'cache/preparation/per_image.json').read_text('utf-8'))
    records = {r['image_id']: r for r in rows}
    require(len(records) == 1400, 'Expected all reviewed supervision records')
    for kind, suffix in (('image', '.jpg'), ('scribble', '.png'), ('gray', '.png')):
        present = {p.stem for p in (train / kind).iterdir() if p.suffix.lower() == suffix}
        require(present == set(records), 'Shared dataset ID set changed: ' + kind)
    require({p.stem for p in (root / 'cache/region_targets').glob('*.npz')} == set(records), 'Region cache ID set changed')
    require({p.stem for p in (root / 'frozen_supervision/boundary').glob('*.png')} == set(records), 'Boundary ID set changed')
    checked = 0
    for sid, row in sorted(records.items()):
        for kind, suffix in (('image', '.jpg'), ('scribble', '.png'), ('gray', '.png')):
            require(file_hash(train / kind / (sid + suffix)) == row['input_sha256'][kind], 'Shared input changed: ' + kind + ':' + sid)
            checked += 1
        require(file_hash(root / 'frozen_supervision/boundary' / (sid + '.png')) == row['input_sha256']['boundary'], 'S2 boundary changed: ' + sid)
        require(file_hash(root / 'cache/region_targets' / (sid + '.npz')) == row['cache_sha256'], 'S2 region cache changed: ' + sid)
        checked += 2
    for rel, expected in assets['weights'].items():
        require(file_hash(relative_path(root, rel)) == expected, 'ImageNet weight changed: ' + rel)
    report['verified_input_cache_files'] = checked
    return local, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--no-github', action='store_true')
    args = parser.parse_args()
    root = project_root(ROOT); run = run_path(root, args.run_dir)
    protocol = validate_protocol(json.loads((root / 'configs/train_s2.json').read_text('utf-8')))
    progress = {'state': 'initializing', 'phase': 'lock_and_input_checks', 'pid': os.getpid(), 'started_at': now(),
        'run_directory': str(run), 'epoch_completed': 0, 'epoch': 0, 'step': 0,
        'epochs': 80, 'steps_per_epoch': 350, 'optimizer_updates': 0,
        'formal_training_started': False, 'evaluation_run': False}
    write_json(run / 'status.json', progress)
    epoch_records, checkpoints = [], []
    writer = None
    sync_enabled = bool(protocol['sync_results'] and not args.no_github)
    try:
        import fcntl
        require(not (root / 'locks').is_symlink() and within(root / 'locks', root), 'Invalid S2 lock directory')
        with ExitStack() as stack:
            for name in ('formal_training.lock', 'batch_check.lock'):
                lock = stack.enter_context((root / 'locks' / name).open('a+'))
                try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: raise RuntimeError('Another S2 training/check is active; no process was stopped')
            source_guard(root); verify_git_target(root)
            require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Source has uncommitted edits')
            code_commit = git(root, 'rev-parse', 'HEAD')
            proof = accepted_check(root)
            require(shutil.disk_usage(root).free >= protocol['minimum_free_disk_gib'] * 1024 ** 3,
                    'At least 40 GiB free is required for the S1 checkpoint schedule')
            local, records = validate_inputs(root, progress)
            selection = json.loads((run / 'gpu_selection.json').read_text('utf-8'))['selected']
            require(selection['index'] in (2, 3, 4, 5) and os.environ.get('CUDA_VISIBLE_DEVICES') == selection['uuid'], 'GPU1 is forbidden; require the selected GPU UUID')
            fresh = gpu_sample(); ready = idle_gpus(fresh)
            write_json(run / 'gpu_immediately_before_cuda.json', fresh)
            require(selection['index'] in ready and ready[selection['index']]['uuid'] == selection['uuid'], 'Selected GPU is no longer idle; CUDA work was not started')
            import numpy as np
            import torch
            import torchvision
            import timm
            import cv2
            import scipy
            require(torch.__version__ == '2.1.2+cu118' and torchvision.__version__ == '0.16.2+cu118' and
                    timm.__version__ == '0.9.16' and np.__version__ == '1.23.5' and scipy.__version__ == '1.10.1' and cv2.__version__ == '4.10.0',
                    'S2 environment no longer matches the accepted S1/S2 environment')
            for mod in (torch, torchvision, timm, np, scipy, cv2):
                require(within(mod.__file__, root / 'envs/swin_s2_namlab'), 'Package escaped the independent S2 environment')
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expected one selected CUDA GPU')
            torch.cuda.set_device(0)
            require(torch.cuda.mem_get_info()[0] >= 22000 * 1024 ** 2, 'Selected GPU lacks memory after context initialization')
            from config.config import cfg
            saved = json.loads((root / 'provenance/s1_run_config.json').read_text('utf-8'))
            for category, values in saved['resolved_config'].items():
                if hasattr(cfg, category):
                    for name, value in values.items(): setattr(getattr(cfg, category), name, value)
            cfg.DATASET.TRAIN_SET = local['train_set']; cfg.DATASET.MEAN_STD = local['mean_std']
            cfg.MODEL.NAME = 'SSBANet_SwinTiny_NAMLab_S2'
            cfg.LOG.SAVE_DIR = str(run / 'tensorboard'); cfg.CKPT.SAVE_DIR = str(run / 'checkpoints'); cfg.IS_TRAIN = True
            os.environ['SBANET_BOUNDARY_DIR'] = str(root / 'frozen_supervision/boundary')
            import importlib
            trainer = importlib.import_module('core.train.trainer_SSBANet')
            loader_module = importlib.import_module('core.data.data_loader_fetch4')
            loss_module = importlib.import_module('model.loss_function.train_loss')
            from sbanet_swin import SSBANetSwinTiny
            from namlab.data import region_dataset
            from namlab.losses import baseline_loss_function
            random.seed(10); np.random.seed(10); torch.manual_seed(10); torch.cuda.manual_seed_all(10)
            torch.backends.cudnn.benchmark = saved['resolved_config']['CUDNN']['BENCHMARK']
            torch.backends.cudnn.deterministic = saved['resolved_config']['CUDNN']['DETERMINISTIC']
            model = SSBANetSwinTiny(pretrained=True,
                swin_checkpoint=str(root / 'assets/weights/swin_tiny_patch4_window7_224.pth'),
                stem_checkpoint=str(root / 'assets/weights/vgg16_bn-6c64b313.pth'))
            initial_state = tensor_fingerprint(model.state_dict().items())
            initial_parameters = tensor_fingerprint(model.named_parameters())
            validate_initial_state(proof, initial_state, initial_parameters)
            model = model.cuda()
            optimizer = trainer.parser_optimizer(cfg, model)
            import types
            context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
                loss_lsc=loss_module.LocalSaliencyCoherence().cuda(),
                loss_lsc_kernels_desc_defaults=[{'weight': 1, 'xy': 6, 'rgb': 0.1}], loss_lsc_radius=5,
                smooth_loss=loss_module.smoothness_loss(size_average=True))
            dataset = region_dataset(loader_module.MyDataSet, cfg.DATASET.TRAIN_SET,
                root / 'cache/region_targets', records, p=cfg.TRAIN.DEFAULT_AUG_P)
            # No private Generator or coverage reorder: preserve S1's global CPU Torch shuffle policy.
            data_loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True,
                num_workers=0, drop_last=True, pin_memory=True)
            require(len(dataset) == 1400 and len(data_loader) == 350, 'Unexpected formal loader length')
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(run / 'tensorboard'))
            scheduler = trainer.parser_lr_schedule(cfg, optimizer)
            scaler = trainer.scaler
            manifest = source_guard(root)
            calculate = baseline_loss_function(root / 'src/core/train/trainer_SSBANet.py', manifest['files']['src/core/train/trainer_SSBANet.py'])
            unused = json.loads((root / 'provenance/s1_unused_parameters.json').read_text('utf-8'))
            run_protocol = {'plan': protocol, 'code_commit': code_commit, 'initial_model_state_sha256': initial_state,
                'initial_parameter_sha256': initial_parameters, 'accepted_batch_report_sha256': proof['batch_check_sha256'],
                'weights': json.loads((root / 'provenance/assets.json').read_text('utf-8'))['weights'],
                'loader_policy': 'Same global Torch shuffle and one NumPy flip draw as S1; no claim of recorded historical S1 batch replay.',
                'github_enabled': sync_enabled, 'physical_gpu': selection, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                'source_manifest_sha256': file_hash(root / 'provenance/source_manifest.json')}
            write_json(run / 'protocol.json', run_protocol)
            progress.update(phase='training', code_commit=code_commit, physical_gpu=selection,
                initial_model_state_sha256=initial_state, initial_state_matches_accepted_check=True,
                lr_next=optimizer.param_groups[0]['lr'], results_branch='results/swin-s2-nocoarse-' + run.name)
            steps_file = run / 'steps.jsonl'
            def sink(row):
                progress.update(state='training', formal_training_started=True, updated_at=now())
                write_json(run / 'status.json', progress)
                with steps_file.open('a', encoding='utf-8') as f: f.write(json.dumps(row, sort_keys=True) + '\n')
                print('S2 epoch {}/80 step {}/350 updates={} loss={:.6f} lr={:.9g}'.format(row['epoch'], row['step'], row['optimizer_updates'], row['losses']['total_loss'], row['lr_used']), flush=True)
            checkpoint_parent = run / 'checkpoints'; checkpoint_parent.mkdir(exist_ok=False)
            def checkpoint_writer(epoch, lr_used, pending):
                require(shutil.disk_usage(root).free >= protocol['minimum_checkpoint_free_disk_gib'] * 1024 ** 3,
                        'Insufficient free disk for a safe S2 checkpoint write')
                destination = checkpoint_parent / ('{}-ckpt.pth'.format(epoch))
                require(not destination.exists() and within(destination, run), 'Unexpected checkpoint destination')
                temporary = destination.with_name(destination.name + '.tmp_' + uuid.uuid4().hex[:8])
                state = np.random.get_state()
                checkpoint = {'net': model.state_dict(), 'adam': optimizer.state_dict(), 'epoch': epoch - 1,
                    's2': {'epoch_completed': epoch, 'optimizer_updates': progress['optimizer_updates'],
                           'code_commit': code_commit, 'lr_used': lr_used, 'scheduler_step_pending': pending,
                           'plan': protocol, 'initial_model_state_sha256': initial_state},
                    'scheduler_before_pending_step': scheduler.state_dict(), 'grad_scaler': scaler.state_dict(),
                    'rng': {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
                            'torch_cpu': torch.get_rng_state(), 'torch_cuda_visible': torch.cuda.get_rng_state_all()}}
                try:
                    torch.save(checkpoint, temporary)
                    temporary.rename(destination)
                finally:
                    if temporary.exists() and within(temporary, run): temporary.unlink()
                return {'epoch': epoch, 'filename': destination.name, 'bytes': destination.stat().st_size,
                    'sha256': file_hash(destination), 'optimizer_updates': progress['optimizer_updates'],
                    'lr_saved': lr_used, 'saved_before_scheduler_step': pending}
            torch.cuda.reset_peak_memory_stats(0)
            for epoch in range(1, 81):
                source_guard(root)
                require(git(root, 'rev-parse', 'HEAD') == code_commit and not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'S2 source changed during formal training')
                started = time.monotonic()
                epoch_row = train_one_epoch(model, optimizer, scaler, calculate, context, data_loader,
                    protocol['region_weights'], epoch, set(records), 350, progress, sink, unused['roots'])
                require(bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item()), 'A model parameter became nonfinite')
                finished = finish_epoch(epoch, protocol, optimizer, scheduler, checkpoint_writer)
                checkpoint = finished.pop('checkpoint')
                if checkpoint: checkpoints.append(checkpoint)
                epoch_row.update(finished, elapsed_seconds=time.monotonic() - started,
                    peak_gpu_allocated_mib=torch.cuda.max_memory_allocated(0) / 1024 ** 2,
                    checkpoint_sha256=checkpoint['sha256'] if checkpoint else None)
                epoch_records.append(epoch_row)
                with (run / 'epochs.jsonl').open('a', encoding='utf-8') as f: f.write(json.dumps(epoch_row, sort_keys=True) + '\n')
                progress.update(epoch_completed=epoch, lr_next=finished['lr_next_epoch'], last_epoch=epoch_row, updated_at=now())
                write_json(run / 'status.json', progress)
                writer.add_scalar('Train/TotalLoss', epoch_row['losses_mean']['total_loss'], epoch)
                writer.add_scalar('Train/LR_used', finished['lr_used'], epoch)
                writer.flush()
                milestone_snapshot(run, progress, run_protocol, epoch_records, checkpoints)
                if sync_enabled and epoch in protocol['result_milestones']:
                    try:
                        result = sync_results(root, run)
                    except Exception as e:
                        result = {'state': 'failed_pending_retry', 'error': str(e)[-5000:]}
                    write_json(run / 'last_result_sync.json', result)
                    progress['last_result_sync'] = result
            require(progress['optimizer_updates'] == 28000 and len(epoch_records) == 80 and
                    checkpoints[-1]['epoch'] == 80, 'Training did not complete the exact fixed protocol')
            progress.update(state='complete', phase='complete', finished_at=now(), epoch_completed=80,
                final_checkpoint=str(checkpoint_parent / '80-ckpt.pth'), final_checkpoint_sha256=checkpoints[-1]['sha256'],
                evaluation_run=False, evaluation_metrics=None)
            write_json(run / 'status.json', progress)
            milestone_snapshot(run, progress, run_protocol, epoch_records, checkpoints)
            if sync_enabled:
                try: result = sync_results(root, run)
                except Exception as e: result = {'state': 'failed_pending_retry', 'error': str(e)[-5000:]}
                write_json(run / 'last_result_sync.json', result)
                progress['last_result_sync'] = result
            print('S2 FORMAL TRAINING COMPLETE: 80 epochs, 28000 optimizer updates. Evaluation not run.', flush=True)
    except BaseException as e:
        progress.update(state='failed', phase='failed', error='{}: {}'.format(type(e).__name__, e),
                        failed_at=now(), traceback=traceback.format_exc())
        write_json(run / 'failure.json', {'error': progress['error'], 'traceback': progress['traceback'],
            'optimizer_updates': progress['optimizer_updates']})
        if (run / 'protocol.json').exists():
            milestone_snapshot(run, progress, json.loads((run / 'protocol.json').read_text('utf-8')), epoch_records, checkpoints)
            if sync_enabled:
                try: write_json(run / 'last_result_sync.json', sync_results(root, run))
                except Exception as sync_error: write_json(run / 'last_result_sync.json', {'state': 'failed_pending_retry', 'error': str(sync_error)[-5000:]})
        raise
    finally:
        if writer is not None: writer.flush(); writer.close()
        write_json(run / 'status.json', progress)


if __name__ == '__main__':
    main()
