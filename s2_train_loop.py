"""S2 numerical loop: audited losses, actual Adam updates, S1 epoch scheduling."""
import hashlib
import json
import math


def adam_step(optimizer, parameter):
    value = optimizer.state.get(parameter, {}).get('step', 0)
    return int(value.item()) if hasattr(value, 'item') else int(value)


def train_one_epoch(model, optimizer, scaler, calculate, context, loader, weights,
                    epoch, expected_ids, expected_steps, progress, sink, unused_roots=()):
    import torch
    from namlab.losses import auxiliary_loss
    model.train()
    device = next(model.parameters()).device
    probe = next(p for p in model.parameters() if p.requires_grad)
    seen, counts, totals = set(), 0, {}
    data_hash = hashlib.sha256()
    lr = optimizer.param_groups[0]['lr']
    started_updates = progress['optimizer_updates']
    for step, batch in enumerate(loader, 1):
        ids = list(batch['image_id'])
        flips = batch['flipped'].tolist() if hasattr(batch['flipped'], 'tolist') else list(batch['flipped'])
        if len(ids) != len(set(ids)) or seen.intersection(ids) or not set(ids).issubset(expected_ids):
            raise ValueError('Duplicate or unexpected image ID in formal training')
        seen.update(ids)
        data_hash.update(json.dumps({'ids': ids, 'flipped': flips}, sort_keys=True, separators=(',', ':')).encode())
        data_hash.update(b'\n')
        values = tuple(t.to(device).float() for t in batch['baseline'])
        targets = batch['region_targets'].to(device).float()
        masks = batch['region_masks'].to(device).float()
        optimizer.zero_grad()
        boundary, saliency = model(values[0])
        parts = calculate(context, values[0], values[1], values[2], values[3].squeeze(1), values[4], boundary, saliency)
        auxiliary, terms = auxiliary_loss(saliency, targets, masks, weights)
        total = parts['loss'] + auxiliary
        scalars = list(parts.values()) + terms + [total]
        if not bool(torch.stack([torch.isfinite(v).all() for v in scalars]).all().item()):
            raise FloatingPointError('Nonfinite S2 loss before optimizer update')
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        missing = [name for name, p in model.named_parameters()
                   if p.requires_grad and p.grad is None and name.split('.')[0] not in unused_roots]
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if missing or not gradients or not bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all().item()):
            raise FloatingPointError('Missing or nonfinite gradient: ' + str(missing[:8]))
        expected_update = progress['optimizer_updates'] + 1
        try:
            scaler.step(optimizer)
        finally:
            progress['optimizer_updates'] = adam_step(optimizer, probe)
        scaler.update()
        if progress['optimizer_updates'] != expected_update:
            raise RuntimeError('Adam step counter differs from the exact accepted update count')
        numbers = {k: float(v.detach()) for k, v in parts.items()}
        numbers.update(auxiliary_weighted=float(auxiliary.detach()), total_loss=float(total.detach()))
        for k, v in numbers.items():
            totals[k] = totals.get(k, 0.) + v
        counts += 1
        progress.update(epoch=epoch, step=step, steps_per_epoch=expected_steps,
                        lr_used=lr, last_total_loss=numbers['total_loss'])
        if step == 1 or step % 25 == 0 or step == expected_steps:
            sink({'epoch': epoch, 'step': step, 'optimizer_updates': progress['optimizer_updates'],
                'lr_used': lr, 'image_ids': ids, 'flipped': flips, 'losses': numbers,
                'auxiliary_raw_BCE': [float(t.detach()) for t in terms],
                'aux_valid_pixels': masks.sum(dim=(0, 2, 3)).tolist(), 'gradients_finite': True})
    if seen != set(expected_ids) or counts != expected_steps or progress['optimizer_updates'] != started_updates + expected_steps:
        raise RuntimeError('Epoch did not cover the exact input set and optimizer-step count')
    return {'epoch': epoch, 'batches': counts, 'unique_train_images': len(seen),
            'optimizer_updates_total': progress['optimizer_updates'], 'data_stream_sha256': data_hash.hexdigest(),
            'losses_mean': {k: v / counts for k, v in totals.items()}, 'lr_used': lr,
            'all_losses_gradients_finite': True}


def finish_epoch(epoch, protocol, optimizer, scheduler, checkpoint_writer):
    lr_used = optimizer.param_groups[0]['lr']
    pending = epoch >= protocol['lr_schedule']['step_after_epoch_start']
    checkpoint = checkpoint_writer(epoch, lr_used, pending) if epoch in protocol['checkpoint_epochs'] else None
    if pending:
        scheduler.step()
    return {'lr_used': lr_used, 'lr_next_epoch': optimizer.param_groups[0]['lr'],
            'scheduler_stepped': pending, 'checkpoint': checkpoint}
