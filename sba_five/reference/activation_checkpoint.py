"""Non-reentrant checkpointing with isolated BatchNorm buffers during replay."""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@contextmanager
def replay_batchnorm_buffers(roots):
    original = []
    seen = set()
    try:
        for root in roots:
            for module in root.modules():
                if not isinstance(module, nn.modules.batchnorm._BatchNorm):
                    continue
                if not module.track_running_stats or id(module) in seen:
                    continue
                seen.add(id(module))
                buffers = (module.running_mean, module.running_var, module.num_batches_tracked)
                original.append((module, buffers))
                # Recompute updates private clones. Original forward statistics keep
                # their values and identities, including autograd version counters.
                with torch.no_grad():
                    module.running_mean = None if buffers[0] is None else buffers[0].clone()
                    module.running_var = None if buffers[1] is None else buffers[1].clone()
                    module.num_batches_tracked = None if buffers[2] is None else buffers[2].clone()
        yield
    finally:
        for module, buffers in reversed(original):
            module.running_mean, module.running_var, module.num_batches_tracked = buffers


def checkpoint_call(function, batchnorm_roots, *inputs, enabled=False):
    if not enabled or not torch.is_grad_enabled():
        return function(*inputs)
    def contexts():
        return nullcontext(), replay_batchnorm_buffers(batchnorm_roots)
    return checkpoint(function, *inputs, use_reentrant=False,
                      context_fn=contexts, preserve_rng_state=True)
