"""Disposable check helpers adapted from the audited NAMLab batch checker."""
import hashlib
import types


def tensor_fingerprint(items):
    h = hashlib.sha256()
    for name, value in items:
        array = value.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def original_reference(module, model, batch, context, optimizer):
    class CaptureScaler:
        def __init__(self):
            self.loss = None
            self.intercepted = 0
        def scale(self, loss):
            self.loss = loss
            return self
        def backward(self):
            pass
        def step(self, opt):
            if opt is not optimizer:
                raise AssertionError('Unexpected optimizer')
            self.intercepted += 1
        def update(self):
            pass
    capture, outputs = CaptureScaler(), []
    hook = model.register_forward_hook(lambda mod, inputs, result: outputs.append(result))
    face = module.Trainer.__new__(module.Trainer)
    face.__dict__.update(context.__dict__)
    face.model = model; face.optimizer = optimizer; face.train_loader = [batch]
    face.current_epoch = 1; face.train_dt_size = 1
    old = module.scaler
    module.scaler = capture
    try:
        face._Trainer__train()
    finally:
        module.scaler = old
        hook.remove()
    if capture.intercepted != 1 or len(outputs) != 1 or capture.loss is None:
        raise AssertionError('Original Trainer method did not execute exactly one intercepted forward')
    return capture.loss, outputs[0]


def dataset_checks(dataset, base_dataset, ids):
    import numpy as np
    import torch
    from namlab.data import numpy_states_equal
    saved = np.random.get_state()
    outcomes = []
    try:
        for sid in ids:
            index = next(i for i, p in enumerate(dataset.im_list) if str(p).replace('\\', '/').rsplit('/', 1)[-1].split('.')[0] == sid)
            for seed in (0, 1):
                np.random.seed(seed)
                state = np.random.get_state()
                expected = base_dataset[index]
                expected_state = np.random.get_state()
                np.random.set_state(state)
                actual = dataset[index]
                if not all(torch.equal(a, b) for a, b in zip(expected, actual['baseline'])):
                    raise AssertionError('Original five loader tensors changed: ' + sid)
                if not numpy_states_equal(expected_state, np.random.get_state()):
                    raise AssertionError('Auxiliary loading changed NumPy random stream')
                if actual['flipped'] != bool(np.random.RandomState(seed).randint(2)):
                    raise AssertionError('Auxiliary flip mismatch')
                outcomes.append({'image_id': sid, 'flipped': actual['flipped'],
                    'aux_valid_pixels': [int(t.sum()) for t in actual['region_masks']],
                    'original_valid_pixels': int(actual['baseline'][1].sum())})
    finally:
        np.random.set_state(saved)
    return outcomes
