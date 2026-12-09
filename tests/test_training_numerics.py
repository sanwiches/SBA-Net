"""CPU tests of real Adam updates, exact epoch coverage and the S1 schedule."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import warnings

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'src'))
import torch
import torch.nn.functional as F
from s2_train_loop import train_one_epoch, finish_epoch, adam_step
from s2_training_support import validate_protocol, validate_initial_state


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.conv = torch.nn.Conv2d(3, 2, 3, padding=1)
    def forward(self, x):
        y = self.conv(x); return y[:, :1], y[:, 1:]


def calculate(context, images, masks, target, edges, grays, boundary, saliency):
    edge = F.binary_cross_entropy_with_logits(boundary.squeeze(1), (edges == 150).float())
    scribble = (F.binary_cross_entropy_with_logits(saliency, target, reduction='none') * masks).sum() / masks.sum().clamp_min(1)
    return {'loss': edge + scribble, 'edge_loss': edge, 'loss_ref': scribble}


def batches():
    output = []
    for j in range(3):
        ids = ['{:04d}'.format(2 * j + k + 1) for k in range(2)]
        image = torch.randn(2, 3, 12, 12)
        mask = (torch.rand(2, 1, 12, 12) > .8).float()
        target = (torch.rand_like(mask) > .5).float()
        edges = torch.zeros_like(mask); edges[:, :, 3:5, 3:5] = 150
        aux = torch.randint(0, 2, (2, 3, 12, 12)).float()
        valid = torch.ones_like(aux)
        output.append({'image_id': ids, 'flipped': torch.tensor([False, True]),
            'baseline': (image, mask, target, edges, torch.rand_like(mask)),
            'region_targets': aux, 'region_masks': valid})
    return output


class TrainingTests(unittest.TestCase):
    def test_no_coarse_gradient_matches_middle_plus_fine(self):
        from namlab.losses import auxiliary_loss
        logits = torch.tensor([[[[0., 1.], [-1., .5]]]], requires_grad=True)
        targets = torch.tensor([[[[0., 1.], [0., 1.]], [[1., 1.], [0., 0.]], [[1., 0.], [1., 0.]]]])
        masks = torch.ones_like(targets)
        value, terms = auxiliary_loss(logits, targets, masks, (0., .15, .35))
        manual = .15 * terms[1] + .35 * terms[2]
        torch.testing.assert_close(value, manual, rtol=0, atol=0)
        changed = targets.clone(); changed[:, 0] = 1 - changed[:, 0]
        other, _ = auxiliary_loss(logits, changed, masks, (0., .15, .35))
        torch.testing.assert_close(value, other, rtol=0, atol=0)
        expected = torch.autograd.grad(manual, logits, retain_graph=True)[0]
        actual = torch.autograd.grad(other, logits)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def setUp(self):
        torch.manual_seed(10); torch.set_num_threads(2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            self.scaler = torch.cuda.amp.GradScaler(enabled=False)

    def test_real_adam_updates_and_epoch_input_coverage(self):
        model = Toy(); opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        data = batches(); progress = {'optimizer_updates': 0}; traces = []
        initial = [p.detach().clone() for p in model.parameters()]
        summary = train_one_epoch(model, opt, self.scaler, calculate, None, data, (.1, .15, .25),
            1, {'{:04d}'.format(i) for i in range(1, 7)}, 3, progress, traces.append)
        self.assertEqual(progress['optimizer_updates'], 3)
        self.assertEqual(adam_step(opt, next(model.parameters())), 3)
        self.assertEqual(summary['unique_train_images'], 6)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(initial, model.parameters())))
        self.assertEqual([t['step'] for t in traces], [1, 3])
        summary2 = train_one_epoch(model, opt, self.scaler, calculate, None, data, (.1, .15, .25),
            2, {'{:04d}'.format(i) for i in range(1, 7)}, 3, progress, traces.append)
        self.assertEqual(progress['optimizer_updates'], 6)
        self.assertEqual(summary2['data_stream_sha256'], summary['data_stream_sha256'])

    def test_duplicate_id_fails_before_an_extra_update(self):
        model = Toy(); opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        data = batches(); data[1]['image_id'][0] = data[0]['image_id'][0]
        progress = {'optimizer_updates': 0}
        with self.assertRaises(ValueError):
            train_one_epoch(model, opt, self.scaler, calculate, None, data, (.1, .15, .25),
                1, {'{:04d}'.format(i) for i in range(1, 7)}, 3, progress, lambda row: None)
        self.assertEqual(progress['optimizer_updates'], 1)

    def test_nonfinite_loss_does_not_update_adam(self):
        model = Toy(); opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        data = batches(); data[0]['baseline'][0].fill_(float('nan'))
        progress = {'optimizer_updates': 0}
        with self.assertRaises(FloatingPointError):
            train_one_epoch(model, opt, self.scaler, calculate, None, data, (.1, .15, .25),
                1, {'{:04d}'.format(i) for i in range(1, 7)}, 3, progress, lambda row: None)
        self.assertEqual(progress['optimizer_updates'], 0); self.assertFalse(opt.state)

    def test_checkpoint_precedes_each_scheduler_step_from_epoch20(self):
        protocol = json.loads((ROOT / 'configs/train_s2.json').read_text('utf-8'))
        p = torch.nn.Parameter(torch.tensor(1.)); opt = torch.optim.Adam([p], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=.9)
        saved, epochs = [], []
        def save(epoch, lr, pending):
            saved.append((epoch, lr, opt.param_groups[0]['lr'], pending))
            return {'epoch': epoch, 'lr_saved': lr}
        for epoch in range(1, 81):
            opt.zero_grad(); (p * p).backward(); opt.step()
            epochs.append(finish_epoch(epoch, protocol, opt, scheduler, save))
        self.assertEqual([x[0] for x in saved], list(range(20, 81)))
        self.assertTrue(all(a == b and pending for _, a, b, pending in saved))
        self.assertAlmostEqual(epochs[18]['lr_used'], 1e-4)
        self.assertAlmostEqual(epochs[19]['lr_used'], 1e-4)
        self.assertAlmostEqual(epochs[19]['lr_next_epoch'], 9e-5)
        self.assertAlmostEqual(epochs[20]['lr_used'], 9e-5)
        self.assertAlmostEqual(epochs[79]['lr_used'], 1e-4 * .9 ** 60)
        self.assertAlmostEqual(epochs[79]['lr_next_epoch'], 1e-4 * .9 ** 61)

    def test_protocol_and_initial_state_changes_are_rejected(self):
        protocol = json.loads((ROOT / 'configs/train_s2.json').read_text('utf-8'))
        validate_protocol(protocol)
        for key, value in [('epochs', 81), ('batch_size', 2), ('region_weights', [.5, .15, .25])]:
            changed = copy.deepcopy(protocol); changed[key] = value
            with self.assertRaises(ValueError): validate_protocol(changed)
        proof = {'initial_model_state_sha256': 'a', 'initial_parameter_sha256': 'b'}
        validate_initial_state(proof, 'a', 'b')
        with self.assertRaises(ValueError): validate_initial_state(proof, 'wrong', 'b')


if __name__ == '__main__':
    unittest.main(verbosity=2)
