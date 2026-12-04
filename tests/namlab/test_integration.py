"""CPU tests for real source loss reuse and cache/augmentation contracts."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.data import numpy_states_equal, region_dataset
from namlab.losses import auxiliary_loss, baseline_loss_function, masked_bce
from namlab.check_runtime import original_reference, validate_vgg_feature_state


class FakeOriginalDataset:
    def __init__(self, dataset_dir, p=None):
        self.train_img_size = 2
        for attr, kind in (("im_list", "image"), ("scr_list", "scribble"), ("edge_list", "boundary"), ("grayimg_list", "gray")):
            setattr(self, attr, [str(Path(dataset_dir) / kind / "0001.bin")])
    def __len__(self):
        return 1
    def __getitem__(self, index):
        flip = bool(np.random.randint(2))
        mask = np.array([[[1, 0], [0, 0]]], dtype=np.float32)
        items = [np.arange(12, dtype=np.float32).reshape(3, 2, 2), mask, mask.copy(), mask * 50, mask.copy()]
        return tuple(torch.from_numpy((a[:, :, ::-1] if flip else a).copy()) for a in items)


class IntegrationContractTest(unittest.TestCase):
    def fixture(self, root, overlap=False):
        hashes = {}
        for kind in ("image", "scribble", "boundary", "gray"):
            folder = root / kind; folder.mkdir()
            data = (kind + "fixture").encode(); (folder / "0001.bin").write_bytes(data)
            hashes[kind] = hashlib.sha256(data).hexdigest()
        cache = root / "cache"; cache.mkdir()
        targets = np.zeros((3, 2, 2), dtype=np.uint8)
        masks = np.zeros_like(targets)
        targets[:, 0, 1] = 1; masks[:, 0, 1] = 1
        if overlap:
            targets[:, 0, 0] = 1; masks[:, 0, 0] = 1
        path = cache / "0001.npz"
        np.savez_compressed(path, targets=targets, masks=masks, levels=np.array([15, 30, 45]))
        rows = {"0001": {"input_sha256": hashes, "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "selected_levels": [15, 30, 45]}}
        return region_dataset(FakeOriginalDataset, root, cache, rows), FakeOriginalDataset(root)

    def test_original_five_outputs_and_rng_unchanged_for_both_flips(self):
        with tempfile.TemporaryDirectory() as temp:
            data, original = self.fixture(Path(temp))
            for seed in (0, 1):
                np.random.seed(seed); state = np.random.get_state()
                expected = original[0]; after = np.random.get_state()
                np.random.set_state(state); actual = data[0]
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual["baseline"])))
                self.assertTrue(numpy_states_equal(after, np.random.get_state()))
                self.assertEqual(actual["flipped"], bool(np.random.RandomState(seed).randint(2)))
                self.assertFalse(torch.any(actual["region_masks"] * actual["baseline"][1]))
                expected_col = 0 if actual["flipped"] else 1
                self.assertTrue(torch.all(actual["region_masks"][:, 0, expected_col] == 1))

    def test_cache_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data, _ = self.fixture(Path(temp))
            path = Path(temp) / "cache/0001.npz"
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "cache changed"):
                data[0]

    def test_original_input_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data, _ = self.fixture(Path(temp))
            (Path(temp) / "image/0001.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "input changed"):
                data[0]

    def test_auxiliary_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            data, _ = self.fixture(Path(temp), overlap=True)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                data[0]

    def test_extra_original_random_draw_is_not_silently_mirrored(self):
        with tempfile.TemporaryDirectory() as temp:
            data, _ = self.fixture(Path(temp))
            old = FakeOriginalDataset.__getitem__
            def changed(obj, idx):
                result = old(obj, idx); np.random.randint(2); return result
            with mock.patch.object(FakeOriginalDataset, "__getitem__", changed):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    data[0]

    def test_empty_mask_is_differentiable_zero_with_ignored_nan_targets(self):
        logits = torch.randn(2, 1, 3, 4, requires_grad=True)
        loss = masked_bce(logits, torch.full_like(logits, float("nan")), torch.zeros_like(logits))
        self.assertEqual(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_auxiliary_terms_normalize_independently_and_do_not_redistribute(self):
        logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
        y = torch.zeros(1, 3, 2, 2); m = torch.zeros_like(y)
        m[:, 0, 0, 0] = 1; m[:, 2, :, :] = 1
        total, terms = auxiliary_loss(logits, y, m)
        self.assertEqual(float(terms[1].detach()), 0)
        torch.testing.assert_close(total, torch.tensor(0.35 * np.log(2), dtype=torch.float32))
        total.backward(); self.assertTrue(torch.isfinite(logits.grad).all())

    def test_auxiliary_extreme_logits_remain_finite(self):
        logits = torch.tensor([[[[-1000., 1000.]]]], requires_grad=True)
        y = torch.tensor([[[[1., 0.]]]]); m = torch.ones_like(y)
        loss = masked_bce(logits, y, m); loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(logits.grad).all())

    def test_exact_original_method_loss_and_logit_gradients_on_CPU(self):
        source = ROOT / "core/train/trainer_SSBANet.py"
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        calculate = baseline_loss_function(source, sha)
        tree = ast.parse(source.read_text(encoding="utf-8"))
        original = copy.deepcopy(next(n for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == "Trainer"
                                     for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__train"))
        original.name = "reference_train"
        class Recorder:
            def scale(self, loss): self.loss = loss; return self
            def backward(self): pass
            def step(self, opt): pass
            def update(self): pass
        class Accuracy:
            def cal_mini_batch_acc(self, **kwargs): return "fixture"
            def cal_train_epoch_acc(self): return [], "fixture"
        class Tiny(torch.nn.Module):
            def __init__(self): super().__init__(); self.conv = torch.nn.Conv2d(3, 2, 1)
            def forward(self, x):
                y = self.conv(x); result = (y[:, :1], y[:, 1:]); self.outputs = result; return result
        class LSC:
            def __call__(self, value, *args): return {"loss": value.square().mean() / 5}
        recorder = Recorder()
        namespace = {"torch": torch, "F": torch.nn.functional, "scaler": recorder, "Accuracy": Accuracy,
                     "cfg": types.SimpleNamespace(TRAIN=types.SimpleNamespace(LR_SCHEDULE="exponential", EPOCHS=80)),
                     "logger": types.SimpleNamespace(debug=lambda *a: None)}
        reference_module = types.ModuleType("reference_fixture")
        reference_module.__dict__.update(namespace)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[original], type_ignores=[])), str(source), "exec"), reference_module.__dict__)
        class OriginalTrainer:
            def __init__(self, *args, **kwargs):
                raise AssertionError("Original constructor must not be called")
        OriginalTrainer._Trainer__train = reference_module.reference_train
        reference_module.Trainer = OriginalTrainer
        torch.manual_seed(10)
        model = Tiny()
        images = torch.randn(2, 3, 8, 8); masks = (torch.rand(2, 1, 8, 8) > .6).float()
        gt = (torch.rand_like(masks) > .5).float(); gray = torch.rand_like(masks)
        codes = torch.tensor([0., 50., 100., 150., 200.]); edge = codes[torch.randint(0, 5, masks.shape)]
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss(), smooth_loss=lambda p, g: (p - g).square().mean(),
            loss_lsc=LSC(), loss_lsc_kernels_desc_defaults=[], loss_lsc_radius=5)
        face = types.SimpleNamespace(**context.__dict__, model=model, optimizer=torch.optim.SGD(model.parameters(), lr=.1),
                                     train_loader=[(images, masks, gt, edge, gray)], current_epoch=1, train_dt_size=1)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        with mock.patch.object(torch.Tensor, "cuda", lambda self, *a, **k: self):
            reference_loss, outputs = original_reference(reference_module, model, face.train_loader[0], context, face.optimizer)
        self.assertIs(reference_module.scaler, recorder)
        recorder.loss = reference_loss
        parts = calculate(context, images, masks, gt, edge.squeeze(1), gray, *model.outputs)
        y = torch.zeros(2, 3, 8, 8); m = torch.zeros_like(y); m[:, :, 0, 0] = 1
        zero, _ = auxiliary_loss(model.outputs[1], y, m, (0., 0., 0.))
        torch.testing.assert_close(parts["loss"] + zero, recorder.loss, rtol=0, atol=0)
        expected = torch.autograd.grad(recorder.loss, model.outputs, retain_graph=True)
        actual = torch.autograd.grad(parts["loss"] + zero, model.outputs, retain_graph=True)
        for a, b in zip(expected, actual): torch.testing.assert_close(a, b, rtol=0, atol=0)
        aux, _ = auxiliary_loss(model.outputs[1], y, m)
        (parts["loss"] + aux).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(all(torch.equal(before[n], p.detach()) for n, p in model.named_parameters()))

    def test_frozen_source_hash_change_is_rejected(self):
        source = ROOT / "core/train/trainer_SSBANet.py"
        with self.assertRaisesRegex(ValueError, "hash changed"):
            baseline_loss_function(source, "0" * 64)

    def test_legacy_VGG_BN_counters_keep_original_defaults(self):
        expected = {"features.0.weight": torch.zeros(2, 2), "features.1.num_batches_tracked": torch.tensor(0)}
        self.assertEqual(validate_vgg_feature_state(expected, {"features.0.weight": torch.ones(2, 2)}),
                         ["features.1.num_batches_tracked"])
        with self.assertRaises(ValueError):
            validate_vgg_feature_state(expected, {})

    def test_GPU_inventory_excludes_bad_and_busy_rows(self):
        spec = importlib.util.spec_from_file_location("gpu_launcher", ROOT / "tools/namlab/check_real_batch.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        rows = module.gpu_rows("0, GPU-a, 23000\n1, GPU-b, N/A\n2, GPU-c, 1000\n3, GPU-d, 24000\n", 12000)
        self.assertEqual([r["uuid"] for r in rows], ["GPU-d", "GPU-a"])


if __name__ == "__main__":
    unittest.main()
