"""Exercise real optimizer steps and paired-protocol guards on small CPU fixtures."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import warnings
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.smoke import accepted_check, batch_fingerprint, coverage_order, optimizer_steps
from namlab.check_runtime import tensor_fingerprint
from namlab.losses import baseline_loss_function
from tools.namlab.smoke_pair import compare_pair


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.conv = torch.nn.Conv2d(3, 2, 1)
    def forward(self, x):
        y = self.conv(x); return y[:, :1], y[:, 1:]


class LSC:
    def __call__(self, value, *args):
        return {"loss": value.square().mean() / 5}


class PairedSmokeTest(unittest.TestCase):
    def setup_case(self):
        torch.manual_seed(10)
        model = Tiny()
        images = torch.randn(2, 3, 8, 8)
        observed = torch.zeros(2, 1, 8, 8); observed[:, :, 0, 0] = 1
        target = observed.clone(); gray = torch.rand_like(observed)
        edge = torch.zeros_like(observed); edge[:, :, 1, 1] = 150
        aux = torch.zeros(2, 3, 8, 8); mask = torch.zeros_like(aux)
        aux[:, :, 2, 2] = 1; mask[:, :, 2, 2] = 1
        batch = {"baseline": (images, observed, target, edge, gray), "region_targets": aux,
                 "region_masks": mask, "image_id": ["0001", "0002"], "flipped": torch.tensor([False, True])}
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss(),
            smooth_loss=lambda p, g: (p - g).square().mean(), loss_lsc=LSC(),
            loss_lsc_kernels_desc_defaults=[], loss_lsc_radius=5)
        source = ROOT / "core/train/trainer_SSBANet.py"
        calculate = baseline_loss_function(source, hashlib.sha256(source.read_bytes()).hexdigest())
        return model, batch, context, calculate

    def scaler(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return torch.cuda.amp.GradScaler(enabled=False)

    def test_real_Adam_updates_exactly_three_times_and_restores_step(self):
        model, batch, context, calculate = self.setup_case()
        initial = tensor_fingerprint(model.named_parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        previous_step = optimizer.step
        rows = optimizer_steps(model, optimizer, self.scaler(), calculate, context, [batch] * 3, (.1, .15, .25), 3, lambda row: None)
        self.assertEqual([row["optimizer_updates"] for row in rows], [1, 2, 3])
        self.assertTrue(optimizer.state)
        self.assertNotEqual(initial, tensor_fingerprint(model.named_parameters()))
        self.assertEqual(optimizer.step, previous_step)
        self.assertGreater(rows[0]["baseline_losses"]["loss_boundary"], 0)
        self.assertTrue(all(row["gradients_finite"] for row in rows))

    def test_missing_positive_boundary_fails_before_update(self):
        model, batch, context, calculate = self.setup_case()
        inputs = list(batch["baseline"]); inputs[3] = torch.zeros_like(inputs[3]); batch["baseline"] = tuple(inputs)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        initial = tensor_fingerprint(model.named_parameters())
        with self.assertRaisesRegex(ValueError, "positive boundary") as error:
            optimizer_steps(model, optimizer, self.scaler(), calculate, context, [batch], (.1, .15, .25), 1, lambda row: None)
        self.assertEqual(error.exception.optimizer_updates_completed, 0)
        self.assertEqual(initial, tensor_fingerprint(model.named_parameters()))
        self.assertFalse(optimizer.state)

    def test_nonfinite_loss_fails_before_update(self):
        model, batch, context, calculate = self.setup_case()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        def broken(*args):
            parts = calculate(*args); parts["loss"] = parts["loss"] * float("nan"); return parts
        with self.assertRaisesRegex(ValueError, "Non-finite") as error:
            optimizer_steps(model, optimizer, self.scaler(), broken, context, [batch], (.1, .15, .25), 1, lambda row: None)
        self.assertEqual(error.exception.optimizer_updates_completed, 0)
        self.assertFalse(optimizer.state)

    def test_skipped_scaler_update_is_rejected(self):
        model, batch, context, calculate = self.setup_case()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        class Skip:
            def scale(self, value): return value
            def unscale_(self, optimizer): pass
            def step(self, optimizer): pass
            def update(self): pass
        with self.assertRaisesRegex(ValueError, "skipped") as error:
            optimizer_steps(model, optimizer, Skip(), calculate, context, [batch], (.1, .15, .25), 1, lambda row: None)
        self.assertEqual(error.exception.optimizer_updates_completed, 0)
        self.assertFalse(optimizer.state)

    def test_step_limit_does_not_consume_an_extra_batch(self):
        model, batch, context, calculate = self.setup_case()
        consumed = []
        def batches():
            for i in range(4): consumed.append(i); yield batch
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        optimizer_steps(model, optimizer, self.scaler(), calculate, context, batches(), (0., 0., 0.), 2, lambda row: None)
        self.assertEqual(consumed, [0, 1])

    def paired_fixture(self):
        model, batch, context, calculate = self.setup_case()
        initial_hash = tensor_fingerprint(model.state_dict().items())
        configs, summaries, traces = {}, {}, {}
        for group, weights in (("B1", [0., 0., 0.]), ("R1", [.1, .15, .25])):
            current = copy.deepcopy(model)
            optimizer = torch.optim.Adam(current.parameters(), lr=1e-4, weight_decay=5e-4)
            traces[group] = optimizer_steps(current, optimizer, self.scaler(), calculate, context, [batch] * 3, weights, 3, lambda row: None)
            configs[group] = {"group": group, "initial_model_state_sha256": initial_hash,
                              "pair_protocol_sha256": "protocol", "pretrained_sha256": "weight",
                              "region_weights": weights, "original_scribble_weight": 1,
                              "seed": 10, "batch_size": 4, "code_commit": "fixture", "visible_devices": "same-gpu", "torch": "same-version"}
            summaries[group] = {"state": "smoke_passed", "optimizer_updates": 3, "initial_model_state_sha256": initial_hash,
                               "formal_training_started": False, "checkpoint_saved": False, "parameters_changed": True,
                               "positive_boundary_pixels_first_batch": 2, "positive_boundary_loss_first_batch": traces[group][0]["baseline_losses"]["loss_boundary"]}
        return configs, summaries, traces, initial_hash

    def test_same_initialization_inputs_and_real_updates_pass_pair_check(self):
        configs, summaries, traces, initial = self.paired_fixture()
        outcome = compare_pair(configs, summaries, traces, initial, "protocol")
        self.assertEqual(outcome["state"], "smoke_pair_passed")
        self.assertEqual(traces["B1"][0]["batch_fingerprint"], traces["R1"][0]["batch_fingerprint"])
        self.assertEqual(traces["B1"][0]["auxiliary_weighted"], 0)
        self.assertGreater(traces["R1"][0]["auxiliary_weighted"], 0)

    def test_pair_check_rejects_data_order_mismatch(self):
        configs, summaries, traces, initial = self.paired_fixture()
        traces["R1"][1]["flipped"] = [True, True]
        with self.assertRaisesRegex(ValueError, "inputs or augmentation"):
            compare_pair(configs, summaries, traces, initial, "protocol")

    def test_positive_boundary_order_does_not_consume_global_numpy_stream(self):
        class CV:
            IMREAD_GRAYSCALE = 0; INTER_NEAREST = 0
            @staticmethod
            def imread(path, mode):
                return np.array([[150 if path == "positive" else 0]], dtype=np.uint8)
            @staticmethod
            def resize(array, size, interpolation): return array
        data = types.SimpleNamespace(im_list=["0001.jpg", "0002.jpg", "0003.jpg"], edge_list=["zero", "positive", "zero"])
        class Data:
            im_list = data.im_list; edge_list = data.edge_list
            def __len__(self): return 3
        np.random.seed(10); before = np.random.get_state()
        order, coverage = coverage_order(Data(), CV)
        after = np.random.get_state()
        self.assertEqual(order[0], 1)
        self.assertEqual(coverage["positive_boundary_image_id"], "0002")
        self.assertTrue(np.array_equal(before[1], after[1]) and before[2:] == after[2:])

    def test_find_accepted_server_check_by_hash_without_inventing_a_run_name(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root / "provenance/namlab").mkdir(parents=True); (root / "records").mkdir()
            entries = {}
            for name in ("resolved.json", "batch_check.json"):
                data = (name + " fixture").encode(); (root / "records" / name).write_bytes(data)
                entries[name] = {"path": "records/" + name, "sha256": hashlib.sha256(data).hexdigest()}
            (root / "provenance/namlab/accepted_batch_check.lock.json").write_text(json.dumps({"metadata": entries}))
            for directory in ("check_wrong", "check_exact"):
                folder = root / "runs" / directory; folder.mkdir(parents=True)
                for name in entries: (folder / name).write_bytes((root / "records" / name).read_bytes())
            (root / "runs/check_wrong/resolved.json").write_bytes(b"different")
            _, matches = accepted_check(root)
            self.assertEqual(matches, [str(root / "runs/check_exact")])


if __name__ == "__main__":
    unittest.main()
