"""Check full schedule, pairing rejection, checkpoint safety and real result Git isolation."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.train import checkpoint_file, epoch_stream, finish_epoch, stable_source_git
from namlab.result_sync import ResultPublisher
from tools.namlab.train_pair import compare_pair, validate_plan, review_package
from tools.namlab.audit_server_state import snapshot
import test_smoke_pair as smoke_fixtures
from namlab.smoke import optimizer_steps


class FormalTrainTest(unittest.TestCase):
    def plan(self):
        return json.loads((ROOT / "configs/namlab/train_pair.json").read_text(encoding="utf-8"))

    def test_original_LR_steps_all_61_epochs_while_only_four_checkpoints_are_saved(self):
        plan = self.plan()
        parameter = torch.nn.Parameter(torch.tensor(1.))
        optimizer = torch.optim.Adam([parameter], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.9)
        saved, history = [], []
        for epoch in range(1, 81):
            parameter.grad = torch.tensor(.1); optimizer.step()
            def save():
                saved.append((epoch, optimizer.param_groups[0]["lr"], scheduler.last_epoch))
                return epoch
            history.append(finish_epoch(epoch, plan, scheduler, save))
        self.assertEqual([x[0] for x in saved], [20, 40, 60, 80])
        self.assertEqual(history[19]["lr_used"], [1e-4])
        self.assertAlmostEqual(history[20]["lr_used"][0], 9e-5, places=14)
        self.assertAlmostEqual(history[79]["lr_used"][0], 1e-4 * .9 ** 60, places=18)
        self.assertEqual(sum(x["scheduler_stepped"] for x in history), 61)
        for epoch, lr_at_save, scheduler_epoch in saved:
            self.assertEqual(lr_at_save, history[epoch-1]["lr_used"][0])
            self.assertLess(lr_at_save * .9, lr_at_save)
        self.assertEqual(saved[0][2], 0)
        self.assertEqual(saved[-1][2], 60)

    def test_tested_update_engine_preserves_scheduler_wrapper_across_epochs(self):
        fixture = smoke_fixtures.PairedSmokeTest()
        model,batch,context,calculate = fixture.setup_case()
        optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=.9)
        original_step = optimizer.step
        for epoch in (20,21):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows=optimizer_steps(model,optimizer,fixture.scaler(),calculate,context,[batch],(.1,.15,.25),1,lambda row: None,require_positive_boundary=False)
                transition=finish_epoch(epoch,self.plan(),scheduler,lambda: None)
            self.assertEqual(optimizer.step,original_step)
            self.assertEqual(rows[0]["optimizer_updates"],1)
            self.assertFalse(any("optimizer.step" in str(w.message) for w in caught))
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"],.000081,places=14)

    def test_epoch_stream_requires_unique_complete_ids_and_tracks_flip_and_order(self):
        rows = [{"image_ids": ["a", "b"], "flipped": [False, True], "batch_fingerprint": "x"},
                {"image_ids": ["c", "d"], "flipped": [True, False], "batch_fingerprint": "y"}]
        first = epoch_stream(rows, ["a", "b", "c", "d"], 2)
        self.assertEqual(first, epoch_stream(copy.deepcopy(rows), ["d", "c", "b", "a"], 2))
        self.assertNotEqual(first, epoch_stream(rows[::-1], ["a", "b", "c", "d"], 2))
        changed = copy.deepcopy(rows); changed[0]["flipped"][0] = True
        self.assertNotEqual(first, epoch_stream(changed, ["a", "b", "c", "d"], 2))
        changed = copy.deepcopy(rows); changed[1]["image_ids"][0] = "a"
        with self.assertRaises(ValueError): epoch_stream(changed, ["a", "b", "c", "d"], 2)
        with self.assertRaises(ValueError): epoch_stream(rows[:1], ["a", "b", "c", "d"], 2)

    def test_checkpoint_is_loadable_and_never_overwrites_existing_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "80-ckpt.pth"
            payload = {"net": {"x": torch.tensor([2.])}, "epoch": 79, "epoch_completed": 80,
                       "rng": {"numpy": {"keys": [1,2,3]}}, "provenance": {"source_code_commit": "example"}}
            record = checkpoint_file(path, payload)
            self.assertEqual(record["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(torch.load(path, weights_only=True)["epoch"], 79)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError): checkpoint_file(path, {"net": {}})
            self.assertEqual(before, path.read_bytes())

    def pair_fixture(self):
        plan = self.plan(); initial = plan["initial_model_state_sha256"]
        protocol = {"plan": plan, "code_commit": "code"}
        configs, summaries, epochs, checkpoints = {}, {}, {}, {}
        for group in ("B1", "R1"):
            configs[group] = {"group": group, "mode": "train", "plan": plan, "source_code_commit": "code",
                "pair_protocol_sha256": "protocol", "initial_model_state_sha256": initial,
                "GT_or_test_set_read": False, "resume": False, "smoke_weights_used": False,
                "seed": 10, "batch_size": 4, "visible_devices": "GPU-fixture", "torch": "1.9.0+cu111",
                "numpy": "1.23.5", "pretrained_sha256": "pretrained", "initial_parameter_sha256": "params",
                "cudnn_benchmark": False, "cudnn_deterministic": False,
                "region_weights": [0,0,0] if group == "B1" else [.1,.15,.25], "original_scribble_weight": 1}
            checkpoints[group] = [{"epoch": e, "sha256": group+str(e)} for e in (20,40,60,80)]
            summaries[group] = {"group": group, "state": "completed", "epochs_completed": 80,
                "optimizer_updates": 28000, "initial_model_state_sha256": initial,
                "initial_parameter_sha256": "params", "final_parameter_sha256": group + "final",
                "all_epochs_cover_1400_unique_images": True, "all_losses_and_gradients_finite": True,
                "original_git_state_unchanged": True, "running_source_head_index_unchanged": True,
                "evaluation_performed": False, "saved_epochs": [20,40,60,80], "final_checkpoint": checkpoints[group][-1]}
            epochs[group] = [{"epoch": e, "optimizer_updates_total": e*350, "batches": 350,
                "unique_train_images": 1400, "lr_used": 1e-4 * .9 ** max(0,e-20),
                "lr_next_epoch": 1e-4 * .9 ** max(0,e-19), "scheduler_stepped": e >= 20,
                "all_losses_gradients_finite": True, "total_loss_mean": 1., "boundary_positive_pixels": 6,
                "checkpoint_sha256": group+str(e) if e in (20,40,60,80) else None,
                "auxiliary_weighted_mean": 0. if group == "B1" else .1, "data_stream_sha256": "input"+str(e)} for e in range(1,81)]
        return configs, summaries, epochs, checkpoints, protocol

    def test_full_pair_accepts_then_rejects_corruption_in_late_epochs(self):
        fixture = self.pair_fixture()
        result = compare_pair(*fixture, "protocol")
        self.assertEqual(result["state"], "train_pair_completed")
        for kind in ("stream", "lr", "updates", "finite", "checkpoint", "test", "initial"):
            c,s,e,k,p = copy.deepcopy(fixture)
            if kind == "stream": e["R1"][79]["data_stream_sha256"] = "changed flip"
            if kind == "lr": e["R1"][39]["lr_used"] = 1e-4
            if kind == "updates": s["B1"]["optimizer_updates"] -= 1
            if kind == "finite": e["R1"][79]["total_loss_mean"] = float("nan")
            if kind == "checkpoint": k["R1"][-1]["sha256"] = "wrong"
            if kind == "test": c["R1"]["GT_or_test_set_read"] = True
            if kind == "initial": c["R1"]["initial_model_state_sha256"] = "smoke weights"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                compare_pair(c,s,e,k,p,"protocol")

    def test_plan_rejects_short_run_or_test_selected_checkpoint(self):
        for key, value in (("epochs", 3), ("batch_size", 2), ("scheduler_start_epoch", 40), ("test_based_checkpoint_selection", True)):
            plan = self.plan(); plan[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_plan(plan)


class ResultGitTest(unittest.TestCase):
    def git(self, path, *args):
        return subprocess.check_output(["git", "-C", str(path), *args], stderr=subprocess.PIPE).decode().strip()

    def setup_repo(self, tmp):
        root = Path(tmp) / "source"; root.mkdir()
        self.git(root, "init", "-b", "exp/namlab-region-20261204")
        self.git(root, "config", "user.name", "Fixture")
        self.git(root, "config", "user.email", "fixture@example.invalid")
        (root/".gitignore").write_text("/runs/\n*.pth\n", encoding="utf-8")
        (root/"source.txt").write_text("immutable source", encoding="utf-8")
        self.git(root,"add","."); self.git(root,"commit","-m","Initial fixture")
        remote=Path(tmp)/"remote.git"; remote.mkdir(); self.git(remote,"init","--bare")
        self.git(root,"remote","add","personal",str(remote))
        pair=root/"runs/train_pair_fixture"; (pair/"B1").mkdir(parents=True)
        (pair/"protocol.json").write_text(json.dumps({"code_commit": self.git(root,"rev-parse","HEAD")}),encoding="utf-8")
        (pair/"B1/status.json").write_text('{"epoch":20}',encoding="utf-8")
        (pair/"B1/steps.jsonl").write_text("do not publish step traces",encoding="utf-8")
        (pair/"B1/80-ckpt.pth").write_bytes(b"large checkpoint placeholder")
        return root,pair,remote

    def test_real_commit_pushes_metadata_only_and_keeps_running_source_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,pair,remote=self.setup_repo(tmp)
            before=stable_source_git(snapshot(root))
            publisher=ResultPublisher(root,pair)
            first=publisher.publish("B1 epoch20")
            self.assertTrue(first["push_verified"],first)
            self.assertEqual(before,stable_source_git(snapshot(root)))
            (pair/"B1/status.json").write_text('{"epoch":40}',encoding="utf-8")
            second=publisher.publish("B1 epoch40")
            self.assertTrue(second["push_verified"],second)
            self.assertNotEqual(first["local_commit"],second["local_commit"])
            self.assertEqual(before,stable_source_git(snapshot(root)))
            tracked=self.git(remote,"ls-tree","-r","--name-only",publisher.branch)
            self.assertIn("B1/status.json",tracked)
            self.assertNotIn("80-ckpt.pth",tracked); self.assertNotIn("steps.jsonl",tracked)
            self.assertEqual(self.git(remote,"rev-parse",publisher.branch),second["local_commit"])
            self.git(root,"worktree","remove",str(publisher.tree))

    def test_push_failure_keeps_local_commit_for_retry_without_stopping_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,pair,remote=self.setup_repo(tmp)
            self.git(root,"remote","remove","personal")
            publisher=ResultPublisher(root,pair)
            state=publisher.publish("B1 epoch20")
            self.assertFalse(state["push_verified"])
            self.assertIn("local_commit",state)
            self.assertIn("--publish-only",state["retry_command"])
            self.git(root,"remote","add","personal",str(remote))
            retry=publisher.publish("retry")
            self.assertTrue(retry["push_verified"],retry)
            self.git(root,"worktree","remove",str(publisher.tree))

    def test_rejects_paths_outside_formal_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError): ResultPublisher(tmp,Path(tmp)/"other")


if __name__ == "__main__":
    unittest.main()
