"""Frozen 80-epoch B1/R1 training from fresh accepted initialization."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import types
import numpy as np
import torch

from namlab.compat import prepare_tensorboard_import
from namlab.data import region_dataset
from namlab.losses import baseline_loss_function
from namlab.smoke import accepted_check, optimizer_steps
from namlab.check_runtime import (cached_vgg, file_hash, model_with_local_weights, preparation_metadata,
                                 source_guard, tensor_fingerprint, validate_input_files, write_json)
from namlab.result_sync import ResultPublisher
from tools.namlab.audit_server_state import snapshot

ROOT = Path(__file__).resolve().parents[1]


def smoke_approval(root=ROOT):
    root = Path(root)
    lock = json.loads((root / "provenance/namlab/accepted_smoke_pair.lock.json").read_text(encoding="utf-8"))
    for row in lock["metadata"].values():
        if file_hash(root / row["path"]) != row["sha256"]:
            raise ValueError("Accepted smoke metadata changed")
    for name, expected in lock["tested_source_sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError("Previously tested integration source/config changed: " + name)
    server = Path(lock["server_run_directory"])
    if server.parent != root / "runs" or not server.is_dir() or server.is_symlink():
        raise ValueError("Accepted real server smoke directory is missing")
    for name in ("protocol.json", "pair_summary.json", "B1/config.json", "B1/summary.json", "R1/config.json", "R1/summary.json"):
        if file_hash(server / name) != lock["metadata"][name]["sha256"]:
            raise ValueError("Real smoke file changed since review: " + name)
    return lock


def verify_protocol(pair, root=ROOT):
    pair, root = Path(pair), Path(root)
    protocol = json.loads((pair / "protocol.json").read_text(encoding="utf-8"))
    if protocol["mode"] != "train" or protocol["plan"]["epochs"] != 80 or protocol["plan"]["updates_per_group"] != 28000:
        raise ValueError("Unexpected formal training protocol")
    for name, expected in protocol["source_sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError("Training source/config changed during run: " + name)
    return protocol


def stable_source_git(state):
    # Result refs/worktree refs may advance; running code HEAD/index/content must not.
    return {k: state.get(k) for k in ("is_git_repository", "head", "branch", "status",
                                     "unstaged_diff_sha256", "staged_diff_sha256", "index_sha256")}


def epoch_stream(rows, expected_ids, expected_steps):
    if len(rows) != expected_steps:
        raise ValueError("Unexpected epoch batch count")
    ids = [sid for row in rows for sid in row["image_ids"]]
    if len(ids) != len(expected_ids) or len(set(ids)) != len(ids) or set(ids) != set(expected_ids):
        raise ValueError("Epoch does not cover exactly the frozen 1400 training IDs")
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps({"IDs": row["image_ids"], "flip": row["flipped"], "batch": row["batch_fingerprint"]}, sort_keys=True).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def finish_epoch(epoch, plan, scheduler, checkpoint_callback):
    """Preserve checkpoint-before-scheduler order and original epoch>=20 LR steps."""
    before = [group["lr"] for group in scheduler.optimizer.param_groups]
    checkpoint = checkpoint_callback() if epoch in plan["checkpoint_epochs"] else None
    stepped = epoch >= plan["scheduler_start_epoch"]
    if stepped:
        scheduler.step()
    return {"lr_used": before, "lr_next_epoch": [group["lr"] for group in scheduler.optimizer.param_groups],
            "scheduler_stepped": stepped, "checkpoint": checkpoint}


def rng_record(generator):
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": {"algorithm": n[0], "keys": n[1].tolist(),
            "position": n[2], "has_gauss": n[3], "cached_gaussian": n[4]},
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state(0),
            "loader_generator": generator.get_state()}


def checkpoint_file(path, payload):
    path = Path(path)
    if shutil.disk_usage(path.parent).free < 512 * 1024 ** 2:
        raise RuntimeError("Less than 512MiB remains before checkpoint write")
    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush(); os.fsync(stream.fileno())
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_hash(path)}


def run_group(run_directory, group):
    run = Path(run_directory).resolve()
    if group not in ("B1", "R1") or run.name != group or run.parent.parent != ROOT / "runs" or not run.parent.name.startswith("train_pair_"):
        raise ValueError("Only a fresh group directory in the isolated train pair is allowed")
    pair = run.parent
    protocol = verify_protocol(pair)
    plan = protocol["plan"]
    status_path = run / "status.json"
    status = {"state": "preparing", "mode": "train", "group": group, "run_directory": str(run),
              "epoch_completed": 0, "optimizer_updates": 0, "formal_training_started": False}
    write_json(status_path, status)
    spec = json.loads((ROOT / "provenance/namlab/server_inputs_20261204.lock.json").read_text(encoding="utf-8"))
    original = Path(spec["dataset_root"]).parents[3]
    before_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
    publisher = ResultPublisher(ROOT, pair, protocol["sync_results"])
    checkpoints, epoch_rows = [], []
    updates, current_epoch = 0, 0
    started = time.monotonic()
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one responsive visible CUDA device is required")
        torch.cuda.set_device(0)
        base_lock = source_guard(); smoke_lock = smoke_approval()
        approval, accepted_directories = accepted_check()
        prep_lock, metadata, records, prep = preparation_metadata()
        verified_count = validate_input_files(spec, records, prep)
        if before_git["new_project"]["head"]["value"] != protocol["code_commit"]:
            raise ValueError("Running source HEAD differs from launch commit")
        recipe_path = ROOT / "configs/namlab" / ("baseline.json" if group == "B1" else "region_additive.json")
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        weights = (0., 0., 0.) if group == "B1" else (.1, .15, .25)
        if recipe["region_weights"] != list(weights) or recipe["epochs"] != 80 or recipe["original_scribble_weight"] != 1:
            raise ValueError("Formal recipe changed")
        from config.config import cfg
        cfg.DATASET.TRAIN_SET = str(Path(spec["dataset_root"]) / "train")
        cfg.DATASET.MEAN_STD = spec["mean_std"]["path"]
        cfg.TRAIN.BATCH_SIZE = 4; cfg.TRAIN.TRAIN_IMG_SIZE = 352
        cfg.LOG.SAVE_DIR = str(run / "logs"); cfg.CKPT.SAVE_DIR = str(run / "checkpoints")
        os.environ["SBANET_BOUNDARY_DIR"] = spec["boundary_bank"]["path"]
        compatibility = prepare_tensorboard_import()
        trainer_module = importlib.import_module("core.train.trainer_SSBANet")
        loader_module = importlib.import_module("core.data.data_loader_fetch4")
        loss_module = importlib.import_module("model.loss_function.train_loss")
        if str(torch.__version__) != approval["torch_version"]:
            raise ValueError("Runtime torch differs from accepted checks")
        weight_path = cached_vgg(approval["pretrained_path"])
        if file_hash(weight_path) != approval["pretrained_sha256"]:
            raise ValueError("Pretrained bytes differ")
        random.seed(10); np.random.seed(10); torch.manual_seed(10); torch.cuda.manual_seed_all(10)
        model, model_compat = model_with_local_weights(weight_path)
        initial_hash = tensor_fingerprint(model.state_dict().items())
        if initial_hash != approval["initial_model_state_sha256"] or initial_hash != smoke_lock["initial_model_state_sha256"]:
            raise ValueError("Formal training did not start from the accepted fresh initialization")
        initial_parameter_hash = tensor_fingerprint(model.named_parameters())
        dataset = region_dataset(loader_module.MyDataSet, cfg.DATASET.TRAIN_SET, prep / "targets", records, p=cfg.TRAIN.DEFAULT_AUG_P)
        if len(dataset) != 1400:
            raise ValueError("Expected all 1400 training images")
        generator = torch.Generator().manual_seed(10)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0,
                    pin_memory=True, drop_last=True, generator=generator)
        if len(loader) != 350:
            raise ValueError("Expected 350 full batches per epoch")
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
            smooth_loss=loss_module.smoothness_loss(size_average=True), loss_lsc=loss_module.LocalSaliencyCoherence().cuda(),
            loss_lsc_kernels_desc_defaults=[{"weight": 1, "xy": 6, "rgb": 0.1}], loss_lsc_radius=5)
        optimizer = trainer_module.parser_optimizer(cfg, model)
        if cfg.TRAIN.LR_SCHEDULE.lower() != "exponential" or cfg.TRAIN.LR_POWER != .9 or cfg.CKPT.NUM != 20:
            raise ValueError("Original scheduler settings changed")
        if optimizer.param_groups[0]["lr"] != .0001 or optimizer.param_groups[0]["weight_decay"] != .0005:
            raise ValueError("Original optimizer settings changed")
        scheduler = trainer_module.parser_lr_schedule(cfg, optimizer)
        scaler = torch.cuda.amp.GradScaler()
        original_sha = next(row["sha256"] for row in base_lock["sources"] if row["path"] == "core/train/trainer_SSBANet.py")
        calculate = baseline_loss_function(ROOT / "core/train/trainer_SSBANet.py", original_sha)
        config = {"run_directory": str(run), "group": group, "mode": "train", "source_code_commit": protocol["code_commit"],
                  "pair_protocol_sha256": file_hash(pair / "protocol.json"), "recipe_sha256": file_hash(recipe_path),
                  "initial_model_state_sha256": initial_hash, "initial_parameter_sha256": initial_parameter_hash,
                  "pretrained_sha256": approval["pretrained_sha256"], "pretrained_path": str(weight_path),
                  "accepted_smoke_directory": smoke_lock["server_run_directory"], "accepted_check_matches": accepted_directories,
                  "preparation_run": str(prep), "input_and_cache_hashes_verified": verified_count, "plan": plan,
                  "region_weights": list(weights), "original_scribble_weight": 1, "batch_size": 4, "seed": 10,
                  "GPU": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "torch": str(torch.__version__), "numpy": np.__version__, "cudnn_benchmark": torch.backends.cudnn.benchmark,
                  "cudnn_deterministic": torch.backends.cudnn.deterministic,
                  "compatibility": {"tensorboard": compatibility, "model": model_compat},
                  "resume": False, "smoke_weights_used": False, "GT_or_test_set_read": False,
                  "logging": "JSON components; no pseudo-dense training accuracy used as an evaluation metric"}
        write_json(run / "config.json", config)
        (run / "checkpoints").mkdir()
        accepted_resolved = json.loads((ROOT / approval["metadata"]["resolved.json"]["path"]).read_text(encoding="utf-8"))
        status.update(state="training", formal_training_started=True)
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(group, "FORMAL_TRAINING_STARTED: YES | EPOCHS 80 | BATCH 4 | STEPS/EPOCH 350", flush=True)
        with (run / "steps.jsonl").open("x", encoding="utf-8") as steps_log, (run / "epochs.jsonl").open("x", encoding="utf-8") as epochs_log:
            for epoch in range(1, 81):
                current_epoch = epoch
                verify_protocol(pair); source_guard()
                epoch_started = time.monotonic()
                torch.cuda.reset_peak_memory_stats(0)
                def checked_batches():
                    for batch_index, batch in enumerate(loader):
                        if epoch == 1 and batch_index == 0:
                            if list(batch["image_id"]) != accepted_resolved["batch_IDs"] or batch["flipped"].tolist() != accepted_resolved["batch_flipped"]:
                                raise ValueError("First formal batch differs from the accepted ordinary shuffled check")
                        yield batch
                def sink(row):
                    record = dict(row, epoch=epoch, global_optimizer_updates=updates + row["optimizer_updates"])
                    steps_log.write(json.dumps(record) + "\n")
                    if epoch == 1 and row["step"] == 1:
                        original_loss = json.loads((ROOT / approval["metadata"]["batch_check.json"]["path"]).read_text(encoding="utf-8"))["baseline_losses"]["loss"]
                        if not math.isclose(row["baseline_losses"]["loss"], original_loss, rel_tol=1e-5, abs_tol=1e-7):
                            raise ValueError("First formal original loss differs from accepted fresh-model check")
                    if row["step"] % 10 == 0 or row["step"] == 1:
                        steps_log.flush()
                        print(group, "epoch", epoch, "/80 step", row["step"], "/350 loss", round(row["total_loss"], 6), flush=True)
                traces = optimizer_steps(model, optimizer, scaler, calculate, context, checked_batches(), weights, 350, sink, require_positive_boundary=False)
                updates += len(traces)
                stream_hash = epoch_stream(traces, records, 350)
                if not any(t["boundary_positive_pixels"] > 0 for t in traces):
                    raise ValueError("Full epoch did not cover positive boundary supervision")
                if group == "R1":
                    baseline_epochs = [json.loads(line) for line in (pair / "B1/epochs.jsonl").read_text(encoding="utf-8").splitlines()]
                    if len(baseline_epochs) != 80 or baseline_epochs[epoch - 1]["data_stream_sha256"] != stream_hash:
                        raise ValueError("R1 input stream differs from matched B1 epoch")
                def save_checkpoint():
                    payload = {"net": model.state_dict(), cfg.TRAIN.OPTIMIZER: optimizer.state_dict(), "epoch": epoch - 1,
                               "epoch_completed": epoch, "scheduler_before_pending_step": scheduler.state_dict(),
                               "scheduler_step_pending": epoch >= 20, "scaler": scaler.state_dict(), "rng": rng_record(generator),
                               "provenance": {"source_code_commit": protocol["code_commit"], "group": group,
                                   "initial_model_state_sha256": initial_hash, "recipe_sha256": file_hash(recipe_path),
                                   "pair_protocol_sha256": config["pair_protocol_sha256"], "optimizer_updates": updates}}
                    item = checkpoint_file(run / "checkpoints" / (str(epoch) + "-ckpt.pth"), payload)
                    item.update(epoch=epoch, optimizer_updates=updates)
                    checkpoints.append(item)
                    (run / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8")
                    return item
                transition = finish_epoch(epoch, plan, scheduler, save_checkpoint)
                row = {"epoch": epoch, "optimizer_updates_total": updates, "batches": 350, "unique_train_images": 1400,
                       "data_stream_sha256": stream_hash, "lr_used": transition["lr_used"][0], "lr_next_epoch": transition["lr_next_epoch"][0],
                       "scheduler_stepped": transition["scheduler_stepped"],
                       "baseline_losses_mean": {key: sum(t["baseline_losses"][key] for t in traces) / 350 for key in traces[0]["baseline_losses"]},
                       "auxiliary_raw_BCE_mean": [sum(t["auxiliary_raw_BCE"][j] for t in traces) / 350 for j in range(3)],
                       "auxiliary_weighted_mean": sum(t["auxiliary_weighted"] for t in traces) / 350,
                       "total_loss_mean": sum(t["total_loss"] for t in traces) / 350,
                       "boundary_positive_pixels": sum(t["boundary_positive_pixels"] for t in traces),
                       "batches_with_positive_boundary": sum(t["boundary_positive_pixels"] > 0 for t in traces),
                       "all_losses_gradients_finite": True, "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(0) / 1024 ** 2,
                       "elapsed_seconds": time.monotonic() - epoch_started, "checkpoint_sha256": transition["checkpoint"]["sha256"] if transition["checkpoint"] else None}
                epoch_rows.append(row); epochs_log.write(json.dumps(row) + "\n"); epochs_log.flush()
                status.update(epoch_completed=epoch, optimizer_updates=updates, lr_next=row["lr_next_epoch"], last_epoch=row)
                status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
                print(group, "EPOCH_COMPLETED", epoch, "updates", updates, "mean_loss", row["total_loss_mean"], "next_lr", row["lr_next_epoch"], flush=True)
                if epoch in plan["result_milestones"]:
                    publisher.publish(group + " epoch " + str(epoch))
        source_guard(); verify_protocol(pair)
        after_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
        if before_git["original"] != after_git["original"] or before_git["GeleNet"] != after_git["GeleNet"]:
            raise ValueError("Original project Git state changed during formal training")
        if stable_source_git(before_git["new_project"]) != stable_source_git(after_git["new_project"]):
            raise ValueError("Running source HEAD/index/content changed")
        final_parameters = tensor_fingerprint(model.named_parameters())
        if final_parameters == initial_parameter_hash or updates != 28000:
            raise ValueError("Formal update count or parameter change is invalid")
        summary = {"state": "completed", "mode": "train", "group": group, "run_directory": str(run), "epochs_completed": 80,
                   "optimizer_updates": updates, "initial_model_state_sha256": initial_hash, "initial_parameter_sha256": initial_parameter_hash,
                   "final_parameter_sha256": final_parameters, "all_epochs_cover_1400_unique_images": True,
                   "all_losses_and_gradients_finite": True, "final_checkpoint": checkpoints[-1], "saved_epochs": [p["epoch"] for p in checkpoints],
                   "original_git_state_unchanged": True, "running_source_head_index_unchanged": True,
                   "result_branch_refs_may_advance": protocol["sync_results"], "evaluation_performed": False,
                   "pretrained_sha256": approval["pretrained_sha256"], "elapsed_seconds": time.monotonic() - started}
        write_json(run / "summary.json", summary)
        write_json(run / "git_states.json", {"before": before_git, "after": after_git})
        status.update(state="completed", epoch_completed=80, optimizer_updates=updates)
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        publisher.publish(group + " completed")
        print(group, "FORMAL_80_EPOCHS_COMPLETED", "CHECKPOINT", checkpoints[-1]["path"], flush=True)
    except Exception as exc:
        partial = getattr(exc, "optimizer_updates_completed", 0)
        status.update(state="failed", epoch_in_progress=current_epoch, optimizer_updates=updates + partial,
                      error=type(exc).__name__ + ": " + str(exc))
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        write_json(run / "failure.json", {"message": str(exc), "traceback": traceback.format_exc(),
                   "optimizer_updates": updates + partial, "resume_supported": False, "old_outputs_preserved": True})
        publisher.publish(group + " failed")
        raise
