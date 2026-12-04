"""Paired short optimizer smoke, reusing the accepted real-batch integration."""
import hashlib
import importlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import traceback
import numpy as np
import torch

from namlab.compat import prepare_tensorboard_import
from namlab.data import region_dataset
from namlab.losses import auxiliary_loss, baseline_loss_function
from namlab.check_runtime import (UNUSED, cached_vgg, file_hash, model_with_local_weights,
    preparation_metadata, source_guard, tensor_fingerprint, validate_input_files, write_json)
from tools.namlab.audit_server_state import snapshot

ROOT = Path(__file__).resolve().parents[1]


def accepted_check(root=ROOT):
    root = Path(root)
    lock = json.loads((root / "provenance/namlab/accepted_batch_check.lock.json").read_text(encoding="utf-8"))
    for row in lock["metadata"].values():
        if file_hash(root / row["path"]) != row["sha256"]:
            raise ValueError("Accepted real-batch review metadata changed")
    matches = []
    for folder in sorted((root / "runs").glob("check_*")):
        if not folder.is_dir() or folder.is_symlink():
            continue
        if all((folder / name).is_file() and file_hash(folder / name) == lock["metadata"][name]["sha256"]
               for name in ("resolved.json", "batch_check.json")):
            matches.append(str(folder))
    if not matches:
        raise ValueError("Cannot find the already accepted server check by its two metadata hashes")
    return lock, matches


def batch_fingerprint(batch):
    tensors = [("baseline_" + str(i), t) for i, t in enumerate(batch["baseline"])]
    tensors += [("region_targets", batch["region_targets"]), ("region_masks", batch["region_masks"])]
    h = hashlib.sha256(tensor_fingerprint(tensors).encode())
    h.update(json.dumps({"IDs": list(batch["image_id"]), "flipped": batch["flipped"].tolist()}, sort_keys=True).encode())
    return h.hexdigest()


def coverage_order(dataset, cv2, sample_count=12):
    generator = torch.Generator().manual_seed(10)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    positive = None
    positive_pixels = 0
    for index in sorted(range(len(dataset)), key=lambda i: Path(dataset.im_list[i]).stem):
        edge = cv2.imread(dataset.edge_list[index], cv2.IMREAD_GRAYSCALE)
        if edge is None:
            raise ValueError("Cannot read a frozen boundary PNG")
        edge = cv2.resize(edge, (352, 352), interpolation=cv2.INTER_NEAREST)
        amount = int(np.isin(edge, [100, 150]).sum())
        if amount:
            positive, positive_pixels = index, amount
            break
    if positive is None:
        raise ValueError("No positive boundary label remains after baseline 352 nearest resize")
    order = [positive] + [index for index in order if index != positive]
    return order[:sample_count], {"positive_boundary_image_id": Path(dataset.im_list[positive]).stem,
                                  "positive_pixels_at_352": positive_pixels,
                                  "policy": "Smoke-only coverage ordering, same for B1/R1; formal shuffle is not reproduced"}


def optimizer_steps(model, optimizer, scaler, calculate, context, batches, weights, max_steps, sink,
                    require_positive_boundary=True):
    """Do real finite-gradient updates; no epoch scheduler, checkpoint or resume."""
    model.train()
    device = next(model.parameters()).device
    original_step = optimizer.step
    counter = {"updates": 0}
    def counted_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        counter["updates"] += 1
        return result
    optimizer.step = counted_step
    traces = []
    try:
        for step, batch in enumerate(islice(batches, max_steps), 1):
            fingerprint = batch_fingerprint(batch)
            inputs = tuple(t.to(device).float() for t in batch["baseline"])
            targets = batch["region_targets"].to(device).float()
            masks = batch["region_masks"].to(device).float()
            positive = int(((inputs[3] == 100) | (inputs[3] == 150)).sum())
            if step == 1 and require_positive_boundary and positive <= 0:
                raise ValueError("First smoke batch must exercise positive boundary supervision")
            optimizer.zero_grad()
            boundary, saliency = model(inputs[0])
            parts = calculate(context, inputs[0], inputs[1], inputs[2], inputs[3].squeeze(1), inputs[4], boundary, saliency)
            aux, terms = auxiliary_loss(saliency, targets, masks, weights)
            total = parts["loss"] + aux
            if not all(torch.isfinite(v).all() for v in list(parts.values()) + terms + [total]):
                raise ValueError("Non-finite smoke loss")
            if step == 1 and require_positive_boundary and float(parts["loss_boundary"].detach()) <= 0:
                raise ValueError("Positive boundary branch was not exercised")
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            missing = [name for name, p in model.named_parameters()
                       if p.requires_grad and p.grad is None and name.split(".")[0] not in UNUSED]
            bad = [name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            if missing or bad:
                raise ValueError({"missing_gradients": missing, "nonfinite_gradients": bad})
            previous = counter["updates"]
            scaler.step(optimizer)
            scaler.update()
            if counter["updates"] != previous + 1:
                raise ValueError("GradScaler skipped an optimizer update")
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError("A learnable tensor became non-finite")
            row = {"step": step, "optimizer_updates": counter["updates"], "image_ids": list(batch["image_id"]),
                   "flipped": batch["flipped"].tolist(), "batch_fingerprint": fingerprint,
                   "lr": optimizer.param_groups[0]["lr"],
                   "boundary_positive_pixels": positive,
                   "baseline_losses": {key: float(value.detach()) for key, value in parts.items()},
                   "auxiliary_raw_BCE": [float(value.detach()) for value in terms],
                   "auxiliary_weighted": float(aux.detach()), "total_loss": float(total.detach()),
                   "aux_valid_pixels": masks.sum(dim=(0, 2, 3)).tolist(), "gradients_finite": True}
            traces.append(row); sink(row)
        if len(traces) != max_steps or counter["updates"] != max_steps:
            raise ValueError("Smoke did not execute the exact requested optimizer-step count")
    except Exception as exc:
        exc.optimizer_updates_completed = counter["updates"]
        raise
    finally:
        optimizer.step = original_step
    return traces


def run_smoke_worker(run_directory, group):
    run = Path(run_directory).resolve()
    if run.name != group or group not in ("B1", "R1") or run.parent.parent != ROOT / "runs" or not run.parent.name.startswith("smoke_pair_"):
        raise ValueError("Smoke must write a fresh group directory under its independent pair run")
    status_path = run / "status.json"
    status = {"state": "running", "mode": "smoke", "formal_training_started": False, "optimizer_updates": 0,
              "group": group, "run_directory": str(run)}
    write_json(status_path, status)
    spec = json.loads((ROOT / "provenance/namlab/server_inputs_20261204.lock.json").read_text(encoding="utf-8"))
    original = Path(spec["dataset_root"]).parents[3]
    before_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
    traces = []
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Smoke worker requires one responsive visible CUDA device")
        torch.cuda.set_device(0)
        base_lock = source_guard()
        protocol_path = run.parent / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if protocol["mode"] != "smoke" or protocol["steps_per_group"] != 3 or protocol["code_commit"] != before_git["new_project"]["head"]["value"]:
            raise ValueError("Smoke pair protocol or source commit changed")
        for name, expected in protocol["source_sha256"].items():
            if file_hash(ROOT / name) != expected:
                raise ValueError("Source/config changed after pair launch: " + name)
        approval, accepted_directories = accepted_check()
        prep_lock, metadata, records, prep = preparation_metadata()
        verified_count = validate_input_files(spec, records, prep)
        recipe_path = ROOT / "configs/namlab" / ("baseline.json" if group == "B1" else "region_additive.json")
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        weights = (0., 0., 0.) if group == "B1" else (.10, .15, .25)
        if recipe["region_weights"] != list(weights) or recipe["original_scribble_weight"] != 1 or recipe["seed"] != 10:
            raise ValueError("Smoke recipe differs from frozen B1/R1")
        from config.config import cfg
        cfg.DATASET.TRAIN_SET = str(Path(spec["dataset_root"]) / "train")
        cfg.DATASET.MEAN_STD = spec["mean_std"]["path"]
        cfg.TRAIN.BATCH_SIZE = 4; cfg.TRAIN.TRAIN_IMG_SIZE = 352
        os.environ["SBANET_BOUNDARY_DIR"] = spec["boundary_bank"]["path"]
        compatibility = prepare_tensorboard_import()
        trainer_module = importlib.import_module("core.train.trainer_SSBANet")
        loader_module = importlib.import_module("core.data.data_loader_fetch4")
        loss_module = importlib.import_module("model.loss_function.train_loss")
        import cv2
        weight_path = cached_vgg(approval["pretrained_path"])
        if file_hash(weight_path) != approval["pretrained_sha256"]:
            raise ValueError("VGG weight differs from accepted real-batch check")
        if str(torch.__version__) != approval["torch_version"]:
            raise ValueError("PyTorch version differs from accepted initialization")
        random.seed(10); np.random.seed(10); torch.manual_seed(10); torch.cuda.manual_seed_all(10)
        model, model_compat = model_with_local_weights(weight_path)
        initial_hash = tensor_fingerprint(model.state_dict().items())
        if initial_hash != approval["initial_model_state_sha256"]:
            raise ValueError("Smoke initialization differs from the accepted fresh model")
        initial_parameters = tensor_fingerprint(model.named_parameters())
        dataset = region_dataset(loader_module.MyDataSet, cfg.DATASET.TRAIN_SET, prep / "targets", records, p=cfg.TRAIN.DEFAULT_AUG_P)
        order, coverage = coverage_order(dataset, cv2)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4, sampler=order, num_workers=0,
                    drop_last=True, pin_memory=True, generator=torch.Generator().manual_seed(10))
        import types
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
            smooth_loss=loss_module.smoothness_loss(size_average=True), loss_lsc=loss_module.LocalSaliencyCoherence().cuda(),
            loss_lsc_kernels_desc_defaults=[{"weight": 1, "xy": 6, "rgb": 0.1}], loss_lsc_radius=5)
        optimizer = trainer_module.parser_optimizer(cfg, model)
        expected_optimizer = recipe["optimizer"]
        if optimizer.param_groups[0]["lr"] != expected_optimizer["lr"] or optimizer.param_groups[0]["weight_decay"] != expected_optimizer["weight_decay"]:
            raise ValueError("Original optimizer differs from frozen recipe")
        original_sha = next(row["sha256"] for row in base_lock["sources"] if row["path"] == "core/train/trainer_SSBANet.py")
        calculate = baseline_loss_function(ROOT / "core/train/trainer_SSBANet.py", original_sha)
        config = {"run_directory": str(run), "group": group, "mode": "smoke", "code_commit": before_git["new_project"]["head"]["value"],
                  "recipe_sha256": file_hash(recipe_path), "pair_protocol_sha256": file_hash(protocol_path), "initial_model_state_sha256": initial_hash,
                  "initial_parameter_sha256": initial_parameters, "pretrained_sha256": approval["pretrained_sha256"],
                  "accepted_check_matches": accepted_directories, "preparation_run": str(prep),
                  "input_and_cache_hashes_verified": verified_count, "batch_size": 4, "optimizer_steps_requested": 3,
                  "region_weights": list(weights), "original_scribble_weight": 1, "seed": 10,
                  "smoke_sample_order": [Path(dataset.im_list[i]).stem for i in order], "coverage": coverage,
                  "GPU": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "torch": str(torch.__version__), "numpy": np.__version__, "compatibility": {"tensorboard": compatibility, "model": model_compat},
                  "scheduler_steps": 0, "scheduler_note": "Smoke is 3 steps in epoch1; original epoch>=20 schedule is not entered",
                  "formal_training_started": False, "checkpoint_saved": False}
        write_json(run / "config.json", config)
        torch.cuda.reset_peak_memory_stats(0)
        scaler = torch.cuda.amp.GradScaler()
        with (run / "steps.jsonl").open("x", encoding="utf-8") as log:
            def sink(row):
                log.write(json.dumps(row) + "\n"); log.flush()
                traces.append(row); status["optimizer_updates"] = row["optimizer_updates"]
                print(group, "SMOKE_STEP", row["step"], "/3 total_loss=", row["total_loss"], "boundary=", row["baseline_losses"]["loss_boundary"], flush=True)
            optimizer_steps(model, optimizer, scaler, calculate, context, loader, weights, 3, sink)
        final_parameters = tensor_fingerprint(model.named_parameters())
        if initial_parameters == final_parameters:
            raise ValueError("Three real optimizer calls did not change model parameters")
        source_guard()
        after_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
        if before_git != after_git:
            raise ValueError("Git state changed during smoke")
        summary = {"state": "smoke_passed", "group": group, "mode": "smoke", "run_directory": str(run),
                   "optimizer_updates": 3, "parameters_changed": True, "initial_model_state_sha256": initial_hash,
                   "initial_parameter_sha256": initial_parameters, "final_parameter_sha256": final_parameters,
                   "pretrained_sha256": approval["pretrained_sha256"], "positive_boundary_pixels_first_batch": traces[0]["boundary_positive_pixels"],
                   "positive_boundary_loss_first_batch": traces[0]["baseline_losses"]["loss_boundary"],
                   "all_losses_and_gradients_finite": True, "original_git_state_unchanged": True,
                   "formal_training_started": False, "checkpoint_saved": False,
                   "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(0) / 1024 ** 2}
        write_json(run / "summary.json", summary)
        write_json(run / "git_states.json", {"before": before_git, "after": after_git})
        status.update(state="smoke_passed", optimizer_updates=3)
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(group, "THREE_REAL_UPDATES: PASS", flush=True)
    except Exception as exc:
        status.update(state="failed", error=type(exc).__name__ + ": " + str(exc),
                      optimizer_updates=getattr(exc, "optimizer_updates_completed", status["optimizer_updates"]))
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        write_json(run / "failure.json", {"message": str(exc), "traceback": traceback.format_exc(),
                   "completed_updates_logged": len(traces), "formal_training_started": False})
        raise
