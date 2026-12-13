"""Baseline-loss training, exact epoch-boundary resume and fixed-epoch inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent


def configure_cuda(torch, gpu):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA device")
    torch.cuda.set_device(0)
    allocator_limit_mib = None
    if gpu["shared_gpu7"]:
        if gpu["index"] != 7:
            raise RuntimeError("Shared memory budget is authorized only for physical GPU 7")
        from gpu import SHARED_GPU7_ALLOCATOR_LIMIT_MIB
        allocator_limit_mib = SHARED_GPU7_ALLOCATOR_LIMIT_MIB
        total_bytes = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(allocator_limit_mib * 1024**2 / total_bytes, 0)
    torch.cuda.reset_peak_memory_stats(0)
    return allocator_limit_mib


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    os.replace(str(temp), str(path))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_map(folder, suffix):
    paths = sorted(folder.glob("*" + suffix))
    result = {p.stem: p for p in paths}
    if not result or len(paths) != len(result):
        raise ValueError("Empty or duplicate input IDs: " + str(folder))
    return result


def validate_inputs(config):
    fixed = {"input_size": 352, "batch_size": 4, "epochs": 80, "region_weights": [0, 0, 0],
             "optimizer": {"name": "Adam", "lr": 1e-4, "weight_decay": 5e-4},
             "scheduler": {"gamma": 0.9, "start_epoch": 20}}
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError("This backbone comparison uses the fixed protocol: " + key)
    root = Path(config["dataset_root"])
    manifest = root / "train.txt"
    if digest(manifest) != "c99db38c992fd62bdcc465dc6150d06917fbb06adb62cfce9d060d1789382518":
        raise ValueError("The reviewed train1400 manifest differs")
    ids = [Path(s.strip()).stem for s in manifest.read_text().splitlines() if s.strip()]
    if len(ids) != 1400 or len(set(ids)) != 1400:
        raise ValueError("Expected 1400 unique train IDs")
    banks = {"train_image": file_map(root/"train/image", ".jpg"),
             "scribble": file_map(root/"train/scribble", ".png"),
             "gray": file_map(root/"train/gray", ".png"),
             "boundary": file_map(Path(config["boundary_dir"]), ".png"),
             "test_image": file_map(root/"test/image", ".jpg"),
             "test_gt": file_map(root/"test/gt", ".png")}
    for key in ("train_image", "scribble", "gray", "boundary"):
        if set(banks[key]) != set(ids):
            raise ValueError("Training bank IDs differ: " + key)
    if len(banks["test_image"]) != 600 or banks["test_image"].keys() != banks["test_gt"].keys():
        raise ValueError("Expected test600 image/GT IDs")
    if set(ids) & set(banks["test_image"]):
        raise ValueError("Train/test IDs overlap")
    record = {}
    for key, mapping in banks.items():
        h = hashlib.sha256()
        for sid, path in sorted(mapping.items()):
            h.update(sid.encode())
            h.update(bytes.fromhex(digest(path)))
        record[key] = h.hexdigest()
    record["mean_std"] = digest(root/"S-EOR-mean-std.mat")
    if record["mean_std"] != "40541d369a8730f477e9b5e62b3e0fbe5484e474e683bb03047d868397dee435":
        raise ValueError("Mean/std file differs from reviewed baseline")
    return record


def bootstrap(config, name, device, pretrained=True):
    import numpy as np
    import torch
    sys.path.insert(0, str(HERE/"reference"))
    from config.config import cfg
    cfg.TRAIN.TRAIN_IMG_SIZE = 352
    cfg.DATASET.MEAN_STD = str(Path(config["dataset_root"])/"S-EOR-mean-std.mat")
    cfg.DATASET.TEST_SET = str(Path(config["dataset_root"])/"test")
    os.environ["SBANET_BOUNDARY_DIR"] = config["boundary_dir"]
    from core.data.data_loader_fetch4 import MyDataSet, MyTestDataSet
    from model.loss_function.train_loss import LocalSaliencyCoherence, smoothness_loss
    from loss_extractor import baseline_loss_function
    from network import SBANet
    from backbones import FeatureAdapter
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.backends.cudnn.benchmark = os.environ.get("SBANET_SHARE_GPU7", "0") != "1"
        torch.backends.cudnn.deterministic = False
    from prepare import ASSETS
    weights = ASSETS/"weights"/(name+".pth")
    adapter = FeatureAdapter(name, weights if pretrained else None, seed=config["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        model = SBANet(adapter, memory_checkpointing=os.environ.get("SBANET_SHARE_GPU7", "0") == "1")
    model.to(device)
    data = MyDataSet(str(Path(config["dataset_root"])/"train"))
    generator = torch.Generator().manual_seed(config["seed"])
    loader = torch.utils.data.DataLoader(data, batch_size=4, shuffle=True, num_workers=0,
                                        drop_last=True, pin_memory=(device=="cuda"), generator=generator)
    from types import SimpleNamespace
    context = SimpleNamespace(loss_fn=torch.nn.BCELoss().to(device),
        smooth_loss=smoothness_loss(size_average=True), loss_lsc=LocalSaliencyCoherence().to(device),
        loss_lsc_kernels_desc_defaults=[{"weight": 1, "xy": 6, "rgb": 0.1}], loss_lsc_radius=5)
    ref = HERE/"reference/trainer_loss_reference.py"
    loss = baseline_loss_function(ref, digest(ref))
    return torch, np, model, loader, generator, context, loss, MyTestDataSet


def probe_adam_memory(torch, model, batch, context, loss_fn, optimizer):
    """Hold Adam-sized buffers through a second backward without parameter updates."""
    active_parameters = [p for p in model.parameters() if p.grad is not None]
    state_buffers = []
    for parameter in active_parameters:
        state_buffers.extend([torch.zeros_like(parameter), torch.zeros_like(parameter)])
    optimizer.zero_grad(set_to_none=True)
    outputs = model(batch[0])
    parts = loss_fn(context, batch[0], batch[1], batch[2], batch[3].squeeze(1), batch[4], *outputs)
    if not torch.isfinite(parts["loss"]):
        raise RuntimeError("Nonfinite loss during Adam memory probe")
    parts["loss"].backward()
    workspace_buffers = [torch.empty_like(p) for p in active_parameters]
    # Retain these allocations until the caller records the peak statistics.
    return {"outputs": outputs, "parts": parts, "state_buffers": state_buffers,
            "workspace_buffers": workspace_buffers}


def rng_state(torch, np, generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "loader": generator.get_state()}


def restore_rng(torch, np, generator, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])


def save_checkpoint(torch, path, state):
    tmp = path.with_suffix(".part")
    torch.save(state, tmp)
    os.replace(str(tmp), str(path))


def infer(torch, model, test_class, config, out):
    import numpy as np
    from PIL import Image
    test = test_class(str(Path(config["dataset_root"])/"test"))
    model.eval()
    predictions = out/"predictions"
    predictions.mkdir(exist_ok=True)
    seen = set()
    with torch.no_grad():
        for index in range(len(test)):
            image, size, _, path = test[index]
            sid = Path(path).stem
            _, logits = model(image[None].to("cuda").float())
            logits = torch.nn.functional.interpolate(logits, size=tuple(size), mode="bilinear", align_corners=False)
            probability = torch.sigmoid(logits[0, 0]).cpu().numpy()
            if not np.isfinite(probability).all():
                raise RuntimeError("Nonfinite test prediction")
            Image.fromarray(np.uint8(probability * 255)).save(predictions/(sid+".png"))
            seen.add(sid)
    if len(seen) != 600:
        raise ValueError("Incomplete inference")
    print("Saved 600 fixed-epoch predictions", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--config", default=str(HERE/"experiment.json"))
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    from gpu import worker_guard
    gpu = worker_guard()  # executed before importing torch or allocating CUDA
    import torch
    allocator_limit_mib = configure_cuda(torch, gpu)
    config = json.loads(Path(args.config).read_text())
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = validate_inputs(config)
    code = {str(f.relative_to(HERE)): digest(f) for f in HERE.rglob("*.py")
            if not any(k in f.parts for k in ("assets", ".venv", "__pycache__"))}
    resolved = {"config": config, "inputs": inputs, "model": args.model, "source_sha256": code,
                "torch": torch.__version__, "numpy": __import__("numpy").__version__,
                "gpu": gpu, "mode": "check" if args.check_only else "train",
                "gpu_policy": {"shared_gpu7": gpu["shared_gpu7"], "allocator_limit_mib": allocator_limit_mib}}
    import importlib.metadata
    resolved["packages"] = {name: importlib.metadata.version(name) for name in
                           ("timm", "torchvision", "mmcv-lite", "mmengine", "numpy", "scipy", "Pillow", "opencv-python-headless")}
    torch, np, model, loader, generator, context, loss_fn, test_class = bootstrap(config, args.model, "cuda")
    resolved["pretrained"] = model.backbone.load_report
    resolved["cudnn"] = {"benchmark": torch.backends.cudnn.benchmark,
                         "deterministic": torch.backends.cudnn.deterministic}
    resolved["activation_checkpointing"] = model.memory_checkpointing
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
    scaler = torch.cuda.amp.GradScaler()
    initial = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    first = next(iter(loader))
    model.train()
    batch = [x.cuda().float() for x in first]
    outputs = model(batch[0])
    parts = loss_fn(context, batch[0], batch[1], batch[2], batch[3].squeeze(1), batch[4], *outputs)
    if not torch.isfinite(parts["loss"]):
        raise RuntimeError("Nonfinite baseline loss")
    parts["loss"].backward()
    first_loss = float(parts["loss"].detach())
    del outputs, parts
    memory_probe = probe_adam_memory(torch, model, batch, context, loss_fn, optimizer)
    outputs, parts = memory_probe["outputs"], memory_probe["parts"]
    for label, module in [("encoder", model.backbone.encoder), ("stem", model.backbone.spatial),
                          ("decoder", model.final_sal_seg), ("boundary", model.fc_boundary_out)]:
        grads = [v.grad for v in module.parameters() if v.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or sum(float(g.abs().sum()) for g in grads) == 0:
            raise RuntimeError("Invalid gradients: " + label)
    for a, b in zip(outputs, (batch[1], batch[1])):
        if a.shape != b.shape:
            raise RuntimeError("Decoder output shape mismatch")
    resolved["check"] = {"state": "passed", "optimizer_updates": 0,
                          "loss": first_loss, "batch_shape": list(batch[0].shape),
                          "adam_memory_probe_loss": float(parts["loss"].detach()),
                          "memory_probe_includes_adam_sized_buffers": True,
                          "activation_checkpointing": model.memory_checkpointing,
                          "cudnn_benchmark": torch.backends.cudnn.benchmark,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 1024**2,
                          "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 1024**2,
                          "allocator_limit_mib": allocator_limit_mib}
    # Momentum, variance and a parameter-sized step temporary still need space after backward.
    adam_headroom_mib = 3 * sum(p.numel() * p.element_size() for p in model.parameters()
                                if p.requires_grad) / 1024**2
    resolved["check"]["estimated_adam_extra_mib"] = adam_headroom_mib
    # The measured peak now includes two persistent Adam-sized states during
    # backward plus a parameter-sized step temporary after backward.
    resolved["check"]["estimated_training_peak_mib"] = resolved["check"]["peak_allocated_mib"]
    if allocator_limit_mib:
        resolved["check"]["estimated_within_allocator_budget"] = (
            resolved["check"]["estimated_training_peak_mib"] <= allocator_limit_mib)
    del outputs, batch, parts, first, memory_probe
    optimizer.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    del initial
    # Restore all RNG streams after the no-update gradient check.
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"]); generator.manual_seed(config["seed"])
    if args.check_only:
        write_json(out/"check.json", resolved)
        return
    last = out/"last.pth"
    start = 1
    if last.exists():
        if not args.resume:
            raise FileExistsError("Existing run needs --resume: " + str(out))
        previous = json.loads((out/"resolved.json").read_text())
        for key in ("config", "inputs", "model", "source_sha256", "torch", "numpy", "pretrained", "packages", "gpu_policy", "cudnn", "activation_checkpointing"):
            if previous[key] != resolved[key]:
                raise ValueError("Resume provenance differs: " + key)
        # This is this script's own locally generated checkpoint and contains NumPy RNG state.
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["net"], strict=True)
        optimizer.load_state_dict(ckpt["adam"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        restore_rng(torch, np, generator, ckpt["rng"])
        start = ckpt["epoch"] + 1
        del ckpt
    else:
        if (out/"resolved.json").exists():
            raise RuntimeError("Interrupted before first checkpoint. Use a fresh suite directory.")
        write_json(out/"resolved.json", resolved)
    for epoch in range(start, config["epochs"] + 1):
        model.train()
        total = 0.0
        lr = optimizer.param_groups[0]["lr"]
        tic = time.time()
        for step, values in enumerate(loader, 1):
            batch = [x.cuda(non_blocking=True).float() for x in values]
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch[0])
            parts = loss_fn(context, batch[0], batch[1], batch[2], batch[3].squeeze(1), batch[4], *outputs)
            loss = parts["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss at epoch {}, step {}".format(epoch, step))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            if step % 50 == 0:
                print("{} epoch {}/80 step {}/350 loss {:.6f}".format(args.model, epoch, step, float(loss.detach())), flush=True)
        # Original SBA scheduler placement decays only after saved epochs, beginning at 20.
        if epoch >= 20:
            scheduler.step()
        state = {"net": model.state_dict(), "adam": optimizer.state_dict(), "epoch": epoch,
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "rng": rng_state(torch, np, generator)}
        save_checkpoint(torch, last, state)
        if epoch == config["epochs"]:
            save_checkpoint(torch, out/"80-ckpt.pth", {"net": model.state_dict(), "epoch": epoch})
        row = {"epoch": epoch, "loss": total/len(loader), "lr": lr, "seconds": time.time()-tic}
        with (out/"epochs.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")
        write_json(out/"status.json", row)
        print(args.model, row, flush=True)
    infer(torch, model, test_class, config, out)
    write_json(out/"complete.json", {"state": "complete", "epoch": config["epochs"],
        "checkpoint_sha256": digest(out/"80-ckpt.pth"), "predictions": 600,
        "optimizer_updates": 350*config["epochs"]})


if __name__ == "__main__":
    main()
