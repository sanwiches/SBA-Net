"""Real one-batch integration check. No Trainer constructor/run or optimizer step."""
from collections import deque
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import traceback
import types
import numpy as np
import torch

from namlab.compat import load_cached_state, prepare_tensorboard_import
from namlab.data import numpy_states_equal, region_dataset
from namlab.losses import auxiliary_loss, baseline_loss_function
from tools.namlab.audit_server_state import snapshot

ROOT = Path(__file__).resolve().parents[1]
UNUSED = {"edge_lager", "rcab_feat", "sal_conv", "edge_conv", "rcab_sal_edge", "fuse_semantic_boundary", "fused_edge_sal"}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def source_guard():
    lock = json.loads((ROOT / "provenance/namlab/baseline.lock.json").read_text(encoding="utf-8"))
    for row in lock["sources"]:
        if file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Original baseline source changed: " + row["path"])
    return lock


def preparation_metadata():
    lock = json.loads((ROOT / "provenance/namlab/preparation_20261204.lock.json").read_text(encoding="utf-8"))
    raw = {}
    for name, row in lock["metadata"].items():
        path = ROOT / row["path"]
        if file_hash(path) != row["sha256"]:
            raise ValueError("Reviewed metadata changed: " + name)
        raw[name] = json.loads(path.read_text(encoding="utf-8"))
    config = raw["config.json"]
    if config["input_lock_sha256"] != file_hash(ROOT / "provenance/namlab/server_inputs_20261204.lock.json"):
        raise ValueError("Input lock differs from reviewed preparation")
    records = {r["image_id"]: r for r in raw["per_image.json"]}
    if len(records) != 1400 or raw["summary.json"]["state"] != "completed":
        raise ValueError("Reviewed preparation is incomplete")
    prep = Path(lock["server_run"])
    if prep.parent != ROOT / "runs" or not prep.is_dir() or prep.is_symlink():
        raise ValueError("Reviewed server preparation run is absent or relocated")
    for name in ("config.json", "summary.json", "per_image.json"):
        if file_hash(prep / name) != lock["metadata"][name]["sha256"]:
            raise ValueError("Server preparation metadata changed: " + name)
    return lock, raw, records, prep


def validate_input_files(spec, records, prep):
    paths = [(Path(spec["train_manifest"]["path"]), spec["train_manifest"]["sha256"]),
             (Path(spec["mean_std"]["path"]), spec["mean_std"]["sha256"])]
    for row in spec["inputs"] + [spec["boundary_bank"]]:
        directory = Path(row["path"])
        suffix = ".jpg" if row.get("kind") == "image" else ".png"
        present = {p.name for p in directory.iterdir() if p.suffix.lower() == suffix}
        if present != set(row["per_file_sha256"]):
            raise ValueError("Input file set changed: " + str(directory))
        paths.extend((directory / name, digest) for name, digest in row["per_file_sha256"].items())
    cache = prep / "targets"
    if {p.stem for p in cache.glob("*.npz")} != set(records):
        raise ValueError("Prepared cache ID set changed")
    paths.extend((cache / (sid + ".npz"), r["cache_sha256"]) for sid, r in records.items())
    for i, (path, expected) in enumerate(paths, 1):
        if not path.is_file() or path.is_symlink() or file_hash(path) != expected:
            raise ValueError("Frozen input/cache changed: " + str(path))
        if i % 500 == 0 or i == len(paths):
            print("INPUT_HASH_CHECK:", i, "/", len(paths), flush=True)
    return len(paths)


def cached_vgg(explicit):
    filename = "vgg16_bn-6c64b313.pth"
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path
    direct = [Path(torch.hub.get_dir()) / "checkpoints" / filename,
              Path.home() / ".cache/torch/hub/checkpoints" / filename]
    for path in direct:
        if path.is_file():
            return path.resolve()
    queue = deque()
    for project in (ROOT, ROOT.parent / "SBA-Net", ROOT.parent / "GeleNet"):
        for child in ("resources", "pretrained", "weights", "torch_cache", "torch_home", ".cache", "cache"):
            queue.append((project / child, 0))
    seen, matches = set(), []
    while queue and len(seen) < 1000:
        folder, depth = queue.popleft()
        if not folder.is_dir() or folder.is_symlink() or folder in seen:
            continue
        seen.add(folder)
        path = folder / filename
        if path.is_file():
            matches.append(path.resolve())
        if depth < 5:
            for p in folder.iterdir():
                if p.is_dir() and p.name not in {"datasets", "experiments", "envs", ".git", "runs", "targets"}:
                    queue.append((p, depth + 1))
    matches = sorted(set(matches))
    if not matches:
        raise FileNotFoundError("Existing VGG16-BN weight not found; no download attempted. Use --pretrained /absolute/path/" + filename)
    if len(matches) > 1 and len({file_hash(p) for p in matches}) != 1:
        raise ValueError("Multiple differing VGG caches found; select one with --pretrained: " + str(matches))
    return matches[0]


def validate_vgg_feature_state(expected, state):
    missing_counters = []
    for name, tensor in expected.items():
        # The original _vgg keeps default BN counters when old official files omit them.
        if name.endswith(".num_batches_tracked") and name not in state:
            missing_counters.append(name)
            continue
        value = state.get(name)
        if not isinstance(value, torch.Tensor) or value.shape != tensor.shape or not torch.isfinite(value).all():
            raise ValueError("Incomplete or invalid VGG feature weights: " + name)
    return missing_counters


def model_with_local_weights(path):
    compatibility = "existing torchvision.models.utils"
    try:
        importlib.import_module("torchvision.models.utils")
    except ModuleNotFoundError as exc:
        if exc.name != "torchvision.models.utils":
            raise
        compatibility = "process-only torchvision.models.utils alias to torch.hub"
        shim = types.ModuleType("torchvision.models.utils")
        shim.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules["torchvision.models.utils"] = shim
    vgg = importlib.import_module("model.backbone.VGG")
    state, load_policy = load_cached_state(path, torch.load)
    with torch.random.fork_rng(devices=[]):
        probe = vgg.VGG(vgg.make_layers(vgg.cfgs["D"], batch_norm=True), init_weights=False)
    missing_counters = validate_vgg_feature_state(probe.state_dict(), state)
    del probe
    original = vgg.load_state_dict_from_url
    calls = []
    def local_only(url, *args, **kwargs):
        if url != vgg.model_urls["vgg16_bn"]:
            raise ValueError("Unexpected model weight URL")
        calls.append(url)
        return state
    vgg.load_state_dict_from_url = local_only
    try:
        model = importlib.import_module("model.networks.SSBANet").SSBANet_Vgg16()
    finally:
        vgg.load_state_dict_from_url = original
    if len(calls) != 1:
        raise ValueError("Expected exactly one local VGG load")
    del state
    gc.collect()
    return model.cuda(), {"torchvision_import": compatibility, "legacy_BN_counters_kept_at_original_default": missing_counters, "torch_load": load_policy}


def tensor_fingerprint(items):
    h = hashlib.sha256()
    for name, value in items:
        array = value.detach().cpu().contiguous().numpy()
        h.update(name.encode()); h.update(str(array.dtype).encode()); h.update(str(array.shape).encode()); h.update(array.tobytes())
    return h.hexdigest()


def original_reference(module, model, batch, context, optimizer):
    """Invoke the authoritative original private method, intercepting backward/step."""
    class CaptureScaler:
        def __init__(self):
            self.loss = None; self.intercepted = 0
        def scale(self, loss):
            self.loss = loss
            return self
        def backward(self):
            pass
        def step(self, opt):
            if opt is not optimizer:
                raise AssertionError("Unexpected optimizer")
            self.intercepted += 1
        def update(self):
            pass
    capture, outputs = CaptureScaler(), []
    hook = model.register_forward_hook(lambda mod, inputs, result: outputs.append(result))
    face = module.Trainer.__new__(module.Trainer)
    face.__dict__.update(context.__dict__)
    face.model = model; face.optimizer = optimizer; face.train_loader = [batch]
    face.current_epoch = 1; face.train_dt_size = 1
    old_scaler = module.scaler
    module.scaler = capture
    try:
        face._Trainer__train()
    finally:
        module.scaler = old_scaler
        hook.remove()
    if capture.intercepted != 1 or len(outputs) != 1 or capture.loss is None:
        raise AssertionError("Original method did not execute exactly one reference forward")
    return capture.loss, outputs[0]


def dataset_checks(dataset, base_dataset, ids):
    saved = np.random.get_state()
    outcomes = []
    try:
        for sid in ids:
            index = next(i for i, p in enumerate(dataset.im_list) if Path(p).stem == sid)
            for flip_seed in (0, 1):
                np.random.seed(flip_seed)
                state = np.random.get_state()
                expected = base_dataset[index]
                expected_state = np.random.get_state()
                np.random.set_state(state)
                actual = dataset[index]
                if not all(torch.equal(a, b) for a, b in zip(expected, actual["baseline"])):
                    raise AssertionError("Original five outputs changed: " + sid)
                if not numpy_states_equal(expected_state, np.random.get_state()):
                    raise AssertionError("Region loading changed random stream")
                expected_flip = bool(np.random.RandomState(flip_seed).randint(2))
                if actual["flipped"] != expected_flip:
                    raise AssertionError("Flip mismatch")
                outcomes.append({"image_id": sid, "flipped": actual["flipped"],
                                 "aux_valid_pixels": [int(t.sum()) for t in actual["region_masks"]],
                                 "original_valid_pixels": int(actual["baseline"][1].sum())})
    finally:
        np.random.set_state(saved)
    return outcomes


def run_worker(run_dir, pretrained=None):
    run = Path(run_dir).resolve()
    if run.parent != ROOT / "runs" or run.is_symlink():
        raise ValueError("Worker output must be a new independent project run")
    status_path = run / "status.json"
    status = {"state": "running", "mode": "check", "training_started": False, "optimizer_updates": 0, "run_directory": str(run)}
    write_json(status_path, status)
    spec = json.loads((ROOT / "provenance/namlab/server_inputs_20261204.lock.json").read_text(encoding="utf-8"))
    original = Path(spec["dataset_root"]).parents[3]
    before_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
    optimizer = None
    try:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Worker requires exactly one tested visible CUDA device")
        torch.cuda.set_device(0)
        write_json(run / "runtime_environment.json", {"python": sys.version, "executable": sys.executable,
            "torch": str(torch.__version__), "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0),
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "training_started": False})
        base_lock = source_guard()
        recipe_path = ROOT / "configs/namlab/region_additive.json"
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        expected_recipe = {"group": "R1", "batch_size": 4, "input_size": 352, "seed": 10,
                           "region_weights": [0.10, 0.15, 0.25], "original_scribble_weight": 1.0,
                           "edge_weight": 1.0, "smooth_weight": 0.3, "lsc_weight": 1.0, "train_count": 1400}
        if any(recipe.get(k) != v for k, v in expected_recipe.items()):
            raise ValueError("Frozen R1 recipe no longer matches this check")
        prep_lock, metadata, records, prep = preparation_metadata()
        verified_count = validate_input_files(spec, records, prep)
        from config.config import cfg
        cfg.DATASET.TRAIN_SET = str(Path(spec["dataset_root"]) / "train")
        cfg.DATASET.MEAN_STD = spec["mean_std"]["path"]
        cfg.TRAIN.BATCH_SIZE = 4; cfg.TRAIN.TRAIN_IMG_SIZE = 352
        cfg.LOG.SAVE_DIR = str(run / "logs"); cfg.CKPT.SAVE_DIR = str(run / "checkpoints")
        os.environ["SBANET_BOUNDARY_DIR"] = spec["boundary_bank"]["path"]
        if cfg.TRAIN.LR_SCHEDULE.lower() != "exponential" or cfg.DATALOADER.NUM_WORKERS != 0:
            raise ValueError("Unexpected baseline schedule/worker policy")
        tensorboard_compatibility = prepare_tensorboard_import()
        write_json(run / "import_compatibility.json", tensorboard_compatibility)
        trainer_module = importlib.import_module("core.train.trainer_SSBANet")
        loss_module = importlib.import_module("model.loss_function.train_loss")
        loader_module = importlib.import_module("core.data.data_loader_fetch4")
        weight_path = cached_vgg(pretrained)
        weight_hash = file_hash(weight_path)
        random.seed(10); np.random.seed(10); torch.manual_seed(10); torch.cuda.manual_seed_all(10)
        model, compatibility = model_with_local_weights(weight_path)
        compatibility["tensorboard_distutils"] = tensorboard_compatibility
        initial_state_hash = tensor_fingerprint(model.state_dict().items())
        parameters_before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        buffers_before = {name: p.detach().cpu().clone() for name, p in model.named_buffers()}
        dataset = region_dataset(loader_module.MyDataSet, cfg.DATASET.TRAIN_SET, prep / "targets", records, p=cfg.TRAIN.DEFAULT_AUG_P)
        base_dataset = loader_module.MyDataSet(cfg.DATASET.TRAIN_SET, p=cfg.TRAIN.DEFAULT_AUG_P)
        edge_checks = dataset_checks(dataset, base_dataset, ["0046", "0467", "0736", "1034"])
        for row in edge_checks:
            if row["image_id"] in ("0467", "0736") and any(row["aux_valid_pixels"]):
                raise AssertionError("Empty-scribble image acquired auxiliary labels")
        generator = torch.Generator().manual_seed(10)
        loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0,
                                              drop_last=True, pin_memory=True, generator=generator)
        batch = next(iter(loader))
        baseline = tuple(t.cuda().float() for t in batch["baseline"])
        targets, masks = batch["region_targets"].cuda(), batch["region_masks"].cuda()
        if tuple(baseline[0].shape) != (4, 3, 352, 352):
            raise AssertionError("Expected real batch size 4 at 352")
        if baseline[1].sum() == 0 or masks.sum() == 0:
            raise AssertionError("Selected batch does not exercise both supervision paths")
        context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss().cuda(),
            smooth_loss=loss_module.smoothness_loss(size_average=True), loss_lsc=loss_module.LocalSaliencyCoherence().cuda(),
            loss_lsc_kernels_desc_defaults=[{"weight": 1, "xy": 6, "rgb": 0.1}], loss_lsc_radius=5)
        optimizer = trainer_module.parser_optimizer(cfg, model)
        real_step = optimizer.step
        optimizer_calls = {"actual": 0}
        def forbidden_step(*args, **kwargs):
            optimizer_calls["actual"] += 1
            raise AssertionError("Optimizer updates are forbidden in this entry")
        optimizer.step = forbidden_step
        resolved = {"run_directory": str(run), "run_id": run.name, "code_commit": before_git["new_project"]["head"]["value"],
                    "recipe_path": "configs/namlab/region_additive.json", "recipe_sha256": file_hash(recipe_path),
                    "preparation_run": str(prep), "preparation_metadata_lock": file_hash(ROOT / "provenance/namlab/preparation_20261204.lock.json"),
                    "verified_input_and_cache_files": verified_count, "initial_model_state_sha256": initial_state_hash,
                    "pretrained_path": str(weight_path), "pretrained_sha256": weight_hash, "weight_downloaded": False,
                    "compatibility": compatibility, "batch_size": 4, "seed": 10,
                    "region_weights": [0.10, 0.15, 0.25], "original_scribble_weight": 1.0,
                    "torch": str(torch.__version__), "numpy": np.__version__, "python": sys.version,
                    "gpu": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "loader_policy": "explicit same seed10 generator for new paired B1/R1; historical B0 RNG trajectory not reproduced",
                    "batch_IDs": batch["image_id"], "batch_flipped": batch["flipped"].tolist(), "mode": "check"}
        write_json(run / "resolved.json", resolved)
        print("REAL_BATCH_IDS:", batch["image_id"], flush=True)
        torch.cuda.reset_peak_memory_stats(0)
        reference, (edge_logits, sal_logits) = original_reference(trainer_module, model, baseline, context, optimizer)
        original_sha = next(r["sha256"] for r in base_lock["sources"] if r["path"] == "core/train/trainer_SSBANet.py")
        calculate = baseline_loss_function(ROOT / "core/train/trainer_SSBANet.py", original_sha)
        parts = calculate(context, baseline[0], baseline[1], baseline[2], baseline[3].squeeze(1), baseline[4], edge_logits, sal_logits)
        zero_aux, _ = auxiliary_loss(sal_logits, targets, masks, (0., 0., 0.))
        torch.testing.assert_close(parts["loss"] + zero_aux, reference, rtol=0, atol=0)
        expected_grads = torch.autograd.grad(reference, (edge_logits, sal_logits), retain_graph=True)
        zero_grads = torch.autograd.grad(parts["loss"] + zero_aux, (edge_logits, sal_logits), retain_graph=True)
        for expected, actual in zip(expected_grads, zero_grads):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        auxiliary, terms = auxiliary_loss(sal_logits, targets, masks)
        auxiliary_gradient = torch.autograd.grad(auxiliary, sal_logits, retain_graph=True)[0]
        if not torch.isfinite(auxiliary_gradient).all() or auxiliary_gradient.abs().sum() <= 0:
            raise AssertionError("Auxiliary loss does not supply a finite nonzero saliency gradient")
        total = parts["loss"] + auxiliary
        if not all(torch.isfinite(value).all() for value in list(parts.values()) + terms + [total]):
            raise AssertionError("Nonfinite real-data loss")
        scaler = torch.cuda.amp.GradScaler()
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        missing, bad = [], []
        for name, p in model.named_parameters():
            if not torch.equal(parameters_before[name], p.detach().cpu()):
                raise AssertionError("Learnable parameter changed: " + name)
            if p.requires_grad and p.grad is None and name.split(".")[0] not in UNUSED:
                missing.append(name)
            if p.grad is not None and not torch.isfinite(p.grad).all():
                bad.append(name)
        if missing or bad:
            raise AssertionError({"missing_gradients": missing, "nonfinite_gradients": bad})
        groups = ("encoder1", "encoder2", "encoder4", "encoder8", "encoder16", "BEM", "DA0", "DA1", "fc_boundary_out", "final_sal_seg")
        group_norms = {group: sum(float(p.grad.abs().sum()) for name, p in model.named_parameters()
                                  if name.startswith(group + ".") and p.grad is not None) for group in groups}
        if any(value <= 0 for value in group_norms.values()):
            raise AssertionError("No gradient reached an active branch")
        if optimizer_calls["actual"] or optimizer.state:
            raise AssertionError("Optimizer state or step count changed")
        optimizer.step = real_step
        if file_hash(weight_path) != weight_hash:
            raise AssertionError("Local pretrained file changed")
        source_guard()
        after_git = {"original": snapshot(original), "GeleNet": snapshot(original.parent / "GeleNet"), "new_project": snapshot(ROOT)}
        if before_git != after_git:
            raise AssertionError("Git state changed during batch check")
        result = {"state": "passed", "mode": "check", "training_started": False, "optimizer_updates": 0,
                  "learnable_parameters_unchanged": True, "original_loss_value_equal": True,
                  "original_logit_gradients_equal": True, "original_reference_step_intercepted": 1,
                  "original_Trainer_constructor_or_run_called": False,
                  "original_git_state_unchanged": True, "batch_IDs": batch["image_id"],
                  "baseline_losses": {k: float(v.detach()) for k, v in parts.items()},
                  "auxiliary_raw_BCE": [float(t.detach()) for t in terms], "auxiliary_weighted": float(auxiliary.detach()),
                  "total_loss": float(total.detach()), "aux_valid_pixels_by_slot": masks.sum(dim=(0, 2, 3)).tolist(),
                  "active_branch_gradient_L1": group_norms, "edge_case_and_flip_checks": edge_checks,
                  "batchnorm_buffers_changed_in_disposable_process": [name for name, p in model.named_buffers() if not torch.equal(p.detach().cpu(), buffers_before[name])],
                  "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(0) / 1024 ** 2}
        write_json(run / "batch_check.json", result)
        write_json(run / "git_states.json", {"before": before_git, "after": after_git})
        status.update(state="passed")
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print("BASELINE_VALUE_AND_LOGIT_GRADIENTS: PASS", flush=True)
        print("REGION_AUXILIARY_GRADIENT: PASS", flush=True)
        print("OPTIMIZER_UPDATES: 0 | LEARNABLE_PARAMETERS_UNCHANGED: PASS", flush=True)
        print("REAL_NAMLAB_BATCH_CHECK: PASS", flush=True)
        print("TRAINING_STARTED: NO", flush=True)
        print("RETURN_DIRECTORY:", run, flush=True)
    except Exception as exc:
        status.update(state="failed", error=type(exc).__name__ + ": " + str(exc))
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        write_json(run / "failure.json", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                    "original_git_state_unchanged": snapshot(original) == before_git["original"], "training_started": False})
        print("REAL_NAMLAB_BATCH_CHECK: FAILED", str(exc), "REPORT:", run, flush=True)
        raise
