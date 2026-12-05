"""Plan or explicitly start paired fresh 80-epoch B1/R1 training."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.result_sync import ResultPublisher
from tools.namlab.check_real_batch import gpu_rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_plan(plan):
    expected = {"groups": ["B1", "R1"], "epochs": 80, "train_images": 1400, "batch_size": 4,
        "steps_per_epoch": 350, "updates_per_group": 28000, "seed": 10, "input_size": 352,
        "scheduler_start_epoch": 20, "scheduler_gamma": .9, "checkpoint_epochs": [20, 40, 60, 80],
        "checkpoint_before_scheduler_step": True, "primary_evaluation_epoch": 80,
        "test_based_checkpoint_selection": False, "resume_supported": False, "smoke_weights_used": False,
        "minimum_free_disk_gib": 5, "minimum_free_gpu_mib": 23000,
        "result_milestones": [20, 40, 60, 80], "automatic_evaluation": False,
        "training_source_branch": "exp/namlab-region-20261204"}
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Formal experiment plan differs from the frozen B1/R1 protocol")


def compare_pair(configs, summaries, epochs, checkpoints, protocol, protocol_sha):
    plan = protocol["plan"]; validate_plan(plan)
    initial = plan["initial_model_state_sha256"]
    for group in plan["groups"]:
        config, summary, rows, saved = configs[group], summaries[group], epochs[group], checkpoints[group]
        if config["group"] != group or summary["group"] != group or config["mode"] != "train":
            raise ValueError("Group identity differs")
        if config["plan"] != plan or config["source_code_commit"] != protocol["code_commit"] or config["pair_protocol_sha256"] != protocol_sha:
            raise ValueError("Training plan/source protocol differs")
        if config["initial_model_state_sha256"] != initial or summary["initial_model_state_sha256"] != initial:
            raise ValueError("Fresh initialization differs")
        if summary["state"] != "completed" or summary["epochs_completed"] != 80 or summary["optimizer_updates"] != 28000 or len(rows) != 80:
            raise ValueError("Both groups must complete exactly 80 epochs / 28000 updates")
        for flag in ("all_epochs_cover_1400_unique_images", "all_losses_and_gradients_finite", "original_git_state_unchanged", "running_source_head_index_unchanged"):
            if summary[flag] is not True:
                raise ValueError("Training invariant failed: " + flag)
        if config["GT_or_test_set_read"] or config["resume"] or config["smoke_weights_used"] or summary["evaluation_performed"]:
            raise ValueError("Unexpected GT/evaluation/resume path")
        if summary["initial_parameter_sha256"] == summary["final_parameter_sha256"]:
            raise ValueError("Learnable parameters did not change")
        if summary["saved_epochs"] != [20, 40, 60, 80] or [s["epoch"] for s in saved] != [20, 40, 60, 80]:
            raise ValueError("Checkpoint retention differs")
        saved_map = {s["epoch"]: s for s in saved}
        if summary["final_checkpoint"] != saved[-1]:
            raise ValueError("Final checkpoint differs from epoch80")
        for epoch, row in enumerate(rows, 1):
            lr_used = 1e-4 * .9 ** max(0, epoch - 20)
            lr_next = 1e-4 * .9 ** max(0, epoch - 19)
            if row["epoch"] != epoch or row["optimizer_updates_total"] != epoch * 350 or row["batches"] != 350 or row["unique_train_images"] != 1400:
                raise ValueError("Incomplete epoch coverage/update count")
            if not math.isclose(row["lr_used"], lr_used, rel_tol=1e-12) or not math.isclose(row["lr_next_epoch"], lr_next, rel_tol=1e-12) or row["scheduler_stepped"] != (epoch >= 20):
                raise ValueError("Original epoch20-to80 LR order differs")
            if not row["all_losses_gradients_finite"] or not math.isfinite(row["total_loss_mean"]) or row["boundary_positive_pixels"] <= 0:
                raise ValueError("Nonfinite epoch or positive boundary branch missing")
            expected_ckpt = saved_map[epoch]["sha256"] if epoch in saved_map else None
            if row["checkpoint_sha256"] != expected_ckpt:
                raise ValueError("Checkpoint-to-epoch hash mapping differs")
            if group == "B1" and row["auxiliary_weighted_mean"] != 0:
                raise ValueError("B1 acquired auxiliary supervision")
    for key in ("seed", "batch_size", "source_code_commit", "visible_devices", "torch", "numpy", "pretrained_sha256", "initial_parameter_sha256", "cudnn_benchmark", "cudnn_deterministic"):
        if configs["B1"][key] != configs["R1"][key]:
            raise ValueError("Pair execution differs: " + key)
    if configs["B1"]["region_weights"] != [0., 0., 0.] or configs["R1"]["region_weights"] != [.1, .15, .25]:
        raise ValueError("Auxiliary weights differ")
    if any(configs[g]["original_scribble_weight"] != 1 for g in plan["groups"]):
        raise ValueError("Original scribble coefficient differs")
    for left, right in zip(epochs["B1"], epochs["R1"]):
        if left["data_stream_sha256"] != right["data_stream_sha256"]:
            raise ValueError("Epoch input order/flip/normalized batch hashes differ")
    return {"state": "train_pair_completed", "epochs_by_group": {g: 80 for g in plan["groups"]},
        "updates_by_group": {g: 28000 for g in plan["groups"]}, "all_80_epoch_data_streams_equal": True,
        "initialization_equal_and_matches_accepted_checks": True, "original_lr_order_preserved": True,
        "final_evaluation_epoch": 80, "evaluation_performed": False,
        "meaning": "Training/protocol completion only; no claim of SOD metric improvement before fixed-epoch evaluation"}


def review_package(pair, failed=False):
    path = pair / ("train_pair_failure.zip" if failed else "train_pair_review.zip")
    selected = ResultPublisher(ROOT, pair, False).selected_files() + ["git_sync.json", "git_sync_history.jsonl"]
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in selected:
            source = pair / name
            if source.is_file() and not source.is_symlink() and source.stat().st_size <= 8 * 1024 ** 2:
                archive.write(source, name)
    return path


def select_gpu(requested, minimum_free):
    inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=20)
    if inventory.returncode:
        raise RuntimeError("GPU inventory failed: " + inventory.stderr[-1000:])
    candidates = gpu_rows(inventory.stdout, minimum_free)
    if requested:
        candidates = [c for c in candidates if str(c["index"]) == requested or c["uuid"] == requested]
    if not candidates:
        raise RuntimeError("No requested GPU has at least 23000 MiB free; do not reduce batch size")
    attempts = []
    probe = "import torch;assert torch.cuda.is_available() and torch.cuda.device_count()==1;x=torch.ones((32,32),device='cuda');y=x@x;torch.cuda.synchronize();assert torch.isfinite(y).all();print(torch.cuda.get_device_name(0))"
    for candidate in candidates:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=candidate["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1")
        print("TESTING_PAIR_GPU:", candidate["uuid"], flush=True)
        try:
            result = subprocess.run([sys.executable, "-B", "-c", probe], env=env, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, universal_newlines=True, timeout=45)
            attempts.append(dict(candidate, returncode=result.returncode, stdout=result.stdout[-2000:], stderr=result.stderr[-4000:]))
            if result.returncode == 0:
                return env, attempts
        except subprocess.TimeoutExpired:
            attempts.append(dict(candidate, error="CUDA probe timed out"))
    raise RuntimeError("No candidate passed isolated CUDA probe: " + json.dumps(attempts))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", action="store_true", help="Start B1 then R1, 80 epochs / 28000 updates each")
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--sync-results", action="store_true", help="Publish compact milestones on a separate results branch")
    ap.add_argument("--publish-only", help="Retry compact result publication for an existing formal pair; no GPU training")
    ap.add_argument("--worker-directory", help=argparse.SUPPRESS)
    ap.add_argument("--worker-group", choices=("B1", "R1"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker_directory:
        from namlab.train import run_group
        run_group(args.worker_directory, args.worker_group)
        return
    if args.publish_only:
        if args.start:
            ap.error("--publish-only cannot start training")
        state = ResultPublisher(ROOT, Path(args.publish_only), True).publish("manual publication retry")
        if not state["push_verified"]:
            raise SystemExit(1)
        return
    plan = json.loads((ROOT / "configs/namlab/train_pair.json").read_text(encoding="utf-8"))
    validate_plan(plan)
    approval = json.loads((ROOT / "provenance/namlab/accepted_smoke_pair.lock.json").read_text(encoding="utf-8"))
    if approval["initial_model_state_sha256"] != plan["initial_model_state_sha256"]:
        raise ValueError("Plan initial hash differs from reviewed smoke")
    print("FROZEN_TRAINING_PLAN:", json.dumps(plan), flush=True)
    if not args.start:
        print("PLAN_ONLY: no GPU allocation, optimizer update or new run. Use --start --sync-results for formal training.", flush=True)
        return
    def git(*tail):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *tail]).decode().strip()
    if ROOT.name != "SBA-Net-NAMLab" or Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Only the independent experiment clone is allowed")
    if git("branch", "--show-current") != plan["training_source_branch"] or git("status", "--porcelain=v1"):
        raise ValueError("The isolated source branch must be clean and committed")
    parent = ROOT / "runs"
    if parent.is_symlink():
        raise ValueError("runs cannot be a symlink")
    parent.mkdir(exist_ok=True)
    if shutil.disk_usage(parent).free < plan["minimum_free_disk_gib"] * 1024 ** 3:
        raise RuntimeError("At least 5 GiB of free disk is required before starting")
    pair = parent / ("train_pair_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    pair.mkdir()
    for group in plan["groups"]:
        (pair / group).mkdir()
    source_paths = list((ROOT / "namlab").glob("*.py")) + list((ROOT / "tools/namlab").glob("*.py"))
    source_paths += list((ROOT / "configs/namlab").glob("*.json")) + list((ROOT / "provenance/namlab").glob("*.json"))
    protocol = {"run_directory": str(pair), "mode": "train", "plan": plan, "groups": plan["groups"],
        "code_commit": git("rev-parse", "HEAD"), "sync_results": args.sync_results,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(source_paths))},
        "accepted_smoke_lock_sha256": sha(ROOT / "provenance/namlab/accepted_smoke_pair.lock.json"),
        "launch_utc": datetime.now(timezone.utc).isoformat(), "automatic_evaluation": False}
    (pair / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    publisher = ResultPublisher(ROOT, pair, args.sync_results)
    print("NEW_TRAIN_PAIR_DIRECTORY:", pair, flush=True)
    try:
        publisher.publish("formal training launch plan")
        requested = args.gpu if args.gpu != "auto" else os.environ.get("CUDA_VISIBLE_DEVICES", "")
        env, attempts = select_gpu(requested, plan["minimum_free_gpu_mib"])
        (pair / "gpu_selection.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")
        for group in plan["groups"]:
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--worker-directory", str(pair / group), "--worker-group", group]
            print("STARTING_FORMAL_GROUP:", group, flush=True)
            result = subprocess.run(command, env=env)
            if result.returncode:
                raise RuntimeError(group + " formal training failed; next condition will not start")
        def read_group(name):
            return {g: json.loads((pair / g / name).read_text(encoding="utf-8")) for g in plan["groups"]}
        epochs = {g: [json.loads(line) for line in (pair / g / "epochs.jsonl").read_text(encoding="utf-8").splitlines()] for g in plan["groups"]}
        summary = compare_pair(read_group("config.json"), read_group("summary.json"), epochs, read_group("checkpoints.json"), protocol, sha(pair / "protocol.json"))
        summary["run_directory"] = str(pair)
        (pair / "pair_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        publisher.publish("paired 80 epoch training completed")
        package = review_package(pair)
        print("FORMAL_PAIR_COMPLETED: B1=80/28000 R1=80/28000 | EVALUATION_PENDING", flush=True)
        print("RETURN_REVIEW_ZIP:", package, flush=True)
        print("RESULT_BRANCH:", publisher.branch, flush=True)
    except Exception as exc:
        (pair / "launcher_failure.json").write_text(json.dumps({"error": type(exc).__name__ + ": " + str(exc),
            "run_directory": str(pair), "resume_supported": False, "outputs_preserved": True}, indent=2) + "\n", encoding="utf-8")
        publisher.publish("formal pair launcher failed")
        print("FORMAL_PAIR_FAILED | RETURN_REVIEW_ZIP:", review_package(pair, True), flush=True)
        raise


if __name__ == "__main__":
    main()
