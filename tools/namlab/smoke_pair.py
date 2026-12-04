"""Run exactly three optimizer updates for each paired condition; never 80 epochs."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.namlab.check_real_batch import gpu_rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare_pair(configs, summaries, traces, initial_hash, protocol_hash):
    for group in ("B1", "R1"):
        config, summary, rows = configs[group], summaries[group], traces[group]
        if summary["state"] != "smoke_passed" or summary["optimizer_updates"] != 3 or len(rows) != 3:
            raise ValueError("Incomplete three-step result: " + group)
        if config["initial_model_state_sha256"] != initial_hash or summary["initial_model_state_sha256"] != initial_hash:
            raise ValueError("Paired initialization differs from accepted check")
        if config["pair_protocol_sha256"] != protocol_hash or config["group"] != group:
            raise ValueError("Pair protocol identity differs")
        if summary["formal_training_started"] or summary["checkpoint_saved"] or not summary["parameters_changed"]:
            raise ValueError("Unexpected training/checkpoint/parameter state")
        if summary["positive_boundary_pixels_first_batch"] <= 0 or summary["positive_boundary_loss_first_batch"] <= 0:
            raise ValueError("Positive boundary branch not covered")
        for step, row in enumerate(rows, 1):
            if row["step"] != step or row["optimizer_updates"] != step or not row["gradients_finite"]:
                raise ValueError("Step or gradient record invalid")
            if row["lr"] != 0.0001 or not math.isfinite(row["total_loss"]):
                raise ValueError("Unexpected LR or nonfinite loss")
    for key in ("seed", "batch_size", "code_commit", "visible_devices", "torch"):
        if configs["B1"][key] != configs["R1"][key]:
            raise ValueError("Paired execution environment differs: " + key)
    if configs["B1"]["pretrained_sha256"] != configs["R1"]["pretrained_sha256"]:
        raise ValueError("Pretrained weight mismatch")
    if configs["B1"]["region_weights"] != [0., 0., 0.] or configs["R1"]["region_weights"] != [.1, .15, .25]:
        raise ValueError("Unexpected paired auxiliary weights")
    if configs["B1"]["original_scribble_weight"] != 1 or configs["R1"]["original_scribble_weight"] != 1:
        raise ValueError("Original scribble coefficient changed")
    for left, right in zip(traces["B1"], traces["R1"]):
        for key in ("image_ids", "flipped", "batch_fingerprint"):
            if left[key] != right[key]:
                raise ValueError("Paired inputs or augmentation differ: " + key)
        if left["auxiliary_weighted"] != 0 or right["auxiliary_weighted"] <= 0:
            raise ValueError("Auxiliary path not exercised as declared")
    for key in ("loss", "edge_loss", "loss_ref", "loss_ref_lsc"):
        if not math.isclose(traces["B1"][0]["baseline_losses"][key], traces["R1"][0]["baseline_losses"][key], rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError("First-step original losses differ before any update: " + key)
    return {"state": "smoke_pair_passed", "optimizer_updates_by_group": {"B1": 3, "R1": 3},
            "initial_state_equal_and_matches_accepted_check": True, "all_three_input_batches_and_flips_equal": True,
            "first_step_original_losses_equal_with_tolerance": True, "positive_boundary_branch_covered": True,
            "both_groups_parameters_updated": True, "all_losses_and_gradients_finite": True,
            "formal_80_epoch_training_started": False, "checkpoints_saved": False,
            "meaning": "Short optimizer/paired-protocol acceptance only; not SOD evaluation or evidence of NAMLab improvement"}


def review_package(pair, failed=False):
    path = pair / ("smoke_pair_failure.zip" if failed else "smoke_pair_review.zip")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("protocol.json", "gpu_selection.json", "pair_summary.json", "launcher_failure.json"):
            if (pair / name).is_file():
                archive.write(pair / name, name)
        for group in ("B1", "R1"):
            for name in ("config.json", "summary.json", "steps.jsonl", "status.json", "git_states.json", "failure.json"):
                file = pair / group / name
                if file.is_file():
                    archive.write(file, group + "/" + name)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--min-free-mib", type=int, default=23000)
    ap.add_argument("--worker-directory", help=argparse.SUPPRESS)
    ap.add_argument("--worker-group", choices=("B1", "R1"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker_directory:
        from namlab.smoke import run_smoke_worker
        run_smoke_worker(args.worker_directory, args.worker_group)
        return
    def git(*tail):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *tail]).decode().strip()
    if ROOT.name != "SBA-Net-NAMLab" or Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Only the independent experiment clone is allowed")
    if git("branch", "--show-current") != "exp/namlab-region-20261204" or git("status", "--porcelain=v1"):
        raise ValueError("The isolated experiment branch must be clean and committed")
    parent = ROOT / "runs"
    if parent.is_symlink():
        raise ValueError("runs cannot be a symlink")
    parent.mkdir(exist_ok=True)
    pair = parent / ("smoke_pair_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    pair.mkdir(exist_ok=False)
    for group in ("B1", "R1"):
        (pair / group).mkdir()
    source_paths = list((ROOT / "namlab").glob("*.py")) + list((ROOT / "tools/namlab").glob("*.py"))
    source_paths += [ROOT / "configs/namlab/baseline.json", ROOT / "configs/namlab/region_additive.json"]
    source_paths += list((ROOT / "provenance/namlab").glob("*.json"))
    approval = json.loads((ROOT / "provenance/namlab/accepted_batch_check.lock.json").read_text(encoding="utf-8"))
    protocol = {"run_directory": str(pair), "mode": "smoke", "groups": ["B1", "R1"], "steps_per_group": 3,
                "batch_size": 4, "seed": 10, "code_commit": git("rev-parse", "HEAD"),
                "accepted_initial_model_state_sha256": approval["initial_model_state_sha256"],
                "source_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(source_paths))},
                "formal_training_started": False, "full_training_entry_available": False}
    (pair / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print("NEW_SMOKE_PAIR_DIRECTORY:", pair, flush=True)
    attempts = []
    try:
        requested = args.gpu if args.gpu != "auto" else os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if requested:
            candidates = [{"uuid": requested}]
        else:
            inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
            candidates = gpu_rows(inventory.stdout, args.min_free_mib)
            if not candidates:
                raise RuntimeError("No reported GPU has at least " + str(args.min_free_mib) + " MiB free for paired smoke")
        env = None
        probe = "import torch;assert torch.cuda.is_available() and torch.cuda.device_count()==1;x=torch.ones((32,32),device='cuda');y=x@x;torch.cuda.synchronize();assert torch.isfinite(y).all();print(torch.cuda.get_device_name(0))"
        for candidate in candidates:
            candidate_env = dict(os.environ, CUDA_VISIBLE_DEVICES=candidate["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1")
            print("TESTING_PAIR_GPU:", candidate["uuid"], flush=True)
            try:
                result = subprocess.run([sys.executable, "-B", "-c", probe], env=candidate_env,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=45)
                attempts.append({**candidate, "returncode": result.returncode, "stdout": result.stdout[-2000:], "stderr": result.stderr[-4000:]})
                if result.returncode == 0:
                    env = candidate_env; break
            except subprocess.TimeoutExpired:
                attempts.append({**candidate, "error": "CUDA probe timed out"})
        (pair / "gpu_selection.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")
        if env is None:
            raise RuntimeError("No candidate passed the isolated CUDA probe")
        for group in ("B1", "R1"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-directory", str(pair / group), "--worker-group", group]
            result = subprocess.run(command, env=env)
            if result.returncode:
                raise RuntimeError(group + " smoke failed; stop without starting the next condition")
        configs = {g: json.loads((pair / g / "config.json").read_text(encoding="utf-8")) for g in ("B1", "R1")}
        summaries = {g: json.loads((pair / g / "summary.json").read_text(encoding="utf-8")) for g in ("B1", "R1")}
        traces = {g: [json.loads(line) for line in (pair / g / "steps.jsonl").read_text(encoding="utf-8").splitlines()] for g in ("B1", "R1")}
        summary = compare_pair(configs, summaries, traces, approval["initial_model_state_sha256"], sha(pair / "protocol.json"))
        summary["run_directory"] = str(pair)
        (pair / "pair_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        package = review_package(pair)
        print("PAIRED_THREE_STEP_SMOKE: PASS", flush=True)
        print("FORMAL_80_EPOCH_TRAINING_STARTED: NO", flush=True)
        print("RETURN_REVIEW_ZIP:", package, flush=True)
    except Exception as exc:
        (pair / "launcher_failure.json").write_text(json.dumps({"error": type(exc).__name__ + ": " + str(exc),
                    "formal_training_started": False, "gpu_attempts": attempts}, indent=2) + "\n", encoding="utf-8")
        print("PAIRED_THREE_STEP_SMOKE: FAILED", "RETURN_REVIEW_ZIP:", review_package(pair, failed=True), flush=True)
        raise


if __name__ == "__main__":
    main()
