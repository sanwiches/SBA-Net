"""Select a responsive free GPU, then check one real NAMLab batch without updates."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def gpu_rows(text, minimum_free):
    rows = []
    for line in text.splitlines():
        parts = [v.strip() for v in line.split(",")]
        if len(parts) != 3 or not parts[1].startswith("GPU-"):
            continue
        try:
            free = int(parts[2])
        except ValueError:
            continue
        if free >= minimum_free:
            rows.append({"index": parts[0], "uuid": parts[1], "free_mib": free})
    return sorted(rows, key=lambda row: (-row["free_mib"], row["index"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="auto", help="auto or explicit CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--pretrained", help="Existing local VGG16-BN weight; no download")
    ap.add_argument("--min-free-mib", type=int, default=12000)
    ap.add_argument("--worker-run", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker_run:
        from namlab.check_runtime import run_worker
        run_worker(args.worker_run, args.pretrained)
        return
    def git(*tail):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *tail]).decode().strip()
    if ROOT.name != "SBA-Net-NAMLab" or Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise ValueError("Run in the independent SBA-Net-NAMLab clone")
    if git("branch", "--show-current") != "exp/namlab-region-20261204" or git("status", "--porcelain=v1"):
        raise ValueError("Experiment branch must be clean and committed")
    parent = ROOT / "runs"
    if parent.is_symlink():
        raise ValueError("runs must not be a symlink")
    parent.mkdir(exist_ok=True)
    run = parent / ("check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    print("NEW_CHECK_DIRECTORY:", run, flush=True)
    attempts = []
    try:
        requested = args.gpu if args.gpu != "auto" else os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if requested:
            candidates = [{"uuid": requested, "selection": "explicit_or_inherited_visibility"}]
        else:
            inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
            candidates = gpu_rows(inventory.stdout, args.min_free_mib)
            if not candidates:
                raise RuntimeError("No reported GPU has at least " + str(args.min_free_mib) + " MiB free. No model allocated; inspect nvidia-smi or select --gpu explicitly.")
        selected = None
        probe = "import torch;assert torch.cuda.is_available() and torch.cuda.device_count()==1;torch.cuda.set_device(0);x=torch.ones((32,32),device='cuda');y=x@x;torch.cuda.synchronize();assert torch.isfinite(y).all();print(torch.cuda.get_device_name(0))"
        for candidate in candidates:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=candidate["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1")
            print("TESTING_GPU:", candidate["uuid"], flush=True)
            try:
                trial = subprocess.run([sys.executable, "-B", "-c", probe], env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, timeout=45)
                attempts.append({**candidate, "returncode": trial.returncode, "stdout": trial.stdout[-2000:], "stderr": trial.stderr[-4000:]})
                if trial.returncode == 0:
                    selected = env
                    break
            except subprocess.TimeoutExpired:
                attempts.append({**candidate, "error": "CUDA probe timed out"})
        (run / "gpu_selection.json").write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8")
        if selected is None:
            raise RuntimeError("No candidate passed the isolated CUDA matrix check")
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker-run", str(run)]
        if args.pretrained:
            command.extend(["--pretrained", args.pretrained])
        result = subprocess.run(command, env=selected)
        if result.returncode:
            raise RuntimeError("Worker failed; preserve this new check directory: " + str(run))
        package = run / "batch_check_review.zip"
        with zipfile.ZipFile(package, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name in ("resolved.json", "batch_check.json", "git_states.json", "status.json", "gpu_selection.json", "runtime_environment.json", "import_compatibility.json"):
                bundle.write(run / name, name)
        print("RETURN_REVIEW_ZIP:", package, flush=True)
    except Exception as exc:
        path = run / "launcher_failure.json"
        path.write_text(json.dumps({"error": type(exc).__name__ + ": " + str(exc), "training_started": False,
                                   "optimizer_updates": 0, "gpu_attempts": attempts}, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
