"""Run experiments serially with idle GPU selection or explicit GPU 7 sharing."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from prepare import MODELS
from gpu import DEFAULT_INDICES, require_idle

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--suite", default=str(HERE/"runs/suite_seed10"))
    p.add_argument("--config", default=str(HERE/"experiment.json"))
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--gpus", nargs="+", type=int, choices=DEFAULT_INDICES,
                   help="Allowed physical GPU indices, in preference order (default: 0 through 7)")
    p.add_argument("--share-gpu7", action="store_true",
                   help="Allow sharing physical GPU 7 with >=20 GiB free and <=5%% utilization; cap PyTorch allocator at 19 GiB")
    p.add_argument("--wait", action="store_true", help="Wait until an allowed GPU becomes idle")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.share_gpu7:
        if args.gpus not in (None, [7]):
            p.error("--share-gpu7 permits only --gpus 7")
        args.gpus = [7]
    elif args.gpus is None:
        args.gpus = list(DEFAULT_INDICES)
    if len(set(args.gpus)) != len(args.gpus):
        p.error("--gpus must contain unique indices")
    if os.name != "posix":
        p.error("GPU queue targets the Ubuntu server")
    import fcntl
    suite = Path(args.suite).resolve()
    suite.mkdir(parents=True, exist_ok=True)
    # Retain the lock path to serialize with older deployed launchers too.
    with open("/tmp/sbanet-five-gpu6.lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another SBA five-backbone queue is already running")
        for name in args.models:
            out = suite/name
            done = out/"complete.json"
            if done.exists() and not args.check_only:
                if not args.resume:
                    sys.exit("Completed run exists. Use --resume to skip it: " + str(out))
                from runtime import digest
                saved = json.loads(done.read_text())
                old = json.loads((out/"resolved.json").read_text())
                if old["config"] != json.loads(Path(args.config).read_text()) or old["model"] != name:
                    sys.exit("Completed run configuration differs: " + str(out))
                if saved["checkpoint_sha256"] != digest(out/"80-ckpt.pth"):
                    sys.exit("Completed checkpoint differs: " + str(out))
                subprocess.run([sys.executable, str(HERE/"score.py"), str(out)], check=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
                print("Completed, skipping:", name, flush=True)
                continue
            gpu = require_idle(wait=args.wait, allowed_indices=args.gpus, share_gpu7=args.share_gpu7)
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu["uuid"],
                       SBANET_ALLOWED_GPU_IDS=",".join(str(i) for i in args.gpus),
                       SBANET_SHARE_GPU7="1" if args.share_gpu7 else "0",
                       PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
            cmd = [sys.executable, "-u", str(HERE/"runtime.py"), "--model", name,
                   "--output", str(out), "--config", str(Path(args.config).resolve())]
            if args.check_only:
                cmd.append("--check-only")
            if args.resume:
                cmd.append("--resume")
            out.mkdir(parents=True, exist_ok=True)
            with (out/"launches.jsonl").open("a") as stream:
                stream.write(json.dumps({"command": cmd, "gpu": gpu})+"\n")
            with (out/("check.log" if args.check_only else "train.log")).open("a") as log:
                print("Starting", name, "on physical GPU", gpu["index"], gpu["uuid"], "log", log.name, flush=True)
                result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print("\n".join(Path(log.name).read_text(errors="replace").splitlines()[-30:]), flush=True)
                sys.exit("{} failed ({}). Inspect {}".format(name, result.returncode, log.name))
            if args.check_only:
                report = json.loads((out/"check.json").read_text())
                print("CHECK PASSED", name, json.dumps(report["check"]), flush=True)
            if not args.check_only:
                score_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
                subprocess.run([sys.executable, str(HERE/"score.py"), str(out)],
                               env=score_env, check=True)
        print("Requested experiment queue completed.", flush=True)


if __name__ == "__main__":
    main()
