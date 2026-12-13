"""Only physical GPU 6 from the supplied server snapshot is authorized."""
import os
import subprocess
import time

ALLOWED_INDEX = 6
ALLOWED_BUS = "00000000:3F:00.0"


def inspect():
    rows = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    matches = [list(map(str.strip, line.split(","))) for line in rows.splitlines()
               if line.strip() and line.split(",")[0].strip() == str(ALLOWED_INDEX)]
    if len(matches) != 1:
        raise RuntimeError("Physical GPU 6 is unavailable")
    index, uuid, bus, used, free, util = matches[0]
    if bus.upper() != ALLOWED_BUS.upper():
        raise RuntimeError("GPU 6 PCI bus differs from the user snapshot: " + bus)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader,nounits"], text=True)
    occupied = any(row.split(",")[0].strip() == uuid for row in apps.splitlines() if row.strip())
    idle = not occupied and int(used) <= 256 and int(free) >= 22528 and int(util) == 0
    return {"index": int(index), "uuid": uuid, "pci_bus_id": bus, "used_mib": int(used),
            "free_mib": int(free), "utilization": int(util), "idle": idle}


def require_idle(wait=False):
    while True:
        first = inspect()
        if first["idle"]:
            time.sleep(1)
            second = inspect()
            if second["idle"] and first["uuid"] == second["uuid"]:
                return second
        if not wait:
            raise RuntimeError("GPU 6 is occupied. No GPU fallback is permitted: " + repr(first))
        print("Waiting for physical GPU 6 to become idle.", flush=True)
        time.sleep(30)


def worker_guard():
    gpu = require_idle()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu["uuid"]:
        raise RuntimeError("Use launch.py so only authorized GPU 6 is visible")
    return gpu
