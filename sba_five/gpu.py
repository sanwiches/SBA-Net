"""Select an idle GPU from the user-authorized physical GPU indices."""
import os
import subprocess
import time

DEFAULT_INDICES = tuple(range(8))


def inspect():
    rows = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader,nounits"], text=True)
    processes = {}
    for row in apps.splitlines():
        if not row.strip():
            continue
        fields = [s.strip() for s in row.split(",")]
        if len(fields) != 2 or not fields[0].startswith("GPU-"):
            raise RuntimeError("Unrecognized compute process record: " + row)
        processes.setdefault(fields[0], []).append(int(fields[1]))
    cards = []
    for row in rows.splitlines():
        if not row.strip():
            continue
        fields = [s.strip() for s in row.split(",")]
        if len(fields) != 6:
            raise RuntimeError("Unrecognized GPU record: " + row)
        index, uuid, bus, used, free, util = fields
        pids = processes.get(uuid, [])
        idle = not pids and int(used) <= 256 and int(free) >= 22528 and int(util) == 0
        cards.append({"index": int(index), "uuid": uuid, "pci_bus_id": bus,
                      "used_mib": int(used), "free_mib": int(free), "utilization": int(util),
                      "compute_pids": pids, "idle": idle})
    if not cards:
        raise RuntimeError("No GPU inventory returned")
    if len({g["uuid"] for g in cards}) != len(cards) or len({g["index"] for g in cards}) != len(cards):
        raise RuntimeError("Duplicate GPU identity returned")
    return sorted(cards, key=lambda g: g["index"])


def require_idle(wait=False, allowed_indices=DEFAULT_INDICES, gpu_uuid=None):
    allowed = tuple(allowed_indices)
    if not allowed or len(set(allowed)) != len(allowed) or any(i not in DEFAULT_INDICES for i in allowed):
        raise ValueError("Select unique physical GPU indices from 0 through 7")
    while True:
        first = {g["index"]: g for g in inspect()}
        candidates = [first[i] for i in allowed if i in first and first[i]["idle"]
                      and (gpu_uuid is None or first[i]["uuid"] == gpu_uuid)]
        if candidates:
            time.sleep(1)
            second = {g["uuid"]: g for g in inspect()}
            for card in candidates:
                current = second.get(card["uuid"])
                if current and current["idle"] and current["index"] == card["index"] and current["pci_bus_id"] == card["pci_bus_id"]:
                    return current
        if not wait:
            raise RuntimeError("No idle GPU in allowed indices {} (requested UUID {}). Inventory: {}".format(
                list(allowed), gpu_uuid, list(first.values())))
        print("Waiting for an idle GPU in physical indices {}.".format(list(allowed)), flush=True)
        time.sleep(30)


def worker_guard():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible.startswith("GPU-") or "," in visible:
        raise RuntimeError("Use launch.py to bind exactly one idle GPU by UUID")
    allowed = tuple(int(s) for s in os.environ.get("SBANET_ALLOWED_GPU_IDS", "0,1,2,3,4,5,6,7").split(","))
    return require_idle(allowed_indices=allowed, gpu_uuid=visible)

