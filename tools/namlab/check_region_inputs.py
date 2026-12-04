"""CPU-only input/region audit and optional offline auxiliary-target preparation.

Only a new project runs/ directory is written. No model/config import, optimizer,
CAM generation, dense GT or NAMLab binary execution is involved.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from namlab.region_targets import decode_scribble, normalize_regions, propagate, quartile_levels
from audit_server_state import snapshot
import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git_value(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *args]).decode().strip()


def verify_original_sources():
    locked = read_json(ROOT / "provenance/namlab/baseline.lock.json")
    for row in locked["sources"]:
        require(digest((ROOT / row["path"]).read_bytes()) == row["sha256"], "Baseline source changed: " + row["path"])
    return len(locked["sources"])


def fresh_output(root, name=None):
    root = Path(root).resolve()
    parent = root / "runs"
    require(not parent.is_symlink(), "runs must not be a symlink")
    parent.mkdir(exist_ok=True)
    name = name or "preflight_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    require(name not in (".", "..") and Path(name).name == name and "/" not in name and "\\" not in name,
            "Output must be one fresh run directory name")
    out = parent / name
    out.mkdir(exist_ok=False)
    return out


def index_files(folder, suffix):
    require(folder.is_dir(), "Missing input directory: " + str(folder))
    result = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() == suffix:
            require(p.is_file() and not p.is_symlink(), "Expected an ordinary file: " + str(p))
            require(p.stem not in result, "Duplicate input ID: " + p.stem)
            result[p.stem] = p
    return result


def hierarchy_cells(segs, native):
    require(isinstance(segs, np.ndarray) and segs.dtype == object and segs.ndim == 2 and 1 in segs.shape,
            "Expected segs to be a 1xL or Lx1 MATLAB cell vector")
    cells = segs.ravel()
    require(len(cells) > 0, "Empty segs hierarchy")
    for item in cells:
        require(isinstance(item, np.ndarray) and item.shape == tuple(native) and item.dtype.kind in "iuf",
                "Every segs cell must be a numeric native HxW matrix")
    return cells


def decode_bytes(cv2, data, label):
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(decoded is not None, "Cannot decode " + label)
    return decoded


def resize_auxiliary(cv2, targets, masks, original_valid, size):
    original = cv2.resize(original_valid, (size, size), interpolation=cv2.INTER_NEAREST)
    ys = np.stack([cv2.resize(y, (size, size), interpolation=cv2.INTER_NEAREST) for y in targets])
    ms = np.stack([cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) for m in masks])
    require(not np.any(ms * original[None]), "Auxiliary masks overlap original scribbles after resize")
    return ys.astype(np.uint8), ms.astype(np.uint8)


def locked_bytes(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, "Input changed since received audit: " + str(path))
    return data


def make_panel(cv2, out, sid, image, target, valid, ys, ms, size):
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    target = cv2.resize(target, (size, size), interpolation=cv2.INTER_NEAREST)
    valid = cv2.resize(valid, (size, size), interpolation=cv2.INTER_NEAREST)
    panels = [image.copy()]
    for y, m in [(target, valid)] + list(zip(ys, ms)):
        color = image.copy()
        color[(m == 1) & (y == 1)] = (0, 0, 255)
        color[(m == 1) & (y == 0)] = (0, 255, 0)
        shown = cv2.addWeighted(image, 0.5, color, 0.5, 0)
        # Repaint observed scribbles so their preservation is visible on all maps.
        shown[(valid == 1) & (target == 1)] = (0, 0, 255)
        shown[(valid == 1) & (target == 0)] = (0, 255, 0)
        panels.append(shown)
    canvas = np.full((size + 44, 5 * size, 3), 245, dtype=np.uint8)
    for k, (panel, title) in enumerate(zip(panels, ("RGB", "Observed scribble", "Coarse expansion", "Middle expansion", "Fine expansion"))):
        canvas[44:, k * size:(k + 1) * size] = panel
        cv2.putText(canvas, sid + " " + title, (k * size + 5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    require(ok, "Panel encoding failed")
    path = out / "visuals" / (sid + ".jpg")
    path.write_bytes(encoded.tobytes())
    return {"image_id": sid, "path": "visuals/" + sid + ".jpg", "sha256": digest(path.read_bytes()),
            "legend": "FG red, BG green, unknown unpainted; original scribbles repainted; no dense GT"}


def execute(args):
    require(ROOT.name == "SBA-Net-NAMLab", "Run only inside the independent SBA-Net-NAMLab clone")
    require(Path(git_value("rev-parse", "--show-toplevel")).resolve() == ROOT, "Unexpected Git root")
    require(git_value("branch", "--show-current") == "exp/namlab-region-20261204", "Unexpected experiment branch")
    require(not git_value("status", "--porcelain=v1", "--untracked-files=all"), "Commit source changes before this check")
    baseline_count = verify_original_sources()
    lock_path = ROOT / "provenance/namlab/server_inputs_20261204.lock.json"
    lock = read_json(lock_path)
    out = fresh_output(ROOT, args.run_name)
    status_path = out / "status.json"
    status = {"state": "running", "training_started": False, "optimizer_updates": 0}
    write_json(status_path, status)
    print("PREFLIGHT_OUTPUT:", out, flush=True)
    dataset = Path(lock["dataset_root"])
    original = dataset.parents[3]
    gele = original.parent / "GeleNet"
    before = {"original_SBA-Net": snapshot(original), "GeleNet": snapshot(gele), "new_project": snapshot(ROOT)}
    started = time.monotonic()
    records, panels = [], []
    current_id = None
    try:
        import cv2
        import scipy
        from scipy.io import loadmat
        environment = {"python": sys.version, "executable": sys.executable, "numpy": np.__version__,
                       "opencv": cv2.__version__, "scipy": scipy.__version__}
        write_json(out / "config.json", {"code_commit": git_value("rev-parse", "HEAD"), "baseline_commit": lock["baseline_commit"],
                   "input_lock_sha256": digest(lock_path.read_bytes()), "input_lock_source_report_sha256": lock["source_report_sha256"],
                   "dataset_root": str(dataset), "region_directory": lock["region_candidate"]["path"],
                   "prepare_targets": args.prepare_targets, "size": args.size, "environment": environment,
                   "model_imported": False, "dense_gt_used": False, "full_hierarchy_nesting_checked": False,
                   "baseline_sources_equal": baseline_count,
                   "tool_sha256": digest(Path(__file__).read_bytes()),
                   "propagation_sha256": digest((ROOT / "namlab/region_targets.py").read_bytes())})
        raw_manifest = locked_bytes(Path(lock["train_manifest"]["path"]), lock["train_manifest"]["sha256"])
        ids = [Path(s.strip()).stem for s in raw_manifest.decode("utf-8-sig").splitlines() if s.strip()]
        require(len(ids) == lock["train_count"] and len(set(ids)) == len(ids), "Invalid training manifest")
        mean_bytes = locked_bytes(Path(lock["mean_std"]["path"]), lock["mean_std"]["sha256"])
        mean_data = loadmat(io.BytesIO(mean_bytes), variable_names=["mean", "std"])
        mean, std = np.asarray(mean_data["mean"]).ravel(), np.asarray(mean_data["std"]).ravel()
        require(mean.size == std.size == 3 and np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "Invalid mean/std")
        maps, expected = {}, {}
        for row in lock["inputs"]:
            kind = row["kind"]
            maps[kind] = index_files(Path(row["path"]), ".jpg" if kind == "image" else ".png")
            expected[kind] = row["per_file_sha256"]
        maps["boundary"] = index_files(Path(lock["boundary_bank"]["path"]), ".png")
        expected["boundary"] = lock["boundary_bank"]["per_file_sha256"]
        regions = index_files(Path(lock["region_candidate"]["path"]), ".mat")
        for name, mapping in dict(maps, regions=regions).items():
            require(set(mapping) == set(ids), "ID mismatch for " + name + ": missing=" + str(len(set(ids) - set(mapping))) + ", extra=" + str(len(set(mapping) - set(ids))))
        sample_ids = set(random.Random(10).sample(sorted(ids), min(6, len(ids))))
        (out / "visuals").mkdir()
        if args.prepare_targets:
            (out / "targets").mkdir()
        for i, sid in enumerate(ids, 1):
            current_id = sid
            images = {}
            file_hashes = {}
            for kind, mapping in maps.items():
                path = mapping[sid]
                data = locked_bytes(path, expected[kind][path.name])
                images[kind] = decode_bytes(cv2, data, kind + ":" + sid)
                file_hashes[kind] = digest(data)
            native = images["image"].shape[:2]
            require(all(im.shape[:2] == native for im in images.values()), "Native input shape mismatch: " + sid)
            target, valid = decode_scribble(images["scribble"])
            boundary = images["boundary"]
            require(np.all(boundary == boundary[:, :, :1]) and np.isin(boundary[:, :, 0], [0, 50, 100, 150, 200]).all(), "Invalid frozen boundary encoding: " + sid)
            mat_bytes = regions[sid].read_bytes()
            mat_data = loadmat(io.BytesIO(mat_bytes), variable_names=["segs"])
            require("segs" in mat_data, "Missing segs variable: " + sid)
            cells = hierarchy_cells(mat_data["segs"], native)
            levels = quartile_levels(len(cells))
            ys, ms, stats = [], [], []
            for level in levels:
                region_map = normalize_regions(cells[level - 1], native)
                y, m, st = propagate(region_map, target, valid)
                require(not np.any(m * valid), "Original scribble was counted twice: " + sid)
                ys.append(y); ms.append(m); stats.append(st)
            counts = [st["regions"] for st in stats]
            require(counts == sorted(counts), "Selected levels do not increase region count: " + sid + " " + str(counts))
            resized_y, resized_m = resize_auxiliary(cv2, ys, ms, valid, args.size)
            row = {"image_id": sid, "native_hw": list(native), "input_sha256": file_hashes,
                   "mat_sha256": digest(mat_bytes), "available_levels": len(cells), "selected_levels": levels,
                   "repeated_level_slots": len(set(levels)) < 3, "observed_foreground": int(target.sum()),
                   "observed_background": int(((target == 0) & (valid == 1)).sum()),
                   "statistics": stats, "resized_aux_valid_pixels": [int(m.sum()) for m in resized_m]}
            if args.prepare_targets:
                cache = out / "targets" / (sid + ".npz")
                np.savez_compressed(cache, targets=resized_y, masks=resized_m, levels=np.asarray(levels, dtype=np.int64))
                row["cache_sha256"] = digest(cache.read_bytes())
            if sid in sample_ids:
                panels.append(make_panel(cv2, out, sid, images["image"], target, valid, resized_y, resized_m, args.size))
            records.append(row)
            del cells, mat_data, mat_bytes
            if i % 10 == 0 or i == len(ids):
                print("Checked", i, "/", len(ids), "last=", sid, "levels=", levels, flush=True)
        verify_original_sources()
        after = {"original_SBA-Net": snapshot(original), "GeleNet": snapshot(gele), "new_project": snapshot(ROOT)}
        require(before == after, "Git state changed during this check; inspect concurrent activity")
        summary = {"state": "completed", "images": len(records), "baseline_sources_equal": baseline_count,
                   "all_input_hashes_equal_received_audit": True, "region_IDs_equal_train": True,
                   "original_git_state_unchanged": True, "model_code_changed": False,
                   "training_started": False, "optimizer_updates": 0, "dense_gt_used": False,
                   "targets_written": args.prepare_targets, "available_level_histogram": dict(Counter(r["available_levels"] for r in records)),
                   "repeated_level_images": sum(r["repeated_level_slots"] for r in records),
                   "empty_auxiliary_images_by_slot": [sum(r["resized_aux_valid_pixels"][j] == 0 for r in records) for j in range(3)],
                   "expanded_foreground_pixels_by_slot": [sum(r["statistics"][j]["expanded_foreground"] for r in records) for j in range(3)],
                   "expanded_background_pixels_by_slot": [sum(r["statistics"][j]["expanded_background"] for r in records) for j in range(3)],
                   "elapsed_seconds": time.monotonic() - started, "full_hierarchy_nesting_checked": False,
                   "meaning": "Offline supervision preparation; no model/loss/GPU acceptance or training result"}
        write_json(out / "per_image.json", records)
        write_json(out / "visuals/index.json", panels)
        write_json(out / "summary.json", summary)
        write_json(out / "git_states.json", {"before": before, "after": after})
        status.update(state="completed", images=len(records), elapsed_seconds=summary["elapsed_seconds"])
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        print("OFFLINE_REGION_PREPARATION: PASS", flush=True)
        print("RETURN_FILES:", out / "summary.json", out / "config.json", out / "visuals/index.json", flush=True)
    except Exception as exc:
        status.update(state="failed", failed_image=current_id, completed_images=len(records), error=type(exc).__name__ + ": " + str(exc))
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        write_json(out / "partial_records.json", records)
        write_json(out / "git_states_on_failure.json", {"before": before,
                   "after": {"original_SBA-Net": snapshot(original), "GeleNet": snapshot(gele), "new_project": snapshot(ROOT)}})
        print("OFFLINE_REGION_PREPARATION: FAILED", str(exc), "REPORT:", out, flush=True)
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare-targets", action="store_true", help="Write derived NPZ maps to this fresh ignored run")
    ap.add_argument("--size", type=int, default=352)
    ap.add_argument("--run-name")
    args = ap.parse_args()
    require(args.size == 352, "First comparison fixes input size to 352")
    execute(args)


if __name__ == "__main__":
    main()
