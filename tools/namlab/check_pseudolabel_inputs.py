"""Inspect frozen inputs and six training NAMLab hierarchies without changing labels."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid

import numpy as np
from audit_server import git, sha256
from region_checks import require, scalar_labels, hierarchy_cells, normalize_regions, region_statistics, nesting_statistics
from cam_diagnostics import foreground_quality

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "ef0a10717683a2781c04c575b3ef1fd894b10829"
BRANCH = "experiment/namlab-pseudolabel-20261204"


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def git_value(root, *args):
    result = git(root, *args)
    require(result["returncode"] == 0, result["stderr"] or "Git operation failed")
    return result["stdout"]


def load_external_lock(source):
    root = Path(source["repository"])
    require(Path(git_value(root, "rev-parse", "--show-toplevel")).resolve() == root.resolve(), "Peer source is not an exact Git root")
    spec = source["commit"] + ":" + source["path"]
    require(git_value(root, "rev-parse", spec) == source["blob_sha"], "Peer input lock blob changed")
    lock = json.loads(git_value(root, "show", spec))
    require(lock["baseline_commit"] == BASELINE and lock["train_count"] == 1400, "Peer lock describes another baseline or split")
    return lock


def index_files(folder, suffix):
    folder = Path(folder)
    require(folder.is_dir(), "Missing input directory: " + str(folder))
    mapping = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() == suffix:
            require(path.is_file() and not path.is_symlink(), "Expected ordinary input file: " + str(path))
            require(path.stem not in mapping, "Duplicate input ID: " + path.stem)
            mapping[path.stem] = path
    return mapping


def equal_ids(mapping, ids, name):
    missing, extra = sorted(set(ids) - set(mapping)), sorted(set(mapping) - set(ids))
    require(not missing and not extra, name + ": missing=" + str(missing[:8]) + ", extra=" + str(extra[:8]))


def snapshot(original, source_hashes):
    return {
        "head": git_value(original, "rev-parse", "HEAD"),
        "branch": git_value(original, "branch", "--show-current"),
        "status": git_value(original, "status", "--porcelain=v1", "--untracked-files=all"),
        "source_sha256": {p: sha256(original / p) for p in source_hashes}
    }


def fresh_output(root, run_name):
    parent = root / "results"
    require(not parent.is_symlink(), "results must not be a symlink")
    parent.mkdir(exist_ok=True)
    name = run_name or "namlab_input_check_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    require(name not in ("", ".", "..") and Path(name).name == name and "/" not in name and "\\" not in name,
            "Use one fresh output directory name")
    out = parent / name
    out.mkdir(exist_ok=False)
    return out


def checked_bytes(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None:
        require(digest == expected, "Input differs from pinned audit: " + str(path))
    return raw, digest


def decode(cv2, raw, name):
    array = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    require(array is not None, "Cannot decode " + name)
    return array


def make_panel(cv2, out, sid, image, scribble, conf, boundary, cells, levels, size=256):
    panels = [image.copy()]
    def paint(labels, colors, ignore=None):
        canvas = image.copy()
        for label, color in colors.items():
            canvas[labels == label] = color
        result = cv2.addWeighted(image, 0.5, canvas, 0.5, 0)
        if ignore is not None:
            result[labels == ignore] = image[labels == ignore]
        return result
    panels.append(paint(scribble, {1: (0, 0, 255), 2: (0, 255, 0)}, 0))
    panels.append(paint(conf, {0: (0, 255, 0), 1: (0, 0, 255), 255: (150, 150, 150)}))
    panels.append(paint(boundary, {0: (50, 50, 50), 50: (210, 210, 210), 100: (255, 0, 255),
                                   150: (0, 255, 255), 200: (100, 50, 20)}))
    for level in levels:
        region = normalize_regions(cells[level], scribble.shape)
        edge = np.zeros(region.shape, dtype=bool)
        edge[1:, :] |= region[1:, :] != region[:-1, :]
        edge[:, 1:] |= region[:, 1:] != region[:, :-1]
        canvas = image.copy()
        canvas[edge] = (255, 255, 0)
        panels.append(canvas)
    titles = ["RGB", "Scribble FG red BG green", "Original CAM confidence", "Original boundary codes"] + ["Cell " + str(i + 1) + " contours" for i in levels]
    shown = np.full((size + 42, size * len(panels), 3), 245, dtype=np.uint8)
    for j, (panel, title) in enumerate(zip(panels, titles)):
        shown[42:, j * size:(j + 1) * size] = cv2.resize(panel, (size, size), interpolation=cv2.INTER_NEAREST)
        cv2.putText(shown, title, (j * size + 5, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1)
    ok, encoded = cv2.imencode(".png", shown)
    require(ok, "Cannot encode visualization")
    path = out / "visuals" / (sid + ".png")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
    return {"id": sid, "path": "visuals/" + sid + ".png", "sha256": sha256(path),
            "cell_indices_one_based": [i + 1 for i in levels],
            "meaning": "Display-only cells; contours are appearance regions, not semantic edges; no GT"}


def execute(args):
    require(Path(git_value(ROOT, "rev-parse", "--show-toplevel")).resolve() == ROOT, "Unexpected Git root")
    require(git_value(ROOT, "branch", "--show-current") == BRANCH, "Unexpected experiment branch")
    require(not git_value(ROOT, "status", "--porcelain=v1", "--untracked-files=all"), "Commit source changes before running")
    require(1 <= args.sample <= 1400, "sample must be between 1 and 1400")
    config_path = ROOT / "config/namlab/input_candidates.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    expected = cfg["baseline_source_sha256"]
    original = Path(cfg["baseline_directory"])
    require(ROOT.resolve() != original.resolve() and ROOT.parent.resolve() == original.parent.resolve(), "Expected a separate sibling checkout")
    for rel, digest in expected.items():
        require(sha256(ROOT / rel) == digest and sha256(original / rel) == digest, "Frozen source mismatch: " + rel)
    before = snapshot(original, expected)
    lock = load_external_lock(cfg["peer_input_source"])
    out = fresh_output(ROOT, args.run_name)
    print("INPUT_CHECK_OUTPUT:", out, flush=True)
    records, visuals = [], []
    started = time.monotonic()
    status = {"state": "running", "training_started": False, "labels_written": False, "cam_values_modified": False}
    write_json(out / "status.json", status)
    try:
        import cv2
        import scipy
        from scipy.io import loadmat
        write_json(out / "resolved_inputs.json", {
            "code_commit": git_value(ROOT, "rev-parse", "HEAD"), "baseline_commit": BASELINE,
            "candidate_config_sha256": sha256(config_path), "peer_input_source": cfg["peer_input_source"],
            "source_lock_snapshot": lock, "sample": args.sample, "selection_seed": 20261204,
            "python": sys.executable, "numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__,
            "dense_gt_used": False, "original_scribbles_modified": False})
        manifest, manifest_hash = checked_bytes(Path(lock["train_manifest"]["path"]), lock["train_manifest"]["sha256"])
        ids = [Path(s.strip()).stem for s in manifest.decode("utf-8-sig").splitlines() if s.strip()]
        require(len(ids) == 1400 and len(set(ids)) == 1400, "Expected 1400 unique training IDs")
        mean_bytes, mean_hash = checked_bytes(Path(lock["mean_std"]["path"]), lock["mean_std"]["sha256"])
        mean_data = loadmat(io.BytesIO(mean_bytes), variable_names=["mean", "std"])
        mean, std = np.asarray(mean_data["mean"]).ravel(), np.asarray(mean_data["std"]).ravel()
        require(mean.size == std.size == 3 and np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(), "Invalid mean/std")
        maps, hashes = {}, {}
        require({row["kind"] for row in lock["inputs"]} == {"image", "scribble", "gray"}, "Unexpected locked input kinds")
        for row in lock["inputs"]:
            maps[row["kind"]] = index_files(row["path"], ".jpg" if row["kind"] == "image" else ".png")
            hashes[row["kind"]] = row["per_file_sha256"]
        maps["boundary"] = index_files(lock["boundary_bank"]["path"], ".png")
        hashes["boundary"] = lock["boundary_bank"]["per_file_sha256"]
        maps["regions"] = index_files(lock["region_candidate"]["path"], ".mat")
        maps["cam"] = index_files(cfg["cam_directory_candidate"], ".npy")
        maps["confidence"] = index_files(cfg["confidence_directory_candidate"], ".png")
        for name, mapping in maps.items():
            equal_ids(mapping, ids, name)
        selected = random.Random(20261204).sample(sorted(ids), args.sample)
        write_json(out / "selection.json", {"ids": selected, "seed": 20261204, "policy": "Training IDs only; no test GT selection"})
        (out / "visuals").mkdir()
        for number, sid in enumerate(selected, 1):
            status["current_image"] = sid
            file_hashes, decoded = {}, {}
            for kind in ("image", "scribble", "gray", "boundary", "confidence"):
                path = maps[kind][sid]
                if kind in hashes:
                    require(path.name in hashes[kind], "Locked input hash missing: " + str(path))
                raw, digest = checked_bytes(path, hashes.get(kind, {}).get(path.name))
                file_hashes[kind] = digest
                decoded[kind] = decode(cv2, raw, kind + ":" + sid)
            native = decoded["image"].shape[:2]
            require(all(a.shape[:2] == native for a in decoded.values()), "Native coordinate mismatch: " + sid)
            scribble = scalar_labels(decoded["scribble"], [0, 1, 2], "Scribble")
            conf = scalar_labels(decoded["confidence"], [0, 1, 255], "Original CAM confidence")
            boundary = scalar_labels(decoded["boundary"], [0, 50, 100, 150, 200], "Boundary")
            # Hash trusted CAM files without unpickling Torch objects or importing a model.
            file_hashes["cam"] = sha256(maps["cam"][sid])
            mat_bytes, file_hashes["regions"] = checked_bytes(maps["regions"][sid])
            mat = loadmat(io.BytesIO(mat_bytes), variable_names=["segs"])
            require("segs" in mat, "MAT has no segs: " + sid)
            cells = hierarchy_cells(mat["segs"], native)
            stats, nesting = [], []
            for index, cell in enumerate(cells):
                stats.append(dict(cell_index=index + 1, **region_statistics(cell, scribble, conf)))
                if index:
                    nesting.append(dict(coarse_cell=index, fine_cell=index + 1,
                                        **nesting_statistics(cells[index - 1], cell)))
                if (index + 1) % 10 == 0:
                    print("CHECKING:", sid, "cell", index + 1, "/", len(cells), flush=True)
            row = {"id": sid, "native_hw": list(native), "input_sha256": file_hashes, "cell_count": len(cells),
                   "levels": stats, "adjacent_nesting": nesting,
                   "region_counts_nondecreasing": [s["regions"] for s in stats] == sorted(s["regions"] for s in stats),
                   "all_adjacent_pairs_nested": all(s["nested"] for s in nesting),
                   "scribble_fg_pixels": int((scribble == 1).sum()), "scribble_bg_pixels": int((scribble == 2).sum()),
                   "conf_counts": {str(v): int((conf == v).sum()) for v in (0, 1, 255)},
                   "boundary_counts": {str(v): int((boundary == v).sum()) for v in (0, 50, 100, 150, 200)},
                   "conf_disagrees_with_fg_seed_pixels": int(((scribble == 1) & (conf == 0)).sum()),
                   "conf_disagrees_with_bg_seed_pixels": int(((scribble == 2) & (conf == 1)).sum()),
                   "semantic_quality": foreground_quality(scribble, conf, boundary)}
            records.append(row)
            chosen = sorted(set([0, (len(cells) - 1) // 2, len(cells) - 1]))
            visuals.append(make_panel(cv2, out, sid, decoded["image"], scribble, conf, boundary, cells, chosen))
            require(row["region_counts_nondecreasing"] and row["all_adjacent_pairs_nested"],
                    "Hierarchy order/nesting failed: " + sid + "; no automatic reversing or relabeling")
            print("CHECKED:", number, "/", len(selected), sid, "cells=", len(cells), flush=True)
        after = snapshot(original, expected)
        require(before == after, "Original Git/source state changed during check; inspect concurrent activity")
        require(not git_value(ROOT, "status", "--porcelain=v1", "--untracked-files=all"), "Experiment source changed during check")
        summary = {"state": "completed", "training_ID_count": 1400, "all_input_ID_sets_equal_train": True,
                   "sample_images_checked": len(records), "sample_ids": selected, "all_sample_hierarchies_nested": True,
                   "uninspected_training_images": 1400 - len(records), "all_1400_mat_contents_validated": len(records) == 1400,
                   "manifest_sha256": manifest_hash, "mean_std_sha256": mean_hash,
                   "mean": mean.tolist(), "std": std.tolist(), "original_git_and_sources_unchanged": True,
                   "training_started": False, "labels_written": False, "cam_values_modified": False,
                   "structural_validation": "passed",
                   "semantic_quality_gate": ("requires_cam_origin_audit" if any(r["semantic_quality"]["foreground_seed_present_but_no_foreground_response"] for r in records) else "pending_visual_review"),
                   "foreground_seed_all_confident_background_ids": [r["id"] for r in records if r["semantic_quality"]["all_foreground_seeds_confident_background"]],
                   "raw_cam_arrays_deserialized": False, "fusion_rule_selected": False,
                   "elapsed_seconds": time.monotonic() - started}
        write_json(out / "per_image.json", records)
        write_json(out / "visuals/index.json", visuals)
        write_json(out / "summary.json", summary)
        write_json(out / "original_state.json", {"before": before, "after": after})
        status.update(state="completed", sample_images_checked=len(records))
        print(json.dumps(summary, indent=2), flush=True)
        print("NAMLAB_INPUT_SAMPLE_CHECK: PASS (structure only)", flush=True)
        print("SEMANTIC_QUALITY_GATE:", summary["semantic_quality_gate"], flush=True)
        print("RETURN:", out / "summary.json", out / "visuals/index.json", out / "visuals", flush=True)
    except Exception as exc:
        status.update(state="failed", error=type(exc).__name__ + ": " + str(exc), completed_images=len(records))
        write_json(out / "partial_records.json", records)
        print("NAMLAB_INPUT_SAMPLE_CHECK: FAILED", status["error"], "OUTPUT:", out, flush=True)
        raise
    finally:
        # This is a fresh run's own status file, never an existing experiment's file.
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=6)
    parser.add_argument("--run-name")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
