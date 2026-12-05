"""CPU-only four-way preview on the six previously reviewed training samples."""
import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import uuid
import zipfile
import numpy as np
from audit_server import sha256
from region_checks import require, scalar_labels, hierarchy_cells, normalize_regions, nesting_statistics
from check_pseudolabel_inputs import (ROOT, BASELINE, BRANCH, git_value, load_external_lock,
    index_files, equal_ids, checked_bytes, fresh_output, snapshot, write_json)
from cam_diagnostics import describe_cam, threshold_indices, combine_confidence
from pseudolabel_candidates import (point_seed_protection, region_ignore_candidate,
    confidence_to_boundary, candidate_statistics)

NAMES = ("C0_frozen", "C1_no_crf", "C2_point_seeds", "N1_region_ignore")
FLAGS = {"preview_only": True, "training_started": False, "cam_values_modified": False,
         "individual_supervision_files_written": False, "dense_gt_used": False, "production_acceptance": False}


def torch_boundary_reference(torch, confidence, rule):
    # Frozen source expression on CPU; do not import original model/config modules.
    from torch.nn import functional as F
    label = torch.from_numpy(confidence.copy()).clamp(max=3)
    options = dict(kernel_size=rule["window_size"], padding=rule["window_size"] // 2,
                   stride=1, count_include_pad=False)
    bg = F.avg_pool2d((label == 0).float()[None], **options).squeeze(0)
    fg = F.avg_pool2d(torch.stack([(label == i).float() for i in (1, 2)])[None], **options).squeeze(0)
    fg = torch.sort(fg.permute(1, 2, 0), dim=2, descending=True)[0]
    scale, diff = rule["theta_scale"], rule["theta_diff"]
    result = torch.full_like(label, 200, dtype=torch.uint8)
    result[(bg > scale * 2) & ((bg - fg[..., 0]) >= diff * 2)] = 0
    result[(fg[..., 0] > scale * 2) & ((fg[..., 0] - bg) >= diff * 2)] = 50
    result[(torch.minimum(fg[..., 0], bg) > scale) & (abs(fg[..., 0] - bg) < diff)] = 150
    result[(fg[..., 1] > scale) & ((fg[..., 0] - fg[..., 1]) < diff)] = 100
    return result.numpy()


def montage(cv2, out, sid, image, scribble, raw_max, regions, confs, boundaries):
    def paint(labels, colors, unknown=None):
        canvas = image.copy()
        for value, color in colors.items():
            canvas[labels == value] = color
        result = cv2.addWeighted(image, .4, canvas, .6, 0)
        if unknown is not None:
            result[labels == unknown] = image[labels == unknown]
        return result
    seeds = paint(scribble, {1: (0, 0, 255), 2: (0, 255, 0)}, 0)
    # Fixed [0,1] display range only; never feed this RGB heatmap back as CAM.
    heat = cv2.applyColorMap((np.clip(raw_max, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.addWeighted(image, .45, heat, .55, 0)
    contours, changes, raw_seeds = image.copy(), image.copy(), heat.copy()
    edge = np.zeros(scribble.shape, bool)
    edge[1:] |= regions[1:] != regions[:-1]
    edge[:, 1:] |= regions[:, 1:] != regions[:, :-1]
    contours[edge] = (255, 255, 0)
    changes[confs["N1_region_ignore"] != confs["C2_point_seeds"]] = (0, 255, 255)
    raw_seeds[scribble == 1], raw_seeds[scribble == 2] = (0, 0, 255), (0, 255, 0)
    cc = {0: (0, 255, 0), 1: (0, 0, 255), 255: (150, 150, 150)}
    bc = {0: (40, 40, 40), 50: (225, 225, 225), 100: (255, 0, 255), 150: (0, 255, 255), 200: (100, 50, 20)}
    panels = [image, seeds, heat] + [paint(confs[n], cc) for n in NAMES]
    panels += [contours, changes, raw_seeds] + [paint(boundaries[n], bc) for n in NAMES]
    titles = ["RGB", "Seeds FG red / BG green", "Raw CAM fixed [0,1]"] + list(NAMES)
    titles += ["Finest-cell contours", "N1 changes vs C2 yellow", "Raw CAM + observed seeds"] + [n + " boundary" for n in NAMES]
    size, header = 256, 38
    canvas = np.full((2 * (size + header), 7 * size, 3), 245, np.uint8)
    for i, (panel, title) in enumerate(zip(panels, titles)):
        row, col = divmod(i, 7)
        y, x = row * (size + header), col * size
        cv2.putText(canvas, title, (x + 4, y + 24), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1)
        canvas[y + header:y + header + size, x:x + size] = cv2.resize(panel, (size, size), interpolation=cv2.INTER_NEAREST)
    ok, encoded = cv2.imencode(".png", canvas)
    require(ok, "Cannot encode preview")
    path = out / "visuals" / (sid + ".png")
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
    return {"id": sid, "path": "visuals/" + sid + ".png", "sha256": sha256(path),
            "native_hw": list(scribble.shape), "display_only_hw": [size, size], "raw_cam_display_range": [0, 1]}


def preview(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    require(Path(git_value(ROOT, "rev-parse", "--show-toplevel")).resolve() == ROOT, "Unexpected Git root")
    require(git_value(ROOT, "branch", "--show-current") == BRANCH, "Unexpected branch")
    require(not git_value(ROOT, "status", "--porcelain=v1", "--untracked-files=all"), "Commit source before preview")
    input_path = ROOT / "config/namlab/input_candidates.json"
    candidate_path = ROOT / "config/namlab/candidate_preview.json"
    cfg = json.loads(input_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    require(candidate["preview_only"] and not candidate["training_allowed"] and candidate["variants"] == list(NAMES),
            "Unexpected preview configuration")
    require(candidate["region_selection"] == "last_native_cell_verified_finest", "Unreviewed level selection")
    require(candidate["foreground_threshold"] == .30 and candidate["background_threshold"] == .07, "Thresholds changed")
    rule = candidate["boundary_rule"]
    require(rule == {"window_size": 13, "theta_scale": .30, "theta_diff": .10}, "Frozen boundary rule changed")
    original = Path(cfg["baseline_directory"])
    require(ROOT.parent.resolve() == original.parent.resolve() and ROOT.resolve() != original.resolve(), "Expected siblings")
    before = snapshot(original, cfg["baseline_source_sha256"])
    for rel, digest in cfg["baseline_source_sha256"].items():
        require(before["source_sha256"][rel] == digest and sha256(ROOT / rel) == digest, "Frozen source changed: " + rel)
    review = Path(args.review_run).absolute()
    require(not review.is_symlink() and review.parent.resolve() == (ROOT / "results").resolve(), "Unexpected review run")
    old_summary = json.loads(checked_bytes(review / "summary.json", candidate["source_summary_sha256"])[0])
    old_records = json.loads(checked_bytes(review / "per_image.json", candidate["source_per_image_sha256"])[0])
    require(old_summary["sample_ids"] == candidate["sample_ids"], "Paired sample selection changed")
    old = {row["id"]: row for row in old_records}
    require(set(old) == set(candidate["sample_ids"]), "Unexpected sample records")
    lock = load_external_lock(cfg["peer_input_source"])
    name = "candidate_preview_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    out = fresh_output(ROOT, name)
    (out / "visuals").mkdir()
    rows, visuals = [], []
    print("CANDIDATE_PREVIEW_OUTPUT:", out, flush=True)
    write_json(out / "started.json", dict(FLAGS, state="running"))
    try:
        import cv2
        import scipy
        from scipy.io import loadmat
        import torch
        torch.set_num_threads(1)
        manifest = checked_bytes(Path(lock["train_manifest"]["path"]), lock["train_manifest"]["sha256"])[0]
        ids = [Path(line.strip()).stem for line in manifest.decode("utf-8-sig").splitlines() if line.strip()]
        require(len(ids) == len(set(ids)) == 1400, "Training manifest changed")
        source = {row["kind"]: row for row in lock["inputs"]}
        maps = {"image": index_files(source["image"]["path"], ".jpg"),
                "scribble": index_files(source["scribble"]["path"], ".png"),
                "confidence": index_files(cfg["confidence_directory_candidate"], ".png"),
                "boundary": index_files(lock["boundary_bank"]["path"], ".png"),
                "cam": index_files(cfg["cam_directory_candidate"], ".npy"),
                "regions": index_files(lock["region_candidate"]["path"], ".mat")}
        for kind, mapping in maps.items():
            equal_ids(mapping, ids, kind)
        class_path = Path(lock["dataset_root"]) / "train/cls_labels.npy"
        class_raw, class_hash = checked_bytes(class_path, candidate["class_labels_sha256"])
        classes = np.load(io.BytesIO(class_raw), allow_pickle=False)
        require(classes.shape == (1400, 17) and classes.dtype.kind in "biuf"
                and np.isfinite(classes).all() and (classes >= 0).all(), "Invalid image-level class rows")
        class_map = {sid: np.flatnonzero(classes[i] > 0).tolist() for i, sid in enumerate(ids)}
        write_json(out / "resolved_preview.json", dict(FLAGS, code_commit=git_value(ROOT, "rev-parse", "HEAD"),
            baseline_commit=BASELINE, source_review_run=str(review),
            source_summary_sha256=sha256(review / "summary.json"), source_per_image_sha256=sha256(review / "per_image.json"),
            candidate_config=candidate, candidate_config_sha256=sha256(candidate_path),
            input_config_sha256=sha256(input_path), peer_input_source=cfg["peer_input_source"],
            class_labels_sha256=class_hash, python=sys.executable, numpy=np.__version__,
            opencv=cv2.__version__, scipy=scipy.__version__, torch=torch.__version__,
            network_forward_run=False, trained_weights_loaded=False, cuda_visible_devices=""))
        for sid in candidate["sample_ids"]:
            pinned, raw, hashes = old[sid], {}, {}
            for kind in maps:
                raw[kind], hashes[kind] = checked_bytes(maps[kind][sid], pinned["input_sha256"][kind])
                if kind in ("image", "scribble"):
                    require(hashes[kind] == source[kind]["per_file_sha256"][maps[kind][sid].name], "Peer lock mismatch")
                elif kind == "boundary":
                    require(hashes[kind] == lock["boundary_bank"]["per_file_sha256"][maps[kind][sid].name], "Boundary lock mismatch")
            decoded = {}
            for kind in ("image", "scribble", "confidence", "boundary"):
                decoded[kind] = cv2.imdecode(np.frombuffer(raw[kind], np.uint8), cv2.IMREAD_COLOR)
                require(decoded[kind] is not None, "Cannot decode " + kind + ":" + sid)
            image = decoded["image"]
            scribble = scalar_labels(decoded["scribble"], [0, 1, 2], "scribble")
            frozen = scalar_labels(decoded["confidence"], [0, 1, 255], "confidence")
            saved_boundary = scalar_labels(decoded["boundary"], [0, 50, 100, 150, 200], "boundary")
            require(list(scribble.shape) == pinned["native_hw"] and image.shape[:2] == scribble.shape
                    and frozen.shape == scribble.shape and saved_boundary.shape == scribble.shape, "Native shape mismatch")
            cells = hierarchy_cells(loadmat(io.BytesIO(raw["regions"]), variable_names=["segs"])["segs"], scribble.shape)
            require(len(cells) == pinned["cell_count"], "Hierarchy count changed")
            adjacent = [nesting_statistics(cells[i], cells[i+1]) for i in range(len(cells)-1)]
            require(all(r["nested"] and r["fine_regions"] >= r["coarse_regions"] for r in adjacent),
                    "Hierarchy is not coarse-to-fine nested")
            regions = normalize_regions(cells[-1], scribble.shape)
            # Open the original object payload only after exact received SHA256 equality.
            cam_dict = np.load(io.BytesIO(raw["cam"]), allow_pickle=True).item()
            description, keys, cams = describe_cam(cam_dict, scribble.shape)
            require(description["keys"] == class_map[sid], "CAM keys disagree with current class row")
            raw_max = np.zeros(scribble.shape, np.float32) if description["is_background"] else np.max(cams, axis=0)
            no_crf = np.zeros(scribble.shape, np.uint8) if description["is_background"] else combine_confidence(
                keys, threshold_indices(cams, .30), threshold_indices(cams, .07))
            point = point_seed_protection(no_crf, scribble)
            region_conf, region_stats = region_ignore_candidate(point, scribble, regions)
            confs = dict(zip(NAMES, (frozen, no_crf, point, region_conf)))
            boundaries, statistics = {}, {}
            for variant, confidence in confs.items():
                calculated = confidence_to_boundary(confidence, window=rule["window_size"],
                    theta_scale=rule["theta_scale"], theta_diff=rule["theta_diff"])
                reference = torch_boundary_reference(torch, confidence, rule)
                require(np.array_equal(calculated, reference), "NumPy / frozen Torch CPU boundary mismatch: " + sid + ":" + variant)
                if variant == "C0_frozen":
                    require(np.array_equal(calculated, saved_boundary), "Frozen confidence/boundary pair disagrees")
                    boundaries[variant] = saved_boundary
                else:
                    boundaries[variant] = calculated
                statistics[variant] = candidate_statistics(confidence, boundaries[variant], scribble)
                statistics[variant]["numpy_vs_torch_cpu_boundary_difference_pixels"] = 0
            changes = {}
            for previous, current in zip(NAMES, NAMES[1:]):
                changes[current + "_vs_" + previous] = {
                    "confidence_pixels": int((confs[current] != confs[previous]).sum()),
                    "boundary_pixels": int((boundaries[current] != boundaries[previous]).sum())}
            rows.append({"id": sid, "native_hw": list(scribble.shape), "input_sha256": hashes,
                "current_class_positive_indices": class_map[sid], "original_cam": description,
                "foreground_scribble_pixels": int((scribble == 1).sum()),
                "background_scribble_pixels": int((scribble == 2).sum()),
                "raw_gt030_at_foreground_scribble_pixels": int(((raw_max > .30) & (scribble == 1)).sum()),
                "raw_gt007_at_foreground_scribble_pixels": int(((raw_max > .07) & (scribble == 1)).sum()),
                "raw_gt030_at_background_scribble_pixels": int(((raw_max > .30) & (scribble == 2)).sum()),
                "selected_cell_index_one_based": len(cells), "selected_actual_region_count": int(np.unique(regions).size),
                "all_adjacent_nesting_passed": True, "region_candidate": region_stats,
                "variants": statistics, "paired_changes": changes})
            visuals.append(montage(cv2, out, sid, image, scribble, raw_max, regions, confs, boundaries))
            print("PREVIEW_SAMPLE:", sid, "region_changes", region_stats["changed_pixels_vs_point_control"], flush=True)
        after = snapshot(original, cfg["baseline_source_sha256"])
        require(before == after, "Original Git or source changed")
        write_json(out / "original_state.json", {"before": before, "after": after})
        for row in rows:
            for kind, digest in row["input_sha256"].items():
                require(sha256(maps[kind][row["id"]]) == digest, "Input changed during preview")
        require(sha256(class_path) == class_hash, "Class labels changed during preview")
        write_json(out / "per_image.json", rows)
        write_json(out / "visuals_index.json", visuals)
        totals = {}
        for variant in NAMES:
            totals[variant] = {key: sum(r["variants"][variant][key] for r in rows) for key in (
                "foreground_seed_as_background", "foreground_seed_as_uncertain", "background_seed_as_foreground",
                "foreground_seed_as_foreground", "unannotated_foreground_pixels", "unannotated_background_pixels")}
            for key in ("confidence_counts", "boundary_counts"):
                values = (0, 1, 255) if key == "confidence_counts" else (0, 50, 100, 150, 200)
                totals[variant][key] = {str(v): sum(r["variants"][variant][key][str(v)] for r in rows) for v in values}
        summary = dict(FLAGS, state="completed", sample_ids=candidate["sample_ids"], variants=totals,
            original_git_and_sources_unchanged=True, preview_inputs_sha256_unchanged=True,
            all_numpy_vs_frozen_torch_cpu_boundary_comparisons_passed=True,
            numpy_vs_cuda_bit_equivalence_verified=False, all_1400_mat_contents_validated=False,
            historical_training_input_binding_proven=False, additional_case_review_required=["0881"],
            region_level_choice="last cell on these six locked hierarchies; provisional, not tuned",
            acceptance="pending visual review; seed agreement is not a dense segmentation metric")
        write_json(out / "summary.json", summary)
        write_json(out / "status.json", dict(FLAGS, state="completed"))
        members = sorted(p for p in out.rglob("*") if p.is_file())
        require(all(p.suffix in (".json", ".png") for p in members), "Unexpected export file")
        write_json(out / "export_manifest.json", {"files": [
            {"path": p.relative_to(out).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size} for p in members],
            "contents": "metadata and montage PNG only; no standalone supervision, CAM, MAT, weights or GT"})
        archive = out / "preview_review.zip"
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
            for path in members + [out / "export_manifest.json"]:
                bundle.write(path, path.relative_to(out).as_posix())
        print("PREVIEW_REVIEW_ZIP:", archive, flush=True)
        print("PREVIEW_REVIEW_ZIP_SHA256:", sha256(archive), flush=True)
        return summary
    except Exception as exc:
        (out / "status.json").write_text(json.dumps(dict(FLAGS, state="failed"), indent=2) + "\n", encoding="utf-8")
        write_json(out / "partial_per_image.json", rows)
        write_json(out / "failure.json", dict(FLAGS, error=type(exc).__name__ + ": " + str(exc),
            completed_sample_ids=[r["id"] for r in rows],
            original_state_unchanged=before == snapshot(original, cfg["baseline_source_sha256"])))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-run", required=True, help="Previously reviewed six-sample run under this checkout/results")
    preview(parser.parse_args())


if __name__ == "__main__":
    main()
