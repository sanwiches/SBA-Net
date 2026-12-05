"""CPU-only audit of frozen PNG banks and hash-locked original CAM samples."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid

import numpy as np
from audit_server import sha256
from region_checks import require, scalar_labels
from check_pseudolabel_inputs import (ROOT, BASELINE, BRANCH, git_value, load_external_lock,
    index_files, equal_ids, checked_bytes, fresh_output, snapshot, write_json)
from cam_diagnostics import foreground_quality, describe_cam, threshold_indices, combine_confidence, frozen_crf_callable


def counts(array):
    values, amounts = np.unique(array, return_counts=True)
    return {str(int(v)): int(n) for v, n in zip(values, amounts)}


def audit(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    require(Path(git_value(ROOT, "rev-parse", "--show-toplevel")).resolve() == ROOT, "Unexpected Git root")
    require(git_value(ROOT, "branch", "--show-current") == BRANCH, "Unexpected branch")
    require(not git_value(ROOT, "status", "--porcelain=v1", "--untracked-files=all"), "Commit source before auditing")
    config = json.loads((ROOT / "config/namlab/input_candidates.json").read_text(encoding="utf-8"))
    before = snapshot(Path(config["baseline_directory"]), config["baseline_source_sha256"])
    for rel, digest in config["baseline_source_sha256"].items():
        require(before["source_sha256"][rel] == digest and sha256(ROOT / rel) == digest, "Frozen source mismatch: " + rel)
    lock = load_external_lock(config["peer_input_source"])
    review_run = Path(args.review_run).absolute()
    require(not review_run.is_symlink() and review_run.parent.resolve() == (ROOT / "results").resolve(), "Unexpected review run")
    review_summary = json.loads((review_run / "summary.json").read_text(encoding="utf-8"))
    require(sha256(review_run / "summary.json") == "5ccedc366c09f3ac27ce4408a2a338bc1c0f0685837015513efda123bacf1fec",
            "Review summary differs from received evidence")
    records = json.loads((review_run / "per_image.json").read_text(encoding="utf-8"))
    require(sha256(review_run / "per_image.json") == "2fb0539ad3275ce8e1f90c30bfc05f93d062628096254e6cf3d5e21388ff6436",
            "Per-image evidence changed")
    samples = {row["id"]: row for row in records}
    out = fresh_output(ROOT, "cam_origin_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    status = {"state": "running", "training_started": False, "cam_values_modified": False, "labels_written": False}
    write_json(out / "status.json", status)
    print("CAM_ORIGIN_OUTPUT:", out, flush=True)
    rows, sample_rows = [], []
    try:
        import cv2
        manifest, _ = checked_bytes(Path(lock["train_manifest"]["path"]), lock["train_manifest"]["sha256"])
        ids = [Path(line.strip()).stem for line in manifest.decode("utf-8-sig").splitlines() if line.strip()]
        require(len(ids) == len(set(ids)) == 1400, "Training ID manifest changed")
        class_path = Path(lock["dataset_root"]) / "train/cls_labels.npy"
        class_raw, class_error = None, None
        class_map = {sid: None for sid in ids}
        try:
            class_raw = class_path.read_bytes()
            classes = np.load(io.BytesIO(class_raw), allow_pickle=False)
            require(classes.shape == (1400, 17) and classes.dtype.kind in "biuf"
                    and np.isfinite(classes).all() and (classes >= 0).all(), "Invalid numeric 1400x17 class labels")
            class_map = {sid: np.flatnonzero(classes[i] > 0).astype(int).tolist() for i, sid in enumerate(ids)}
        except (OSError, ValueError) as exc:
            class_error = type(exc).__name__ + ": " + str(exc)
            print("CLASS_LABEL_CHECK_UNRESOLVED:", class_error, flush=True)
        source = {row["kind"]: row for row in lock["inputs"]}
        maps = {"scribble": index_files(source["scribble"]["path"], ".png"),
                "boundary": index_files(lock["boundary_bank"]["path"], ".png"),
                "confidence": index_files(config["confidence_directory_candidate"], ".png"),
                "image": index_files(source["image"]["path"], ".jpg"),
                "cam": index_files(config["cam_directory_candidate"], ".npy")}
        for name, mapping in maps.items():
            equal_ids(mapping, ids, name)
        totals = {"confidence": Counter(), "boundary": Counter()}
        for number, sid in enumerate(ids, 1):
            status["current_image"] = sid
            decoded, file_hashes = {}, {}
            for kind, allowed in (("scribble", [0, 1, 2]), ("confidence", [0, 1, 255]), ("boundary", [0, 50, 100, 150, 200])):
                path = maps[kind][sid]
                expected = None
                if kind == "scribble":
                    expected = source["scribble"]["per_file_sha256"][path.name]
                elif kind == "boundary":
                    expected = lock["boundary_bank"]["per_file_sha256"][path.name]
                raw, file_hashes[kind] = checked_bytes(path, expected)
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                decoded[kind] = scalar_labels(image, allowed, kind + ":" + sid)
            quality = foreground_quality(decoded["scribble"], decoded["confidence"], decoded["boundary"])
            conf_counts, boundary_counts = counts(decoded["confidence"]), counts(decoded["boundary"])
            totals["confidence"].update({int(k): v for k, v in conf_counts.items()})
            totals["boundary"].update({int(k): v for k, v in boundary_counts.items()})
            rows.append({"id": sid, "class_positive_indices_current_row": class_map[sid], "quality": quality,
                         "confidence_counts": conf_counts, "boundary_counts": boundary_counts,
                         "input_sha256": file_hashes})
            if number % 100 == 0:
                print("PNG_SCAN:", number, "/", len(ids), flush=True)
        write_json(out / "png_bank_audit.json", rows)
        scan = {"images": len(ids), "confidence_all_background_images": sum(r["quality"]["confidence_all_background"] for r in rows),
            "boundary_all_zero_images": sum(r["quality"]["boundary_all_zero"] for r in rows),
            "foreground_annotated_images": sum(r["quality"]["foreground_seed_pixels"] > 0 for r in rows),
            "all_fg_seeds_confident_background_images": [r["id"] for r in rows if r["quality"]["all_foreground_seeds_confident_background"]],
            "fg_scribble_with_zero_class_label_images": [r["id"] for r in rows
                if r["quality"]["foreground_seed_pixels"] > 0 and r["class_positive_indices_current_row"] == []],
            "unannotated_images": [r["id"] for r in rows if r["quality"]["unannotated"]],
            "class_background_rows": None if class_error else sum(not class_map[sid] for sid in ids),
            "class_foreground_rows": None if class_error else sum(bool(class_map[sid]) for sid in ids),
            "confidence_pixel_counts": dict(totals["confidence"]), "boundary_pixel_counts": dict(totals["boundary"]),
            "class_labels_path": str(class_path), "class_labels_sha256": hashlib.sha256(class_raw).hexdigest() if class_raw is not None else None,
            "class_labels_error": class_error,
            "class_row_provenance_note": "Indexed by current train.txt; same shape alone does not prove historic ordering"}
        write_json(out / "png_bank_summary.json", scan)
        # Pickled CAMs are read only after matching each byte hash from the received run.
        for sid in review_summary["sample_ids"]:
            require(sha256(maps["cam"][sid]) == samples[sid]["input_sha256"]["cam"], "Sample CAM differs from received run: " + sid)
        import torch
        import imageio
        import pydensecrf.densecrf as dcrf
        from pydensecrf.utils import unary_from_labels
        imutils = ROOT / "core/libs/imutils.py"
        require(sha256(imutils) == "75a67870a82146f4af85ec450f7532a2b92a28b06fa630b3740ac22e7b1c7a4e", "Frozen CRF source changed")
        crf = frozen_crf_callable(imutils.read_text(encoding="utf-8-sig"), dcrf, unary_from_labels)
        write_json(out / "resolved_diagnostic.json", {"code_commit": git_value(ROOT, "rev-parse", "HEAD"),
            "source_run": str(review_run), "frozen_baseline": BASELINE, "crf_source_sha256": sha256(imutils),
            "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
            "imageio": imageio.__version__, "python": sys.executable,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "model_imported": False,
            "network_forward_run": False, "trained_weights_loaded": False, "diagnostic_replay_only": True,
            "foreground_threshold": 0.30, "background_threshold": 0.07})
        scan_by_id = {row["id"]: row for row in rows}
        for sid in review_summary["sample_ids"]:
            status["current_image"] = sid
            print("CAM_REPLAY_START:", sid, flush=True)
            raw, _ = checked_bytes(maps["cam"][sid], samples[sid]["input_sha256"]["cam"])
            cam_dict = np.load(io.BytesIO(raw), allow_pickle=True).item()
            info, keys, cams = describe_cam(cam_dict, samples[sid]["native_hw"])
            info.update(id=sid, current_class_positive_indices=class_map[sid],
                        keys_match_current_class_row=(None if class_map[sid] is None else info["keys"] == class_map[sid]),
                        foreground_scribble_pixels=samples[sid]["scribble_fg_pixels"])
            if info["is_background"]:
                replay = np.zeros(tuple(samples[sid]["native_hw"]), dtype=np.uint8)
                info["crf_replay_skipped"] = "Original background flag bypasses CRF"
            else:
                image_raw, _ = checked_bytes(maps["image"][sid], source["image"]["per_file_sha256"][maps["image"][sid].name])
                image = np.asarray(imageio.imread(io.BytesIO(image_raw)))
                require(image.dtype == np.uint8 and image.shape == tuple(samples[sid]["native_hw"]) + (3,), "Unexpected original RGB decode")
                fg_pre, bg_pre = threshold_indices(cams, .30), threshold_indices(cams, .07)
                fg_post, bg_post = crf(image, fg_pre, n_labels=len(keys) + 1), crf(image, bg_pre, n_labels=len(keys) + 1)
                info.update(pre_crf_foreground_index_counts=counts(fg_pre), pre_crf_background_index_counts=counts(bg_pre),
                            post_crf_foreground_index_counts=counts(fg_post), post_crf_background_index_counts=counts(bg_post))
                replay = combine_confidence(keys, fg_post, bg_post)
            old_raw = maps["confidence"][sid].read_bytes()
            old = scalar_labels(cv2.imdecode(np.frombuffer(old_raw, np.uint8), cv2.IMREAD_COLOR), [0, 1, 255], "saved confidence")
            require(hashlib.sha256(old_raw).hexdigest() == samples[sid]["input_sha256"]["confidence"], "Saved confidence changed during replay")
            info.update(replayed_confidence_counts=counts(replay),
                        pixels_different_from_saved_confidence=int((replay != old).sum()),
                        saved_quality=scan_by_id[sid]["quality"])
            sample_rows.append(info)
            print("CAM_REPLAY_DONE:", sid, "background_flag=", info["is_background"],
                  "raw_zero=", info["high_res_all_zero"], "different_saved_pixels=", info["pixels_different_from_saved_confidence"], flush=True)
        write_json(out / "sample_cam_trace.json", sample_rows)
        # Inspect the fixed historical log without executing old launch scripts.
        artifacts = json.loads((ROOT / "docs/reproduction/20261203/run_artifacts.json").read_text(encoding="utf-8"))
        log = Path(config["baseline_directory"]) / artifacts["files"]["train_log"]["path"]
        require(sha256(log) == artifacts["files"]["train_log"]["sha256"], "Historical training log changed")
        log_lines = [{"line": i, "text": line} for i, line in enumerate(log.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                     if any(term in line.lower() for term in ("boundary_label", "sbanet_boundary", "train_set", "cam_out", "mean_std"))]
        write_json(out / "training_path_evidence.json", {"log": str(log), "sha256": sha256(log), "matching_lines": log_lines[:150],
            "absence_of_match_does_not_prove_unused": True})
        after = snapshot(Path(config["baseline_directory"]), config["baseline_source_sha256"])
        require(before == after, "Original source/Git state changed; inspect concurrent activity")
        summary = {"state": "completed", "png_bank": scan, "cam_samples_read": len(sample_rows),
            "sample_keys_match_current_class_rows": None if class_error else all(r["keys_match_current_class_row"] for r in sample_rows),
            "sample_replay_matches_saved_confidence": all(r["pixels_different_from_saved_confidence"] == 0 for r in sample_rows),
            "original_git_and_sources_unchanged": True, "training_started": False,
            "cam_values_modified": False, "labels_written": False, "semantic_quality_acceptance": "pending review of diagnostic evidence"}
        write_json(out / "summary.json", summary)
        write_json(out / "original_state.json", {"before": before, "after": after})
        status["state"] = "completed"
        print(json.dumps(summary, indent=2), flush=True)
        print("CAM_ORIGIN_AUDIT: COMPLETED; NO_TRAINING_OR_REGENERATION", flush=True)
        print("RETURN:", out / "summary.json", out / "sample_cam_trace.json", out / "training_path_evidence.json", flush=True)
    except Exception as exc:
        status.update(state="failed", error=type(exc).__name__ + ": " + str(exc))
        write_json(out / "partial_sample_trace.json", sample_rows)
        print("CAM_ORIGIN_AUDIT: FAILED", status["error"], "OUTPUT:", out, flush=True)
        raise
    finally:
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-run", required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
