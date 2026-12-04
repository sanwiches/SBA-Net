"""Collect current project state without fetching, checking out or editing sources.

Standard-library only. Reports go to a fresh directory outside both originals.
Counts/hashes do not validate image encodings, region semantics or training.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

BASE = "ef0a10717683a2781c04c575b3ef1fd894b10829"
BASE_BRANCH = "repro/s-eor-paper-corrected-baseline-20261203"
RUN = "sbanet_s_eor_normfix_tf030_20261203_061450"
EXPECTED = {
    "train_manifest": "c99db38c992fd62bdcc465dc6150d06917fbb06adb62cfce9d060d1789382518",
    "mean_std": "40541d369a8730f477e9b5e62b3e0fbe5484e474e683bb03047d868397dee435",
    "checkpoint": "a34fe231b8bc792898086b50c381f58d7c12f3a2824726b02167fc32a7986515",
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_text(value):
    # Do not publish credentials accidentally embedded in configured remote URLs.
    value = re.sub(r"(https?://)[^\s/@]+(?::[^\s/@]*)?@", r"\1[REDACTED]@", value)
    return re.sub(r"([?&](?:token|access_token|password)=)[^\s&]+", r"\1[REDACTED]", value, flags=re.I)


def git(repo, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    try:
        proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo),
                               "-c", "core.quotepath=false", *args],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=env, timeout=30)
        return proc.returncode, proc.stdout, proc.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, b"", str(exc).encode("utf-8")


def git_text(repo, *args):
    code, out, err = git(repo, *args)
    return {"ok": code == 0, "value": safe_text(out.decode("utf-8", "replace").strip()),
            "error": safe_text(err.decode("utf-8", "replace").strip()) if code else ""}


def within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_repository(repo):
    code, out, _ = git(repo, "rev-parse", "--show-toplevel")
    return code == 0 and Path(out.decode("utf-8", "replace").strip()).resolve() == repo.resolve()


def snapshot(repo):
    if not repo.is_dir() or not is_repository(repo):
        return {"is_git_repository": False}
    result = {"is_git_repository": True}
    for key, args in {
        "head": ("rev-parse", "HEAD"),
        "branch": ("symbolic-ref", "--short", "-q", "HEAD"),
        "status": ("status", "--porcelain=v1", "--untracked-files=all"),
        "remotes": ("remote", "-v"),
        "branches": ("for-each-ref", "--format=%(refname:short) %(objectname) %(upstream)", "refs/heads", "refs/remotes"),
        "worktrees": ("worktree", "list", "--porcelain"),
    }.items():
        result[key] = git_text(repo, *args)
    for name, args in {"unstaged_diff": ("diff", "--binary", "--no-ext-diff", "--no-textconv"),
                       "staged_diff": ("diff", "--cached", "--binary", "--no-ext-diff", "--no-textconv")}.items():
        code, out, _ = git(repo, *args)
        result[name + "_sha256"] = hashlib.sha256(out).hexdigest() if code == 0 else None
    code, out, _ = git(repo, "rev-parse", "--git-path", "index")
    if code == 0:
        index = Path(out.decode("utf-8", "replace").strip())
        if not index.is_absolute():
            index = repo / index
        result["index_sha256"] = sha256_file(index) if index.is_file() else None
    return result


def source_comparison(repo):
    code, out, _ = git(repo, "ls-tree", "-r", "--name-only", BASE)
    if code:
        return {"available": False, "reason": "Pinned baseline object is absent; no fetch was performed"}
    records = []
    for name in out.decode("utf-8", "replace").splitlines():
        if not name.endswith((".py", ".yaml", ".yml")) or name.startswith("docs/"):
            continue
        code, expected, _ = git(repo, "show", BASE + ":" + name)
        path = repo / name
        actual = sha256_file(path) if path.is_file() else None
        wanted = hashlib.sha256(expected).hexdigest() if code == 0 else None
        records.append({"path": name, "expected_sha256": wanted,
                        "actual_sha256": actual, "equal": actual == wanted and wanted is not None})
    return {"available": True, "baseline_commit": BASE, "files": records,
            "all_equal": bool(records) and all(row["equal"] for row in records)}


def artifact(path, expected=None, large=False):
    record = {"path": str(path), "resolved_path": str(path.resolve()), "exists": path.is_file()}
    if path.is_file():
        record["bytes"] = path.stat().st_size
        if large or record["bytes"] < 16 * 1024 * 1024:
            record["sha256"] = sha256_file(path)
            if expected:
                record["equals_historical_hash"] = record["sha256"] == expected
        else:
            record["hash_status"] = "not_read_use_--hash-large-artifacts"
    return record


def input_candidates(parent, baseline, hash_inputs, hash_large):
    rows = []
    for project in (baseline, parent / "SBA-Net_backbone_exp"):
        data = project / "datasets/SBA-Net_S-EOR/inspection_extracted_v1/S-EOR"
        train = data / "train.txt"
        row = {"project": str(project), "train_manifest": artifact(train, EXPECTED["train_manifest"]),
               "mean_std": artifact(data / "S-EOR-mean-std.mat", EXPECTED["mean_std"])}
        if train.is_file():
            ids = [Path(x.strip()).stem for x in train.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
            row.update(manifest_count=len(ids), unique_ids=len(set(ids)))
            row["input_directories"] = []
            for kind in ("image", "scribble", "gray"):
                folder = data / "train" / kind
                files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")) if folder.is_dir() else []
                stems = [p.stem for p in files]
                item = {"kind": kind, "path": str(folder), "exists": folder.is_dir(), "count": len(files),
                        "duplicate_stems": len(stems) != len(set(stems)),
                        "ids_equal_manifest": set(stems) == set(ids)}
                if hash_inputs:
                    item["per_file_sha256"] = {p.name: sha256_file(p) for p in files}
                row["input_directories"].append(item)
        rows.append(row)
    run = baseline / "results" / RUN
    bank = run / "boundary_label"
    files = sorted(bank.glob("*.png")) if bank.is_dir() else []
    bank_record = {"path": str(bank), "exists": bank.is_dir(), "png_count": len(files)}
    if hash_inputs:
        bank_record["per_file_sha256"] = {p.name: sha256_file(p) for p in files}
        bank_record["digest_note"] = "Per-file hashes; no unsupported comparison with a historical aggregate hash"
    checkpoint = run / "train_20261203_065536_retry/checkpoints/80-ckpt.pth"
    return {"dataset_candidates": rows, "boundary_bank": bank_record,
            "historical_checkpoint": artifact(checkpoint, EXPECTED["checkpoint"], hash_large),
            "note": "Historical path candidates only; not selected, copied, decoded or regenerated"}


def region_candidates(gele):
    queue = deque([(gele / "resources", 0), (gele / "experiments", 0), (gele / "third_party/NAMLab", 0)])
    result = []
    skip = {".git", "envs", "checkpoints", "predictions", "image", "images", "train-images", "test-images", "code", "__pycache__"}
    visited = 0
    while queue and visited < 1500:
        folder, depth = queue.popleft()
        if not folder.is_dir() or folder.is_symlink():
            continue
        visited += 1
        entries = sorted(folder.iterdir())
        if re.search("region|namlab|prepared", folder.name, re.I):
            result.append({"path": str(folder), "mat_count": sum(p.is_file() and p.suffix.lower() == ".mat" for p in entries),
                           "npy_count": sum(p.is_file() and p.suffix.lower() == ".npy" for p in entries),
                           "npz_count": sum(p.is_file() and p.suffix.lower() == ".npz" for p in entries)})
        if depth < 3:
            queue.extend((p, depth + 1) for p in entries if p.is_dir() and p.name not in skip and not p.is_symlink())
    return {"candidates": result, "directories_visited": visited, "search_truncated": bool(queue),
            "scope": "bounded directory-name search; no inferred selection or MAT decoding"}


def collect(parent, baseline, gele, out=None, hash_inputs=False, hash_large=False, verify_remote=False):
    parent, baseline, gele = (Path(p).resolve() for p in (parent, baseline, gele))
    if out is not None:
        output = Path(out).resolve()
        if within(output, baseline) or within(output, gele):
            raise ValueError("Report output must be outside both original project directories")
        output.mkdir(parents=True, exist_ok=False)
    else:
        temp_root = Path(tempfile.gettempdir()).resolve()
        if within(temp_root, baseline) or within(temp_root, gele):
            raise ValueError("Temporary directory is inside an original project; choose --out elsewhere")
        output = Path(tempfile.mkdtemp(prefix="sbanet_namlab_audit_"))
    before = {"SBA-Net": snapshot(baseline), "GeleNet": snapshot(gele)}
    report = {"collected_at_utc": datetime.now(timezone.utc).isoformat(), "tool_sha256": sha256_file(Path(__file__)),
              "baseline_repo": str(baseline), "gele_repo": str(gele), "expected_baseline_commit": BASE,
              "repositories": before,
              "sibling_layout": [{"name": p.name, "path": str(p), "resolved_path": str(p.resolve()), "symlink": p.is_symlink()}
                                 for p in sorted(parent.iterdir()) if p.is_dir()] if parent.is_dir() else [],
              "baseline_source_comparison": source_comparison(baseline),
              "historical_input_probes": input_candidates(parent, baseline, hash_inputs, hash_large),
              "region_directory_candidates": region_candidates(gele),
              "training_started": False, "fetch_performed": False, "remote_state_live_verified": False}
    if verify_remote:
        report["github_baseline_ref"] = git_text(baseline, "ls-remote", "https://github.com/sanwiches/SBA-Net.git", "refs/heads/" + BASE_BRANCH)
        value = report["github_baseline_ref"]
        report["remote_state_live_verified"] = value["ok"] and value["value"].split()[:1] == [BASE]
    after = {"SBA-Net": snapshot(baseline), "GeleNet": snapshot(gele)}
    report["repositories_after"] = after
    report["original_git_state_unchanged"] = before == after
    (output / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["STATE AUDIT COLLECTED (not a training/data-semantics acceptance)", "REPORT_DIR: " + str(output),
             "EXPECTED_BASELINE: " + BASE]
    for name, state in before.items():
        lines.extend([name + "_IS_REPOSITORY: " + str(state["is_git_repository"]),
                      name + "_HEAD: " + state.get("head", {}).get("value", "unavailable"),
                      name + "_BRANCH: " + state.get("branch", {}).get("value", "unavailable"),
                      name + "_STATUS:\n" + state.get("status", {}).get("value", "unavailable"),
                      name + "_REMOTES:\n" + state.get("remotes", {}).get("value", "unavailable")])
    comparison = report["baseline_source_comparison"]
    lines.extend(["BASELINE_SOURCE_EQUAL: " + str(comparison.get("all_equal", "unavailable")),
                  "ORIGINAL_GIT_STATE_UNCHANGED: " + str(before == after), "TRAINING_STARTED: NO"])
    summary = "\n".join(lines) + "\n"
    (output / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if before != after:
        raise RuntimeError("Original Git state changed during collection; inspect concurrent activity")
    return report, output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent", default="/home/data2/XintongHu")
    ap.add_argument("--baseline-repo")
    ap.add_argument("--gele-repo")
    ap.add_argument("--out", help="New report directory outside both originals; default: unique temp directory")
    ap.add_argument("--hash-inputs", action="store_true", help="Also stream-hash train inputs and frozen PNG bank")
    ap.add_argument("--hash-large-artifacts", action="store_true", help="Also stream-hash historical checkpoint")
    ap.add_argument("--verify-remote", action="store_true", help="Read GitHub baseline ref via ls-remote; no fetch")
    args = ap.parse_args()
    parent = Path(args.parent)
    collect(parent, args.baseline_repo or parent / "SBA-Net", args.gele_repo or parent / "GeleNet",
            args.out, args.hash_inputs, args.hash_large_artifacts, args.verify_remote)


if __name__ == "__main__":
    main()
