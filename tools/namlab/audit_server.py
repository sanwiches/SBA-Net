#!/usr/bin/env python3
"""Read-only server preflight. Python stdlib only; JSON goes to stdout."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

BASELINE = "ef0a10717683a2781c04c575b3ef1fd894b10829"
SOURCE_PATHS = (
    "core/train/make_cam.py", "core/train/make_boundary_label.py",
    "core/data/data_loader_fetch2.py", "core/data/data_loader_fetch4.py",
    "core/train/trainer_SSBANet.py", "config/config.py", "config/S-EOR.yaml",
    "core/data/transform4cv2_fetch1.py", "core/data/transform4cv2_fetch2.py",
    "core/data/transform4cv2_fetch4.py", "model/networks/resnet50_cam.py",
    "model/networks/SSBANet.py",
    "tools/run_full_prep_s_eor_normfix_tf030.py", "tools/run_boundary_s_eor_tf030.py",
)


def redact(value):
    value = re.sub(r"(https?://)[^/\s@]+@", r"\1[REDACTED]@", value)
    return re.sub(r"(?i)([?&](?:token|access_token|password|key)=)[^\s&]+", r"\1[REDACTED]", value)


def git(repo, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=30)
        return {"returncode": p.returncode,
                "stdout": redact(p.stdout.decode("utf-8", "replace").strip()),
                "stderr": redact(p.stderr.decode("utf-8", "replace").strip())}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": -1, "stdout": "", "stderr": redact(str(exc))}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def path_info(path):
    result = {"path": str(path), "lexists": os.path.lexists(path), "exists": path.exists(),
              "is_symlink": path.is_symlink(), "resolved": str(path.resolve())}
    if path.exists():
        result.update(kind="directory" if path.is_dir() else "file", bytes=path.stat().st_size)
    return result


def snapshot(root):
    """Two levels, without following links or descending into data/outputs/.git."""
    rows = []
    for child in sorted(root.iterdir()):
        if child.name == ".git":
            continue
        rows.append(path_info(child))
        if child.is_dir() and not child.is_symlink() and child.name in {"tools", "core", "config", "docs", "model"}:
            rows.extend(path_info(p) for p in sorted(child.iterdir()))
    return rows


def repo_info(repo):
    info = path_info(repo)
    if not repo.is_dir():
        return info
    queries = {
        "toplevel": ("rev-parse", "--show-toplevel"),
        "head": ("rev-parse", "HEAD"), "branch": ("branch", "--show-current"),
        "status": ("status", "--short", "--branch", "--untracked-files=normal"),
        "branches": ("branch", "-avv"), "remotes": ("remote", "-v"),
        "git_dir": ("rev-parse", "--absolute-git-dir"),
        "common_dir": ("rev-parse", "--git-common-dir"),
        "baseline_object": ("cat-file", "-e", BASELINE + "^{commit}"),
        "source_diff_from_baseline": ("diff", "--name-status", BASELINE, "--", "core", "model", "config"),
    }
    info["git"] = {key: git(repo, *args) for key, args in queries.items()}
    top = info["git"]["toplevel"]
    info["exact_repository_root"] = top["returncode"] == 0 and Path(top["stdout"]).resolve() == repo.resolve()
    return info


def source_info(repo, rel):
    path = repo / rel
    item = path_info(path)
    if not path.is_file():
        return item
    item["sha256"] = sha256(path)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig", "replace")
    # Compare bytes to frozen Git object; never import or execute project code.
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), "show", BASELINE + ":" + rel],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                           env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
        item["matches_frozen_baseline_bytes"] = (p.stdout == raw) if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        item["matches_frozen_baseline_bytes"] = None
    lines = text.splitlines()
    pattern = r"/home/|BOUNDARY_DIR|conf_.*thres|window_size|theta_|IGNORE|boundary_labels|mask_.*ground|mask_boundary|conf\[|is_background|TRAIN_SET|MEAN_STD|SELECTED_INFER_CKPT"
    item["relevant_lines"] = [{"line": i, "text": redact(s)} for i, s in enumerate(lines, 1) if re.search(pattern, s)]
    if path.suffix == ".py":
        try:
            tree = ast.parse(text)
            refs = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                           and isinstance(n.value, str) and n.value.startswith("/home/")})
            item["literal_absolute_path_references"] = [path_info(Path(p)) for p in refs]
        except SyntaxError as exc:
            item["parse_error"] = str(exc)
    return item


def artifact_info(repo, hash_large):
    manifest = repo / "docs/reproduction/20261203/run_artifacts.json"
    manifest_source = "working_tree:" + str(manifest)
    if manifest.is_file():
        prior = json.loads(manifest.read_text(encoding="utf-8-sig"))
    else:
        object_path = BASELINE + ":docs/reproduction/20261203/run_artifacts.json"
        archived = git(repo, "show", object_path)
        if archived["returncode"] != 0:
            return {"historical_manifest_missing": str(manifest), "git_object_error": archived["stderr"]}
        prior = json.loads(archived["stdout"])
        manifest_source = "git_object:" + object_path
    result = {}
    for key, record in prior.get("files", {}).items():
        rel = Path(record["path"])
        path = (repo / rel).resolve()
        if rel.is_absolute() or repo.resolve() not in path.parents:
            result[key] = {"error": "artifact path leaves repository; skipped"}
            continue
        item = path_info(path)
        item["historical_manifest_source"] = manifest_source
        item["historical_sha256"] = record.get("sha256")
        item["historical_bytes"] = record.get("size")
        if path.is_file() and (hash_large or path.stat().st_size <= 8 * 1024 * 1024):
            item["sha256"] = sha256(path)
            item["matches_historical_sha256"] = item["sha256"] == record.get("sha256")
        else:
            item["sha256"] = None
            item["hash_status"] = "missing_or_large_not_hashed; use --hash-artifacts for large files"
        result[key] = item
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default="/home/data2/XintongHu/SBA-Net")
    parser.add_argument("--hash-artifacts", action="store_true", help="Also read large weights for SHA256; no writes")
    args = parser.parse_args(argv)
    base = Path(os.path.abspath(args.base))
    report = {"schema_version": 1, "read_only": True, "network_used": False,
              "baseline_expected_commit": BASELINE, "baseline": repo_info(base),
              "audit_script_sha256": sha256(Path(__file__)),
              "runtime": {"python": sys.version, "executable": sys.executable,
                          "commands": {k: shutil.which(k) for k in ("git", "cmake", "g++", "pkg-config", "matlab")}},
              "siblings": [], "sources": {}, "errors": []}
    try:
        if base.parent.is_dir():
            report["siblings"] = [path_info(p) for p in sorted(base.parent.iterdir()) if p.is_dir() or p.is_symlink()]
        candidate = base.parent / "SBA-Net-NAMLab-CAM"
        report["proposed_sibling"] = repo_info(candidate)
        report["other_namlab_sibling"] = repo_info(base.parent / "SBA-Net-NAMLab")
        if base.is_dir():
            report["structure"] = snapshot(base)
            report["sources"] = {rel: source_info(base, rel) for rel in SOURCE_PATHS}
            report["historical_artifact_recheck"] = artifact_info(base, args.hash_artifacts)
        report["migration_verdict"] = "unresolved: compare current paths, source references, data and artifact checks; directory name alone is insufficient"
    except (OSError, ValueError, KeyError) as exc:
        report["errors"].append(redact(str(exc)))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["baseline"].get("exact_repository_root") and not report["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
