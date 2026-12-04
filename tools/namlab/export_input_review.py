"""Export an existing successful diagnostic run; no model or image libraries."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "ef0a10717683a2781c04c575b3ef1fd894b10829"
FIXED_FILES = ("summary.json", "status.json", "selection.json", "per_image.json",
               "resolved_inputs.json", "original_state.json", "visuals/index.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_file(root, relative):
    require(isinstance(relative, str) and "\\" not in relative, "Expected a relative POSIX path")
    name = PurePosixPath(relative)
    require(not name.is_absolute() and name.parts and all(p not in (".", "..") for p in name.parts), "Unsafe artifact path")
    path = root
    for part in name.parts:
        path = path / part
        require(not path.is_symlink(), "Artifact path contains a symlink")
    require(root.resolve() in path.resolve().parents and path.is_file(), "Artifact is missing or leaves its run")
    return path


def export_review(project, run, output=None):
    project = Path(project).resolve()
    results = project / "results"
    require(results.is_dir() and not results.is_symlink(), "Expected an ordinary project results directory")
    run = Path(run).absolute()
    require(not run.is_symlink() and run.is_dir() and run.parent.resolve() == results.resolve(),
            "Run must be a direct directory inside this project's results")
    run = run.resolve()
    entries = {}
    for relative in FIXED_FILES:
        path = safe_file(run, relative)
        require(path.stat().st_size <= 10 * 1024 * 1024, "Review metadata exceeds 10 MiB")
        entries[relative] = path.read_bytes()
    summary = json.loads(entries["summary.json"].decode("utf-8"))
    status = json.loads(entries["status.json"].decode("utf-8"))
    resolved = json.loads(entries["resolved_inputs.json"].decode("utf-8"))
    selected = json.loads(entries["selection.json"].decode("utf-8"))
    rows = json.loads(entries["per_image.json"].decode("utf-8"))
    visuals = json.loads(entries["visuals/index.json"].decode("utf-8"))
    require(summary.get("state") == status.get("state") == "completed", "Run did not complete")
    require(summary.get("original_git_and_sources_unchanged") is True
            and summary.get("all_input_ID_sets_equal_train") is True
            and summary.get("all_sample_hierarchies_nested") is True, "Run did not pass required checks")
    for name in ("training_started", "labels_written", "cam_values_modified"):
        require(summary.get(name) is False, "Expected a diagnostic-only run: " + name)
    require(resolved.get("baseline_commit") == BASELINE, "Unexpected baseline")
    require(re.fullmatch(r"[0-9a-f]{40}", resolved.get("code_commit", "")), "Missing source run commit")
    ids = summary.get("sample_ids", [])
    require(ids and len(ids) == len(set(ids)) == summary.get("sample_images_checked"), "Invalid sample IDs")
    require(selected.get("ids") == ids, "Selection differs from summary")
    require(len(rows) == len(ids) and {row.get("id") for row in rows} == set(ids), "Per-image records differ")
    require(all(row.get("all_adjacent_pairs_nested") is True
                and row.get("region_counts_nondecreasing") is True for row in rows), "Per-image nesting failed")
    require(len(visuals) == len(ids) and {row.get("id") for row in visuals} == set(ids), "Visual index differs")
    for row in visuals:
        relative = row["path"]
        require(relative.startswith("visuals/") and relative.endswith(".png"), "Unexpected visual artifact")
        require(relative not in entries, "Duplicate visual path")
        path = safe_file(run, relative)
        require(path.stat().st_size <= 10 * 1024 * 1024, "Review image exceeds 10 MiB")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == row.get("sha256"), "Visual SHA256 mismatch: " + relative)
        entries[relative] = data
    require(sum(map(len, entries.values())) <= 50 * 1024 * 1024, "Review package exceeds 50 MiB")
    output = Path(output).absolute() if output else results / ("namlab_review_" + run.name + "_" + uuid.uuid4().hex[:8] + ".zip")
    require(output.parent.resolve() == results.resolve() and output.suffix == ".zip",
            "Output must be a new ZIP directly inside this project's results")
    require(not output.exists() and not output.is_symlink(), "Output already exists")
    manifest = {
        "schema_version": 1, "source_run": str(run), "source_run_code_commit": resolved["code_commit"],
        "baseline_commit": BASELINE, "sample_ids": ids, "visual_review_completed": False,
        "training_started": False, "labels_written": False, "cam_values_modified": False,
        "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in entries.items()}
    }
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        archive.writestr("review_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    return output, hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    path, digest = export_review(ROOT, args.run, args.output)
    print("REVIEW_ZIP:", path)
    print("ZIP_SHA256:", digest)
    print("Original run preserved; visual review is still pending.")


if __name__ == "__main__":
    main()
