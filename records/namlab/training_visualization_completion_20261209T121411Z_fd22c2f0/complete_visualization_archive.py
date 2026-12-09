#!/usr/bin/env python3
"""Finish an existing NAMLab archive without changing or regenerating its files.

Standard library only, Python >=3.8. Adds a separate timestamped completion record.
Preserves the real Git index, tracked working files, current branch and old archive.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import uuid

SECRET = re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|AKIA[A-Z0-9]{16}|https?://[^\s/]+:[^\s/@]+@")
SUFFIXES = {".jpg", ".jpeg", ".png", ".csv", ".json", ".jsonl", ".md", ".txt", ".py", ".sh", ".svg", ".sha256"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(root, *args, env=None, binary=False):
    call_env = os.environ.copy()
    call_env.update({"GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"})
    if env:
        call_env.update(env)
    p = subprocess.run(["git", "-C", str(root)] + list(args), env=call_env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       timeout=1800 if args and args[0] == "push" else 180)
    require(p.returncode == 0, "git " + " ".join(args[:3]) + ": " + (p.stdout + p.stderr).decode("utf-8", "replace"))
    return p.stdout if binary else p.stdout.decode("utf-8", "replace").strip()


def state(root):
    return {"head": git(root, "rev-parse", "HEAD"), "branch": git(root, "branch", "--show-current"),
            "staged_sha256": hashlib.sha256(git(root, "diff", "--cached", "--binary", binary=True)).hexdigest(),
            "working_diff_sha256": hashlib.sha256(git(root, "diff", "--binary", binary=True)).hexdigest()}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def inventory(directory):
    require(directory.is_dir() and not directory.is_symlink(), "Missing or symlinked archive directory")
    files = []
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "Refusing symlink: " + str(p))
        if p.is_file():
            require(p.suffix.lower() in SUFFIXES or p.name == ".gitattributes", "Unexpected file type: " + str(p))
            require(p.stat().st_size < 20 * 1024 ** 2, "Unexpected large file: " + str(p))
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                require(not SECRET.search(p.read_bytes()), "Possible credential: " + str(p))
            files.append(p)
    require(sum(p.stat().st_size for p in files) < 512 * 1024 ** 2, "Archive exceeds 512 MiB")
    return files


def verify_manifest(directory):
    manifest = directory / "manifest.sha256"
    files = inventory(directory)
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        relative = PurePosixPath(name)
        require(re.fullmatch(r"[0-9a-f]{64}", digest) is not None, "Invalid manifest hash")
        require(not relative.is_absolute() and ".." not in relative.parts and "\\" not in name
                and ":" not in name and name not in expected, "Unsafe or duplicate manifest path")
        p = directory.joinpath(*relative.parts)
        require(p.is_file() and not p.is_symlink() and sha(p) == digest, "Manifest mismatch: " + name)
        expected[name] = digest
    require(set(expected) == {p.relative_to(directory).as_posix() for p in files if p != manifest}, "Manifest file set mismatch")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--expect-images", type=int, default=1400)
    parser.add_argument("--remote", default="personal")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    require(Path(git(root, "rev-parse", "--show-toplevel")).resolve() == root, "Not repository root")
    before = state(root)
    remote = git(root, "remote", "get-url", "--push", args.remote)
    require(re.fullmatch(r"(?:https://github\.com/|git@(?:github\.com|github-sbanet):)sanwiches/SBA-Net(?:\.git)?/?", remote) is not None, "Unexpected GitHub remote")
    raw_archive = args.archive if args.archive.is_absolute() else root / args.archive
    require(not raw_archive.is_symlink(), "Refusing archive symlink")
    archive = raw_archive.resolve()
    require(archive.parent == root / "records/namlab" and archive.name.startswith("training_visualization_analysis_"), "Archive outside intended records directory")
    require(read_json(archive / "git_before.json") == before, "Source HEAD, staged changes or tracked files changed since initial analysis")
    relative = archive.relative_to(root).as_posix()
    require(not git(root, "ls-tree", "-r", "--name-only", "HEAD", "--", relative), "Archive is already tracked at current HEAD")
    print("SOURCE_HEAD:", before["head"], "BRANCH:", before["branch"], "REMOTE:", remote, flush=True)
    files = verify_manifest(archive)
    summary = read_json(archive / "summary.json")
    integrity = read_json(archive / "integrity.json")
    require(summary["images"] == args.expect_images and integrity["state"] == "passed", "Incomplete analysis")
    require(len(list((archive / "all_cases").glob("*.jpg"))) == args.expect_images, "Panel count mismatch")
    print("ARCHIVE_MANIFEST: PASS ({} files)".format(len(files)), flush=True)
    inputs = read_json(archive / "input_manifest.json")
    missing_temporary_scripts = []
    for item in inputs:
        p = Path(item["path"])
        require(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is not None, "Invalid input manifest hash")
        if p.is_file():
            require(not p.is_symlink() and sha(p) == item["sha256"], "Source input changed: " + str(p))
        else:
            archived_script = archive / "scripts" / p.name
            require(p.parent == Path(tempfile.gettempdir()) and p.name.startswith("namlab_visualization_")
                    and p.suffix == ".py" and archived_script.is_file()
                    and sha(archived_script) == item["sha256"], "Missing original input: " + str(p))
            missing_temporary_scripts.append(str(p))
    print("SOURCE_INPUT_HASHES: PASS ({} inputs)".format(len(inputs)), flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    completion = root / ("records/namlab/training_visualization_completion_" + stamp)
    completion.mkdir(parents=True, exist_ok=False)
    (completion / ".gitattributes").write_bytes(b"* -text -filter\n")
    script = completion / "complete_visualization_archive.py"
    shutil.copyfile(str(Path(__file__).resolve()), str(script))
    write_json(completion / "verification.json", {"archive": relative, "source_git_state": before,
        "archive_manifest_verified": True, "source_inputs_verified": len(inputs),
        "missing_temporary_runner_verified_from_archived_copy": missing_temporary_scripts,
        "historical_snapshots_preserved_byte_for_byte": True,
        "format_check_scope": "Generated top-level analysis files and new completion script; copied historical snapshots excluded",
        "original_failure": "prior_test600/ANALYSIS.md: new blank line at EOF",
        "existing_analysis_regenerated": False})
    note = """# Existing NAMLab archive completion

The initial run produced the full aggregate analysis and 1400 image copies, then
stopped before commit because a copied historical report had a blank line at EOF.
This completion rechecks every archived file and original input hash, preserves
all previous bytes, and adds this separate timestamped completion record.
Formatting checks apply to newly generated files; historical snapshots retain
their exact original formatting. No analysis, images, region labels or models
are regenerated. The original real Git index and current branch are preserved.
The old archive's manifest covers all its files except the manifest itself.
This directory has a separate manifest with the same convention.
"""
    with (completion / "README.md").open("x", encoding="utf-8", newline="\n") as f:
        f.write(note)
    completion_files = inventory(completion)
    with (completion / "manifest.sha256").open("x", encoding="utf-8", newline="\n") as f:
        for p in completion_files:
            f.write(sha(p) + "  " + p.relative_to(completion).as_posix() + "\n")
    completion_files = verify_manifest(completion)
    paths = [relative, completion.relative_to(root).as_posix()]
    with tempfile.TemporaryDirectory(prefix="namlab_completion_index_") as temporary:
        env = {"GIT_INDEX_FILE": str(Path(temporary) / "index")}
        git(root, "read-tree", before["head"], env=env)
        git(root, "add", "--", *paths, env=env)
        strict_paths = [p.relative_to(root).as_posix() for p in archive.iterdir()
                        if p.is_file() and p.name != "source_statistics.csv"]
        strict_paths.extend(p.relative_to(root).as_posix() for p in completion_files)
        git(root, "-c", "core.whitespace=blank-at-eol,blank-at-eof,space-before-tab,cr-at-eol",
            "diff", "--cached", "--check", "--", *strict_paths, env=env)
        changed = set(filter(None, git(root, "diff", "--cached", "--name-only", "-z", before["head"], env=env, binary=True).decode("utf-8").split("\0")))
        require(changed == {p.relative_to(root).as_posix() for p in files + completion_files}, "Staged path allowlist mismatch")
        require(state(root) == before, "Real Git state changed")
        git(root, "var", "GIT_AUTHOR_IDENT")
        tree = git(root, "write-tree", env=env)
        commit = git(root, "commit-tree", tree, "-p", before["head"], "-m", "Archive frozen NAMLab visualization analysis with preserved historical snapshots " + stamp, env=env)
    branch = "results/namlab_training_visualization_" + stamp
    git(root, "update-ref", "refs/heads/" + branch, commit, "0" * len(commit))
    require(state(root) == before, "Original HEAD, index or working files changed")
    retry = "git push {} {}:refs/heads/{}".format(args.remote, commit, branch)
    receipt = {"archive": relative, "completion_record": paths[1], "commit": commit,
               "remote": args.remote, "branch": branch, "remote_verified": False}
    receipt_path = root / ("runs/namlab_visualization_completion_receipt_" + stamp + ".json")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    print("COMMIT_SHA:", commit, "\nPUSH_COMMAND:", retry, flush=True)
    if args.push:
        try:
            require(not git(root, "ls-remote", "--heads", args.remote, "refs/heads/" + branch), "Remote branch already exists")
            print(git(root, "push", args.remote, commit + ":refs/heads/" + branch), flush=True)
            remote_line = git(root, "ls-remote", "--heads", args.remote, "refs/heads/" + branch)
            require(bool(remote_line) and remote_line.split()[0] == commit, "Remote commit verification failed")
            receipt["remote_verified"] = True
            receipt["url"] = "https://github.com/sanwiches/SBA-Net/tree/" + branch + "/" + relative
        except Exception:
            write_json(receipt_path, receipt)
            print("Push unverified; commit retained. Retry:\n" + retry, flush=True)
            raise
    write_json(receipt_path, receipt)
    require(state(root) == before, "Original Git state changed")
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)
    print("RECEIPT:", receipt_path, flush=True)


if __name__ == "__main__":
    main()
