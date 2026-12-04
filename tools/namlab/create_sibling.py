#!/usr/bin/env python3
"""Plan an independent sibling clone; mutations require --apply and exact SHAs."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from audit_server import BASELINE, git

REMOTE = "https://github.com/sanwiches/SBA-Net.git"
BRANCH = "experiment/namlab-pseudolabel-20261204"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def checked(repo, *args):
    r = git(repo, *args)
    require(r["returncode"] == 0, r["stderr"] or "Git command failed")
    return r["stdout"]


def validate(base_arg, destination_arg, expected_head):
    base = Path(os.path.abspath(base_arg))
    dest = Path(os.path.abspath(destination_arg))
    require(base.is_dir(), "Baseline directory missing; inspect migration first")
    require(base == base.resolve(), "Baseline path contains a symlink; inspect its actual parent before creating a sibling")
    require(re.fullmatch(r"[0-9a-f]{40}", expected_head or ""), "Supply the complete current baseline HEAD from the server audit")
    top = Path(checked(base, "rev-parse", "--show-toplevel")).resolve()
    require(top == base, "Baseline argument is not the repository root")
    require(checked(base, "rev-parse", "HEAD") == expected_head, "Baseline HEAD changed; audit again")
    require(dest.parent == base.parent and dest != base, "Destination must be a distinct direct sibling, never nested")
    require(dest.parent == dest.parent.resolve(), "Destination parent contains a symlink")
    require(not os.path.lexists(dest), "Destination already exists, including a possible dangling symlink; nothing overwritten")
    parent_repo = git(base.parent, "rev-parse", "--show-toplevel")
    require(parent_repo["returncode"] != 0, "Parent belongs to another Git repository; independent layout needs review")
    return base, dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--expected-base-head", required=True)
    parser.add_argument("--experiment-commit", help="Exact published experiment commit; required for --apply")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    base, dest = validate(args.base, args.destination, args.expected_base_head)
    status_before = checked(base, "status", "--porcelain=v1", "--untracked-files=all")
    print(json.dumps({"mode": "apply" if args.apply else "dry_run", "baseline": str(base),
                      "baseline_head": args.expected_base_head, "destination": str(dest),
                      "remote": REMOTE, "branch": BRANCH, "experiment_commit": args.experiment_commit,
                      "baseline_has_local_changes": bool(status_before),
                      "data_links_created": False, "training_started": False}, ensure_ascii=False, indent=2))
    if not args.apply:
        return 0
    require(re.fullmatch(r"[0-9a-f]{40}", args.experiment_commit or ""), "--apply requires the exact published experiment commit")
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    remote = subprocess.run(["git", "ls-remote", REMOTE, "refs/heads/" + BRANCH],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=60)
    lines = remote.stdout.decode().splitlines()
    require(len(lines) == 1 and lines[0].split()[0] == args.experiment_commit, "Remote branch changed or missing; inspect before cloning")
    # Recheck immediately before the first filesystem mutation. Clone never copies the live dirty tree.
    validate(args.base, args.destination, args.expected_base_head)
    subprocess.run(["git", "clone", "--filter=blob:none", "--single-branch", "--branch", BRANCH, "--", REMOTE, str(dest)],
                   check=True, env=env)
    require(checked(dest, "rev-parse", "HEAD") == args.experiment_commit, "Remote moved during clone; inspect new directory; it is retained")
    checked(dest, "merge-base", "--is-ancestor", BASELINE, "HEAD")
    checked(dest, "diff", "--exit-code", BASELINE, "HEAD", "--", "core", "model", "config/config.py", "config/S-EOR.yaml")
    require(checked(base, "rev-parse", "HEAD") == args.expected_base_head, "Baseline changed concurrently; inspect it")
    require(checked(base, "status", "--porcelain=v1", "--untracked-files=all") == status_before,
            "Baseline working-tree status changed concurrently; inspect it")
    print("SIBLING_CLONE_VERIFIED: " + str(dest))
    print("No datasets, CAM, weights or training outputs have been created.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit("STOPPED: " + str(exc))
