"""Publish compact training milestones on an independent results worktree/branch."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


class ResultPublisher:
    def __init__(self, project, pair, enabled=True):
        self.project, self.pair, self.enabled = Path(project).resolve(), Path(pair).resolve(), enabled
        if self.pair.parent != self.project / "runs" or not self.pair.name.startswith("train_pair_"):
            raise ValueError("Result publication requires an isolated formal pair under project/runs")
        self.tree = self.pair / "result_git"
        self.branch = "results/namlab_" + self.pair.name
        self.remote = "personal"
        self.state_path = self.pair / "git_sync.json"

    def git(self, directory, *args):
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never",
                   GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=15")
        result = subprocess.run(["git", "-C", str(directory), *args], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace").strip() or "Git operation failed")
        return result.stdout.decode("utf-8", "replace").strip()

    def selected_files(self):
        relative = ["protocol.json", "gpu_selection.json", "pair_summary.json", "launcher_failure.json"]
        relative += [group + "/" + name for group in ("B1", "R1") for name in
                     ("config.json", "status.json", "epochs.jsonl", "checkpoints.json", "summary.json", "failure.json", "git_states.json")]
        return [name for name in relative if (self.pair / name).is_file()]

    def publish(self, event):
        if not self.enabled:
            return {"enabled": False}
        state = {"enabled": True, "event": event, "branch": self.branch, "worktree": str(self.tree), "push_verified": False}
        try:
            if not (self.tree / ".git").exists():
                if self.tree.exists():
                    raise ValueError("Results worktree path already exists without Git metadata")
                source = json.loads((self.pair / "protocol.json").read_text(encoding="utf-8"))["code_commit"]
                self.git(self.project, "worktree", "add", "-b", self.branch, str(self.tree), source)
            if self.git(self.tree, "branch", "--show-current") != self.branch:
                raise ValueError("Results worktree is on an unexpected branch")
            destination = self.tree / "records/namlab" / self.pair.name
            prefix = destination.relative_to(self.tree).as_posix() + "/"
            staged = self.git(self.tree, "diff", "--cached", "--name-only").splitlines()
            if any(not name.startswith(prefix) for name in staged):
                raise ValueError("Results worktree contains unrelated staged changes")
            destination.mkdir(parents=True, exist_ok=True)
            selected, skipped = [], []
            for relative in self.selected_files():
                source = self.pair / relative
                if source.is_symlink() or source.stat().st_size > 8 * 1024 * 1024:
                    skipped.append(relative); continue
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                selected.append(relative)
            (destination / "milestone.json").write_text(json.dumps({"event": event, "run_directory": str(self.pair),
                "source_code_commit": json.loads((self.pair / "protocol.json").read_text(encoding="utf-8"))["code_commit"],
                "included": selected, "skipped": skipped,
                "policy": "No checkpoints, full step traces, datasets, predictions or credentials"}, indent=2) + "\n", encoding="utf-8")
            relative_destination = destination.relative_to(self.tree).as_posix()
            self.git(self.tree, "add", "--", relative_destination)
            if self.git(self.tree, "diff", "--cached", "--name-only"):
                self.git(self.tree, "-c", "user.name=sanwiches", "-c", "user.email=184590459+sanwiches@users.noreply.github.com",
                         "commit", "-m", "Record NAMLab training milestone: " + event)
            commit = self.git(self.tree, "rev-parse", "HEAD")
            state["local_commit"] = commit
            self.git(self.tree, "push", self.remote, "HEAD:refs/heads/" + self.branch)
            remote = self.git(self.tree, "ls-remote", self.remote, "refs/heads/" + self.branch)
            if remote.split()[:1] != [commit]:
                raise RuntimeError("Remote result branch did not read back to local commit")
            state["push_verified"] = True
            print("RESULT_GIT_VERIFIED:", event, commit, self.branch, flush=True)
        except Exception as exc:
            state["error"] = type(exc).__name__ + ": " + str(exc)
            state["retry_command"] = shlex.join([os.sys.executable, "-B", str(self.project / "tools/namlab/train_pair.py"), "--publish-only", str(self.pair)])
            print("RESULT_GIT_PENDING:", state["error"], "RETRY:", state["retry_command"], flush=True)
        self.state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        with (self.pair / "git_sync_history.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps(state) + "\n")
        return state
