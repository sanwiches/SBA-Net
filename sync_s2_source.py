"""Manually sync the reviewed S2 source branch only; never upload data or weights."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from s2_common import (project_root, require, source_guard, verify_git_target, git,
                       checked, relative_path, within, EXCLUDED_ROOTS, BRANCH)


def main():
    root = project_root(ROOT)
    source_guard(root); verify_git_target(root)
    require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Commit source changes before syncing')
    latest = json.loads((root / 'runs/latest_check.json').read_text('utf-8'))
    require(latest['state'] == 'passed', 'A passed real S2 batch check is required before source sync')
    run = Path(latest['run']).resolve()
    require(within(run, root / 'runs') and run.parent == root / 'runs', 'Unexpected accepted batch-check path')
    check = json.loads((run / 'batch_check.json').read_text('utf-8'))
    require(check['state'] == 'passed' and check['optimizer_updates'] == 0 and
            check['code_commit'] == git(root, 'rev-parse', 'HEAD'), 'Check does not match the current source commit')
    for name in (n for n in git(root, 'ls-files', '-z').split('\0') if n):
        p = relative_path(root, name)
        require(Path(name).parts[0] not in EXCLUDED_ROOTS and p.is_file() and not p.is_symlink() and
                p.suffix.lower() in ('.py', '.md', '.txt', '.json', '.yaml', '.yml', '') and p.stat().st_size < 2 * 1024 ** 2,
                'A tracked file is outside the source-only scope: ' + name)
    ref = 'refs/heads/' + BRANCH
    remote = checked(['git', '-C', root, 'ls-remote', '--heads', 'personal', ref], timeout=30)
    current = git(root, 'rev-parse', 'HEAD')
    if remote:
        previous = remote.split()[0]
        if previous == current:
            print('Personal S2 source branch is already up to date.')
            return
        result = subprocess.run(['git', '-C', str(root), 'merge-base', '--is-ancestor', previous, current],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        require(result.returncode == 0, 'Target branch already contains unrelated or unseen changes; no push was attempted')
    print(checked(['git', '-C', root, 'push', '--set-upstream', 'personal', 'HEAD:' + ref], timeout=90))
    print('Synced source/config/dependency/provenance only. Training results and evaluation JSON are not yet available.')


if __name__ == '__main__':
    main()
