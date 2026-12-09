"""Stdlib-only protocol guards and explicitly scoped GitHub synchronization."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from s2_common import (BRANCH, PUSH_URL, FETCH_URL, EXCLUDED_ROOTS, require, file_hash,
    source_guard, relative_path, within, git, verify_git_target, command, checked, write_json, now)

NETWORK_ENV = {'GIT_TERMINAL_PROMPT': '0',
               'GIT_SSH_COMMAND': 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=yes'}


def validate_protocol(p):
    expected = {'epochs': 80, 'input_size': 352, 'batch_size': 4, 'train_count': 1400,
        'steps_per_epoch': 350, 'total_optimizer_updates': 28000, 'seed': 10,
        'region_weights': [0, 0.15, 0.35], 'original_loss_weight': 1,
        'autocast': False, 'grad_scaler': True, 'num_workers': 0, 'shuffle': True,
        'drop_last': True, 'loader_generator': 'global_torch_rng_as_S1',
        'checkpoint_before_scheduler_step': True, 'primary_evaluation_epoch': 80,
        'test_based_selection': False, 'dense_gt_in_training': False,
        'automatic_evaluation': False, 'resume_supported': False}
    require(all(p.get(k) == v for k, v in expected.items()), 'Training protocol differs from the accepted S2 plan')
    require(p['optimizer'] == {'name': 'adam', 'lr': 0.0001, 'weight_decay': 0.0005}, 'Unexpected optimizer')
    require(p['lr_schedule'] == {'name': 'exponential', 'gamma': 0.9, 'step_after_epoch_start': 20}, 'Unexpected S1 scheduler')
    require(p['checkpoint_epochs'] == list(range(20, 81)), 'Preserve the S1 epoch20..80 checkpoint schedule')
    return p


def accepted_check(root):
    proof = json.loads((root / 'provenance/accepted_batch_check.json').read_text('utf-8'))
    # The inherited acceptance describes the unchanged parent model and inputs.
    # The changed loss weights need a NEW disposable check in this experiment.
    fresh = json.loads((root / 'runs/accepted_nocoarse_check.json').read_text('utf-8'))
    run = relative_path(root, fresh['check_run_relative'])
    require(run.parent == root / 'runs', 'Unexpected accepted check path')
    result = run / 'batch_check.json'
    require(result.is_file() and file_hash(result) == fresh['batch_check_sha256'], 'Accepted B4 report changed or is missing')
    batch = json.loads(result.read_text('utf-8'))
    require(batch['state'] == 'passed' and batch['optimizer_updates'] == 0 and batch['batch_size'] == 4 and
            batch['code_commit'] == git(root, 'rev-parse', 'HEAD') == fresh['source_commit'],
            'B4 acceptance does not match the current source')
    require(batch.get('region_weights') == [0, 0.15, 0.35] and
            batch.get('coarse_zero_and_weight_transfer_verified') is True,
            'The no-coarse loss recipe has not passed its own real batch check')
    validate_initial_state(proof, batch['initial_model_state_sha256'], batch['initial_parameter_sha256'])
    for key in proof['passed_checks']:
        require(batch.get(key) is True, 'Missing acceptance check: ' + key)
    for name, expected in proof['core_source_sha256'].items():
        require(file_hash(relative_path(root, name)) == expected, 'The tested model/data/loss source changed: ' + name)
    config = json.loads((root / 'configs/s2.json').read_text('utf-8'))
    require(config['original_loss_weight'] == 1 and config['region_weights'] == [0, 0.15, 0.35], 'Loss recipe changed')
    return dict(proof, **fresh)


def validate_initial_state(proof, state_hash, parameter_hash):
    require(state_hash == proof['initial_model_state_sha256'] and parameter_hash == proof['initial_parameter_sha256'],
            'Fresh training initialization differs from the accepted S2 initial state')


def safe_source_tree(root, revision):
    raw = git(root, 'ls-tree', '-rlz', revision)
    for entry in (x for x in raw.split('\0') if x):
        header, name = entry.split('\t', 1)
        mode, kind, digest, size = header.split()
        require(mode in ('100644', '100755') and kind == 'blob', 'Only ordinary source files may be synchronized')
        path = PurePosixPath(name)
        require(path.parts[0] not in EXCLUDED_ROOTS and path.suffix.lower() in ('.py', '.md', '.txt', '.json', '.yaml', '.yml', '')
                and int(size) < 2 * 1024 ** 2, 'Non-source file in Git history: ' + name)


def commit_training_sources(root):
    verify_git_target(root)
    names = ['.gitignore', 'README.md', 'src', 'configs', 'provenance', 'environment', 'docs', 'tests']
    names += sorted(p.name for p in root.glob('*.py'))
    git(root, 'add', '--', *names)
    for name in (n for n in git(root, 'diff', '--cached', '--name-only', '-z').split('\0') if n):
        p = relative_path(root, name)
        require(PurePosixPath(name).parts[0] not in EXCLUDED_ROOTS and p.is_file() and not p.is_symlink() and
                p.stat().st_size < 2 * 1024 ** 2 and p.suffix.lower() in ('.py', '.md', '.txt', '.json', '.yaml', '.yml', ''),
                'File outside source-only commit scope: ' + name)
    if git(root, 'diff', '--cached', '--name-only'):
        git(root, 'commit', '-m', 'Add audited 80-epoch Swin-S2 NAMLab training and scoped result sync')
    return git(root, 'rev-parse', 'HEAD')


def network_checked(args, timeout=45):
    result = command(args, timeout=timeout, env=NETWORK_ENV)
    require(result['returncode'] == 0, result.get('stderr', '')[-5000:] or 'GitHub synchronization failed')
    return result['stdout'].strip()


def push_branch(repo, branch):
    ref = 'refs/heads/' + branch
    require(git(repo, 'branch', '--show-current') == branch, 'Unexpected publication branch')
    require(git(repo, 'remote', 'get-url', '--push', 'personal') == PUSH_URL and
            git(repo, 'remote', 'get-url', 'personal') == FETCH_URL, 'Unexpected personal remote')
    current = git(repo, 'rev-parse', 'HEAD')
    remote = network_checked(['git', '-C', repo, 'ls-remote', '--heads', 'personal', ref], 25)
    if remote:
        previous = remote.split()[0]
        if previous == current:
            return {'state': 'up_to_date', 'branch': branch, 'commit': current}
        ancestry = command(['git', '-C', repo, 'merge-base', '--is-ancestor', previous, current])
        require(ancestry['returncode'] == 0, 'Remote branch has unrelated or unseen changes; no force push is allowed')
    network_checked(['git', '-C', repo, 'push', '--set-upstream', 'personal', 'HEAD:' + ref], 45)
    return {'state': 'synced', 'branch': branch, 'commit': current}


def sync_source(root):
    source_guard(root); verify_git_target(root); accepted_check(root)
    require(not git(root, 'status', '--porcelain=v1', '--untracked-files=no'), 'Source must be committed before synchronization')
    for revision in git(root, 'rev-list', 'HEAD').splitlines():
        safe_source_tree(root, revision)
    return push_branch(root, BRANCH)


def run_path(root, value):
    run = Path(value).resolve()
    require(run.parent == root / 'runs' and re.fullmatch(r'train_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}', run.name)
            and not run.is_symlink(), 'Unexpected S2 formal run path')
    return run


def milestone_snapshot(run, status, protocol, epoch_records, checkpoints):
    snapshot = {'schema': 1, 'updated_at': now(), 'status': status, 'protocol': protocol,
                'epochs': list(epoch_records), 'checkpoints': list(checkpoints),
                'evaluation': 'Not run; training loss is not a test SOD metric.', 'weights_uploaded': False}
    write_json(run / 'milestone_snapshot.json', snapshot)
    return snapshot


def sync_results(root, run):
    run = run_path(root, run)
    verify_git_target(root)
    snap = json.loads((run / 'milestone_snapshot.json').read_text('utf-8'))
    repo = run / 'results_git'
    require(not repo.is_symlink() and within(repo, run), 'Invalid results repository path')
    branch = 'results/swin-s2-nocoarse-' + run.name
    import fcntl
    with (run / 'results_sync.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not repo.exists():
            repo.mkdir(exist_ok=False)
            checked(['git', 'init', repo])
            git(repo, 'checkout', '-b', branch)
            git(repo, 'remote', 'add', 'personal', FETCH_URL)
            git(repo, 'remote', 'set-url', '--push', 'personal', PUSH_URL)
            for key in ('user.name', 'user.email'):
                git(repo, 'config', key, git(root, 'config', '--get', key))
        require(Path(git(repo, 'rev-parse', '--show-toplevel')).resolve() == repo.resolve(), 'Unexpected results Git root')
        files = {'summary.json': {'status': snap['status'], 'updated_at': snap['updated_at'],
                    'evaluation': snap['evaluation'], 'weights_uploaded': False},
                 'protocol.json': snap['protocol'], 'epochs.json': snap['epochs'], 'checkpoints.json': snap['checkpoints'],
                 'environment.json': json.loads((root / 'environment/runtime.json').read_text('utf-8'))}
        if (run / 'pairing.json').is_file():
            files['pairing.json'] = json.loads((run / 'pairing.json').read_text('utf-8'))
        for name, obj in files.items():
            write_json(repo / name, obj)
            require((repo / name).stat().st_size < 2 * 1024 ** 2, 'Result JSON exceeds the summary-only scope')
        git(repo, 'add', '--', *files)
        staged = [n for n in git(repo, 'diff', '--cached', '--name-only', '-z').split('\0') if n]
        require(all(n in files for n in staged), 'Unexpected staged file in results repository')
        if git(repo, 'diff', '--cached', '--name-only'):
            git(repo, 'commit', '-m', 'Record Swin-S2 training progress and checkpoint fingerprints')
        for name in (n for n in git(repo, 'ls-files', '-z').split('\0') if n):
            require(name in files, 'Unexpected file in results publication scope: ' + name)
        for revision in git(repo, 'rev-list', 'HEAD').splitlines():
            for entry in (e for e in git(repo, 'ls-tree', '-rlz', revision).split('\0') if e):
                header, name = entry.split('\t', 1)
                mode, kind, digest, size = header.split()
                require(name in files and mode == '100644' and kind == 'blob' and int(size) < 2 * 1024 ** 2, 'Results Git history contains an out-of-scope artifact')
        return push_branch(repo, branch)
