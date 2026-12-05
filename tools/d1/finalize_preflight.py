#!/usr/bin/env python3
"""Fast-forward the independent D1 source archive, preserving every frozen byte."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import uuid

ROOT = Path('/home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1')
BRANCH = 'exp/mitb1-namlab-region-20261205'
sys.dont_write_bytecode = True


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *map(str,args)], stderr=subprocess.STDOUT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tree(root, ref):
    result = {}
    for entry in git(root, 'ls-tree', '-rz', ref).split(b'\0'):
        if not entry: continue
        fields, raw_path = entry.split(b'\t',1)
        mode, kind, oid = fields.decode('ascii').split()
        name = raw_path.decode('utf-8'); p = PurePosixPath(name)
        if kind != 'blob' or mode not in ('100644','100755') or p.is_absolute() or '..' in p.parts:
            raise ValueError('Unsupported source archive entry: ' + name)
        result[name] = (mode, oid)
    return result


def safe_file(root, name):
    p = root.joinpath(*PurePosixPath(name).parts)
    if root.resolve() not in p.resolve().parents or p.is_symlink():
        raise ValueError('Path escapes the independent project: ' + name)
    current = p.parent
    while current != root:
        if current.is_symlink(): raise ValueError('Symlinked source directory: ' + name)
        current = current.parent
    return p


def json_new(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2); stream.write('\n')


def finalize(root, bundle, target):
    root = Path(root).resolve(strict=True)
    if git(root,'branch','--show-current').decode().strip() != BRANCH:
        raise ValueError('Unexpected branch; no source files changed')
    origin = git(root,'remote','get-url','origin').decode().strip()
    if origin not in ('https://github.com/sanwiches/SBA-Net.git','git@github-sbanet:sanwiches/SBA-Net.git','git@github.com:sanwiches/SBA-Net.git'):
        raise ValueError('Unexpected origin remote; retaining its configuration')
    old = git(root,'rev-parse','HEAD').decode().strip()
    if git(root,'diff','--cached','--name-only').strip():
        raise ValueError('Staged changes already exist; retaining them without alteration')
    git(root,'fetch','--no-tags',str(Path(bundle).resolve()),BRANCH)
    if git(root,'rev-parse','FETCH_HEAD').decode().strip() != target:
        raise ValueError('Offline bundle target mismatch')
    git(root,'merge-base','--is-ancestor',old,target)
    before = tree(root,old); after = tree(root,target)
    if set(before) - set(after): raise ValueError('Archive would remove existing files')
    protected = lambda p: p.startswith(('d1/','core/','config/','model/','namlab/')) or p in ('run_d1.py','evaluate_d1.py')
    if any(protected(p) and before.get(p) != after.get(p) for p in set(before)|set(after)):
        raise ValueError('Archive changes a frozen training/model implementation')
    cache = {}
    def blob(oid):
        if oid not in cache: cache[oid] = git(root,'cat-file','blob',oid)
        return cache[oid]
    def payload(name): return blob(after[name][1])
    verification = json.loads(payload('records/d1/review_20261205/verification.json'))
    for name, (_, oid) in before.items():
        file = safe_file(root,name)
        if not file.is_file(): raise ValueError('Missing tracked file: ' + name)
        actual = file.read_bytes()
        permitted_attributes = name=='.gitattributes' and actual==payload(name)
        if actual != blob(oid) and not permitted_attributes:
            raise ValueError('Real local file changes retained; stopping at: ' + name)
    untracked = git(root,'ls-files','--others','--exclude-standard','-z').split(b'\0')
    for item in filter(None,untracked):
        name = item.decode('utf-8')
        if name not in after or safe_file(root,name).read_bytes() != payload(name):
            raise ValueError('Untracked local file retained; stopping at: ' + name)
    for group, row in verification['server_runs'].items():
        for name, expected in row['report_sha256'].items():
            file = safe_file(root,'runs/d1/'+row['directory']+'/'+name)
            if sha(file.read_bytes()) != expected:
                raise ValueError('Reviewed '+group+' report differs: '+name)
    spec = importlib.util.spec_from_file_location('d1_archive_guard_'+uuid.uuid4().hex,root/'d1/common.py')
    common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
    common.base_guard(); common.model_guard()
    if common.implementation_digest() != verification['implementation_sha256']:
        raise ValueError('Current implementation differs from passed checks')
    # Validate all writes before modifying an existing file.
    for name in after:
        file = safe_file(root,name)
        if file.exists() and name not in before and file.read_bytes() != payload(name):
            raise ValueError('Existing new archive path differs: '+name)
    report_dir = root/'runs/d1'/('archive_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8])
    report_dir.mkdir(parents=True,exist_ok=False)
    result = dict(state='applying',old_commit=old,target_commit=target,training_started=False,
                  original_tracked_bytes_verified=len(before),frozen_implementation_unchanged=True)
    try:
        with common.project_lock():
            for name,(mode,oid) in after.items():
                file = safe_file(root,name); raw = payload(name)
                if file.is_file() and file.read_bytes()==raw: continue
                file.parent.mkdir(parents=True,exist_ok=True)
                if file.exists():
                    backup=report_dir/'backups'/name; backup.parent.mkdir(parents=True,exist_ok=True)
                    with backup.open('xb') as stream: stream.write(file.read_bytes())
                temporary=file.with_name(file.name+'.d1_'+uuid.uuid4().hex)
                with temporary.open('xb') as stream: stream.write(raw)
                os.replace(str(temporary),str(file))
                os.chmod(str(file),0o755 if mode=='100755' else 0o644)
            for name in after:
                if safe_file(root,name).read_bytes()!=payload(name): raise ValueError('Post-copy bytes differ: '+name)
            if git(root,'rev-parse','HEAD').decode().strip()!=old:
                raise ValueError('Branch changed concurrently; files retained')
            # Only index/branch metadata advance; no reset, checkout or source deletion.
            git(root,'read-tree',target)
            git(root,'update-ref','refs/heads/'+BRANCH,target,old)
            git(root,'update-ref','refs/remotes/origin/'+BRANCH,target)
            git(root,'config','--replace-all','remote.origin.fetch','+refs/heads/*:refs/remotes/origin/*')
            git(root,'branch','--set-upstream-to=origin/'+BRANCH)
            status=git(root,'status','--porcelain').decode('utf-8')
            if status.strip(): raise ValueError('Worktree remains dirty; retained for review: '+status)
            common.base_guard(); common.model_guard()
            if common.implementation_digest()!=verification['implementation_sha256']:
                raise ValueError('Implementation changed unexpectedly')
        result.update(state='passed',current_commit=target,git_worktree_clean=True,
                      B1_R1_reviewed_checks_preserved=True)
        print('D1_SOURCE_ARCHIVE_READY: PASS',flush=True)
    except Exception as exc:
        result.update(state='failed',error=str(exc)); raise
    finally:
        json_new(report_dir/'archive_status.json',result)
        print('RETURN_STATUS_JSON:',report_dir/'archive_status.json',flush=True)
        print('TRAINING_STARTED: NO',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--bundle',required=True)
    parser.add_argument('--target-commit',required=True)
    args=parser.parse_args()
    print('PROJECT:',ROOT,flush=True)
    print('TARGET_COMMIT:',args.target_commit,flush=True)
    if not args.apply:
        print('PLAN_ONLY: verify original bytes, preserve private environment, archive sources/checks; no training')
        return
    if sys.platform!='linux': raise RuntimeError('Apply on the existing Linux server')
    finalize(ROOT,args.bundle,args.target_commit)


if __name__=='__main__': main()
