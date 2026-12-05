"""Startup/publication guards with fake processes and no network or GPU use."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import s2_training_support as support
import control_s2_training as control
import s2_common as common
spec = importlib.util.spec_from_file_location('training_patch_test', ROOT / 'prepare_and_start_training.py')
patcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(patcher)


def gpu(occupied=False):
    return {'devices': {'returncode': 0, 'stdout': '5, GPU-five, RTX3090, {}, {}, {}\n'.format(2000 if occupied else 12, 22000 if occupied else 24246, 50 if occupied else 0)},
            'processes': {'returncode': 0, 'stdout': 'GPU-five, 42, python, 1980\n' if occupied else ''}}


class GuardTests(unittest.TestCase):
    def fixture(self):
        base = Path(tempfile.mkdtemp(prefix='s2_train_guard_'))
        root = base / common.TARGET
        for name in ('locks', 'runs', 'configs', 'provenance', 'setup_runs'):
            (root / name).mkdir(parents=True, exist_ok=True)
        (root / 'configs/train_s2.json').write_bytes((ROOT / 'configs/train_s2.json').read_bytes())
        return base, root

    def controller_mocks(self, root, busy=False, occupied=False, child=None):
        fake_fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=lambda *a: None)
        def git(folder, *args):
            if args == ('rev-parse', 'HEAD'): return 'source-commit'
            return ''
        return mock.patch.multiple(control,
            busy_lock=lambda root, name: busy and name == 'formal_training.lock',
            source_guard=lambda root: {}, verify_git_target=lambda root: None, accepted_check=lambda root: {},
            git=git, gpu_sample=lambda: gpu(occupied)), mock.patch.dict(sys.modules, {'fcntl': fake_fcntl})

    def test_active_training_is_not_duplicated(self):
        base, root = self.fixture(); out = common.fresh_run(root, 'setup_runs', 'test')
        args = types.SimpleNamespace(new_run=False, no_github=True, gpu=None)
        receipt = {}
        a, b = self.controller_mocks(root, busy=True)
        with a, b, mock.patch.object(control.subprocess, 'Popen', side_effect=AssertionError('must not spawn')):
            control.start(root, args, out, receipt)
        self.assertEqual(receipt['state'], 'already_running')

    def test_busy_gpu_does_not_spawn_training(self):
        base, root = self.fixture(); out = common.fresh_run(root, 'setup_runs', 'test')
        args = types.SimpleNamespace(new_run=False, no_github=True, gpu=None)
        receipt = {}
        a, b = self.controller_mocks(root, occupied=True)
        with a, b, mock.patch.object(control.time, 'sleep', lambda n: None), mock.patch.object(control.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=100*1024**3)), mock.patch.object(control.subprocess, 'Popen', side_effect=AssertionError('must not spawn')):
            control.start(root, args, out, receipt)
        self.assertEqual(receipt['state'], 'prepared_waiting_for_idle_gpu')

    def test_worker_exit_without_final_status_is_failure(self):
        base, root = self.fixture(); out = common.fresh_run(root, 'setup_runs', 'test')
        args = types.SimpleNamespace(new_run=False, no_github=True, gpu=None)
        receipt = {}
        a, b = self.controller_mocks(root)
        child = types.SimpleNamespace(pid=1234, poll=lambda: 1)
        with a, b, mock.patch.object(control.time, 'sleep', lambda n: None), mock.patch.object(control.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=100*1024**3)), mock.patch.object(control.subprocess, 'Popen', return_value=child):
            control.start(root, args, out, receipt)
        self.assertEqual(receipt['state'], 'failed')
        self.assertIn('without a final status', receipt['error'])

    def test_publication_rejects_weights_and_runtime_history(self):
        for path in ('assets/weights/model.pth', 'cache/private.json', 'checkpoint.pth'):
            output = '100644 blob deadbeef 10\t' + path + '\0'
            with mock.patch.object(support, 'git', return_value=output):
                with self.assertRaises(ValueError): support.safe_source_tree(Path('.'), 'HEAD')
        with mock.patch.object(support, 'git', return_value='100644 blob deadbeef 10\tdocs/说明.txt\0'):
            support.safe_source_tree(Path('.'), 'HEAD')

    def test_remote_divergence_never_force_pushes(self):
        calls = []
        def git(root, *args):
            if args == ('branch', '--show-current'): return common.BRANCH
            if args == ('remote', 'get-url', '--push', 'personal'): return common.PUSH_URL
            if args == ('remote', 'get-url', 'personal'): return common.FETCH_URL
            return 'new-head'
        def network(args, timeout=45):
            calls.append(args)
            return 'unrelated-sha\trefs/heads/' + common.BRANCH
        with mock.patch.object(support, 'git', git), mock.patch.object(support, 'network_checked', network), mock.patch.object(support, 'command', return_value={'returncode': 1}):
            with self.assertRaises(ValueError): support.push_branch(Path('.'), common.BRANCH)
        self.assertEqual(len(calls), 1)
        self.assertNotIn('push', calls[0])

    def test_patch_preserves_tested_model_and_refuses_conflicting_user_file(self):
        base, root = self.fixture()
        (root / 'src').mkdir(); (root / 'src/model.py').write_bytes(b'# tested model')
        (root / 'README.md').write_bytes(b'old readme')
        before = base / 'SBA-Net/original.py'; before.parent.mkdir(); before.write_bytes(b'untouched')
        baseline = {'files': {'src/model.py': common.file_hash(root/'src/model.py'), 'README.md': common.file_hash(root/'README.md')}}
        common.write_json(root / 'provenance/source_manifest.json', baseline)
        payload = {'README.md': b'new readme', 'new.py': b'# new training'}
        patch = {'base_manifest': baseline, 'base_commit': 'base-head', 'patch_id': 'fixture',
                 'files': {n: hashlib.sha256(v).hexdigest() for n, v in payload.items()}}
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            for name, value in payload.items(): z.writestr('payload/'+name, value)
        def git(root, *args): return 'base-head' if args == ('rev-parse','HEAD') else ''
        (root / 'new.py').write_bytes(b'user work')
        stream.seek(0)
        with zipfile.ZipFile(stream) as z, mock.patch.object(patcher, 'git', git):
            with self.assertRaises(ValueError): patcher.apply_training_patch(root, z, patch)
        self.assertEqual((root/'README.md').read_bytes(), b'old readme')
        self.assertEqual((root/'src/model.py').read_bytes(), b'# tested model')
        self.assertEqual(before.read_bytes(), b'untouched')
        (root / 'new.py').unlink(); stream.seek(0)
        with zipfile.ZipFile(stream) as z, mock.patch.object(patcher, 'git', git):
            patcher.apply_training_patch(root, z, patch)
        self.assertEqual((root/'README.md').read_bytes(), b'new readme')
        self.assertEqual((root/'src/model.py').read_bytes(), b'# tested model')
        self.assertEqual(before.read_bytes(), b'untouched')


if __name__ == '__main__':
    unittest.main(verbosity=2)
