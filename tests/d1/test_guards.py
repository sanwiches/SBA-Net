import ast
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from d1 import common
from d1.prepare import import_model


class GuardTests(unittest.TestCase):
    def test_frozen_configs_only_allow_paired_weight_change(self):
        b = common.config(ROOT / 'configs/d1/control.json')
        r = common.config(ROOT / 'configs/d1/region.json')
        b.pop('group'); r.pop('group'); b.pop('region_weights'); r.pop('region_weights')
        self.assertEqual(b, r)

    def test_base_files_are_unchanged(self):
        self.assertEqual(common.base_guard()['base_commit'], '67c0ccf1af191c4d7f3a1e0a3759dbb602e5b5ba')

    def test_output_path_cannot_escape_or_reuse_parent(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in ('../escape', '.'):
                with self.assertRaises(ValueError): common.safe_child(temp, name)

    def test_source_capture_preserves_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / 'original'
            entry = source / 'model/networks/SSBANet_MiT_B1.py'; entry.parent.mkdir(parents=True)
            entry.write_text('class SSBANet_MiT_B1:\n    def __init__(self, pretrained_path): pass\n')
            original = entry.read_bytes()
            dest = root / 'new/vendor'; lock = root / 'new/lock.json'
            result = import_model(source, dest, lock)
            self.assertEqual(entry.read_bytes(), original)
            self.assertEqual((dest / result['entry']).read_bytes(), original)
            with self.assertRaises(FileExistsError): import_model(source, dest, lock)

    def test_source_capture_rejects_unknown_model_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); entry = root / 'source/model/networks/SSBANet_MiT_B1.py'
            entry.parent.mkdir(parents=True); entry.write_text('class SomeOtherModel: pass')
            with self.assertRaises(ValueError): import_model(root / 'source', root / 'new', root / 'lock.json')
            self.assertFalse((root / 'new').exists())

    def test_GPU_requires_single_UUID_and_rejects_excluded_or_busy(self):
        with mock.patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '0'}):
            with self.assertRaises(RuntimeError): common.gpu_guard()
        for row, apps in [('2, GPU-test, 24000, 0\n', ''), ('1, GPU-test, 24000, 0\n', 'GPU-test, 123\n'),
                          ('1, GPU-test, 10000, 0\n', ''), ('1, GPU-test, 24000, 20\n', '')]:
            with mock.patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': 'GPU-test'}), mock.patch.object(common.subprocess, 'check_output', side_effect=[row, apps]):
                with self.assertRaises(RuntimeError): common.gpu_guard()

    def test_GPU_accepts_idle_authorized_UUID(self):
        with mock.patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': 'GPU-test'}), mock.patch.object(common.subprocess, 'check_output', side_effect=['1, GPU-test, 24000, 0\n', '']):
            self.assertEqual(common.gpu_guard()['index'], 1)

    def test_project_lock_rejects_overlap_and_releases_only_its_own_file(self):
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(common, 'ROOT', Path(temp)):
            with common.project_lock():
                with self.assertRaises(RuntimeError):
                    with common.project_lock(): pass
            self.assertFalse((Path(temp)/'runs/d1/.active.lock').exists())

    def test_new_code_supports_server_Python38_syntax(self):
        for file in (ROOT / 'd1').glob('*.py'):
            ast.parse(file.read_text(encoding='utf-8'), feature_version=(3, 8))


if __name__ == '__main__': unittest.main()
