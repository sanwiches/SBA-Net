"""Synthetic validation only; these are not D2 experiment results."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import evaluate_d2 as E
import d2_visual_helpers as V


class Diagnostics(unittest.TestCase):
    def test_explicit_gpu5_selection_has_no_fallback(self):
        rows = '3, GPU-three, 24000, 0\n4, GPU-four, 24000, 0\n5, GPU-five, 24000, 0'
        self.assertEqual(E.select_gpu(rows, 'GPU-three\nGPU-four', 5), 'GPU-five')
        with self.assertRaisesRegex(RuntimeError, 'GPU5'):
            E.select_gpu(rows, 'GPU-five', 5)
        with self.assertRaisesRegex(RuntimeError, 'GPU5'):
            E.select_gpu('4, GPU-four, 24000, 0', '', 5)
        for index in (0, 1, 2, 3, 6, 7):
            with self.assertRaisesRegex(RuntimeError, 'Only physical'):
                E.select_gpu(rows, '', index)

    def test_gpu4_only_even_when_gpu3_is_free(self):
        rows = '3, GPU-three, 24000, 0\n4, GPU-four, 20000, 0'
        self.assertEqual(E.select_gpu(rows, ''), 'GPU-four')
        for occupied in ['GPU-four', 'GPU-three\nGPU-four']:
            with self.assertRaisesRegex(RuntimeError, 'GPU4'):
                E.select_gpu(rows, occupied)
        for unavailable in ['3, GPU-three, 24000, 0',
                            '4, GPU-four, 7000, 0', '4, GPU-four, 24000, 10']:
            with self.assertRaisesRegex(RuntimeError, 'GPU4'):
                E.select_gpu(unavailable, '')

    def test_empty_gt_is_not_perfect_recall(self):
        r = V.measure(np.zeros((4, 4), bool), np.zeros((4, 4), np.uint8), .5)
        self.assertIsNone(r['recall_050'])
        self.assertIsNone(r['iou_050'])
        self.assertEqual(r['fp'], 0)

    def test_saved_scale_is_not_minmax(self):
        gt = np.array([[False, True]])
        r = V.measure(gt, np.array([[64, 192]], np.uint8), .5)
        self.assertAlmostEqual(r['mae_saved'], (64 / 255 + 63 / 255) / 2)
        self.assertEqual((r['tp'], r['fp'], r['fn']), (1, 0, 0))

    def test_rgb_gt_conversion_and_shape_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(root / 'image.png')
            rgb_gt = np.zeros((2, 2, 3), np.uint8)
            rgb_gt[0, 0] = [255, 0, 0]  # Pillow luminance <128, not foreground.
            rgb_gt[1, 1] = [0, 255, 0]  # Pillow luminance >127, foreground.
            Image.fromarray(rgb_gt).save(root / 'gt.png')
            Image.fromarray(np.zeros((2, 2), np.uint8)).save(root / 'pred.png')
            paths = dict(image=root / 'image.png', gt=root / 'gt.png', prediction=root / 'pred.png')
            _, gt, _, _ = V.load_sample(paths)
            self.assertFalse(gt[0, 0])
            self.assertTrue(gt[1, 1])
            Image.fromarray(np.zeros((3, 2), np.uint8)).save(root / 'pred.png')
            with self.assertRaises(ValueError):
                V.load_sample(paths)

    def test_prediction_discovery_refuses_ambiguity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('first', 'second'):
                d = root / name
                d.mkdir()
                Image.fromarray(np.zeros((2, 2), np.uint8)).save(d / '0001.png')
            with self.assertRaisesRegex(RuntimeError, 'Several prediction sets'):
                E.discover_predictions(root, ['0001'])

    def test_protocol_refuses_wrong_completed_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / 'runs' / E.RUN
            run.mkdir(parents=True)
            (run / 'status.json').write_text(json.dumps(dict(state='complete', epoch_completed=79,
                optimizer_updates=27650, code_commit=E.CODE)))
            with self.assertRaisesRegex(RuntimeError, 'Expected completed'):
                E.validate_training(root)


class SplitManifests(unittest.TestCase):
    def test_nested_bom_windows_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'test').mkdir()
            manifest = root / 'test/test.txt'
            manifest.write_text('test\\image\\0001.jpg\n0002\n', encoding='utf-8-sig')
            evidence = E.split_inventory(root, 'test', ['0001', '0002'])
            self.assertTrue(evidence['manifest_verified'])
            self.assertEqual(evidence['manifests'][0]['sha256'], E.digest(manifest))

    def test_absent_test_list_records_inventory_without_creating_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            evidence = E.split_inventory(root, 'test', ['0001', '0002'])
            self.assertFalse(evidence['manifest_verified'])
            self.assertEqual(evidence['source'], 'existing_split_directory_inventory')
            self.assertEqual(list(root.iterdir()), [])

    def test_existing_wrong_or_duplicate_list_is_never_ignored(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'test').mkdir()
            (root / 'test/test.txt').write_text('0001\n0002\n')
            for content in ('0001\n0001\n', '0001\n0003\n'):
                (root / 'test.txt').write_text(content)
                with self.assertRaisesRegex(RuntimeError, 'duplicate, missing or extra'):
                    E.split_inventory(root, 'test', ['0001', '0002'])

    def test_required_train_or_explicit_missing_list_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, 'Missing train manifest'):
                E.split_inventory(root, 'train', ['0001'], required=True)
            with self.assertRaisesRegex(RuntimeError, 'Explicit test list'):
                E.split_inventory(root, 'test', ['0001'], explicit=root / 'missing.txt')

    def test_pair_preserves_600_1400_and_training_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for d in ('train/image', 'test/image', 'test/gt', 'out'):
                (root / d).mkdir(parents=True)
            train = ['{:04d}'.format(i) for i in range(1400)]
            test = ['{:04d}'.format(i) for i in range(1400, 2000)]
            for sid in train:
                (root / 'train/image' / (sid + '.jpg')).touch()
            for sid in test:
                (root / 'test/image' / (sid + '.jpg')).touch()
                (root / 'test/gt' / (sid + '.png')).touch()
            manifest = root / 'train.txt'
            manifest.write_text('\n'.join(train) + '\n')
            config = dict(images=str(root / 'test/image'), gt=str(root / 'test/gt'),
                out=str(root / 'out'), train_manifest_sha256=E.digest(manifest),
                s1_preds='explicit_synthetic_s1', vgg_preds='explicit_synthetic_vgg')
            E.pair(config)
            result = E.read(root / 'out/pairing.json')
            self.assertEqual((result['count'], result['train_count'], result['overlap']), (600, 1400, 0))
            self.assertFalse(result['test_manifest_verified'])
            self.assertFalse(result['official_test_manifest_identity_verified'])
            self.assertFalse((root / 'test.txt').exists())
            manifest.write_text('\n'.join(train) + '\n\n')
            with self.assertRaisesRegex(RuntimeError, 'pinned D2 training input'):
                E.pair(config)
            (root / 'test/image/1400.jpg').rename(root / 'test/image/0000.jpg')
            (root / 'test/gt/1400.png').rename(root / 'test/gt/0000.png')
            with self.assertRaisesRegex(RuntimeError, 'Train/test overlap'):
                E.pair(config)


class Archive(unittest.TestCase):
    def test_archive_retry_preserves_active_index_and_head(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / 'sanwiches/SBA-Net.git'
            remote.parent.mkdir()
            subprocess.run(['git', 'init', '--bare', '-q', str(remote)], check=True)
            repo = root / 'repo'
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            for key, value in [('user.name', 'Test'), ('user.email', 'test@example.com')]:
                subprocess.run(['git', '-C', str(repo), 'config', key, value], check=True)
            (repo / 'source.py').write_text('print("synthetic test")\n')
            subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'Synthetic test base'], check=True)
            subprocess.run(['git', '-C', str(repo), 'remote', 'add', 'origin', str(remote)], check=True)
            out = repo / 'evaluations/test_synthetic'
            (out / 'figures').mkdir(parents=True)
            E.write(out / 'status.json', dict(state='evaluated'))
            E.write(out / 'metrics.json', dict(synthetic=True))
            (out / 'README.md').write_text('Synthetic test only.\n')
            with patch.object(E, 'REPO', repo):
                before = (repo / '.git/index').read_bytes()
                head = E.git('rev-parse', 'HEAD')
                E.archive(out)
                first = E.read(out / 'sync_receipt.json')
                E.archive(out)
                second = E.read(out / 'sync_receipt.json')
                self.assertEqual(first['commit'], second['commit'])
                self.assertEqual((repo / '.git/index').read_bytes(), before)
                self.assertEqual(E.git('rev-parse', 'HEAD'), head)
                names = E.git('ls-tree', '-r', '--name-only', first['commit'])
                self.assertIn('metrics.json', names)
                self.assertNotIn('status.json', names)
                self.assertNotIn('sync_receipt.json', names)


if __name__ == '__main__':
    unittest.main()
