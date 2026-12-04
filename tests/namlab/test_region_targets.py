"""Policy tests for the isolated NAMLab target port and input/output contracts."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/namlab"))
from namlab.region_targets import decode_scribble, normalize_regions, propagate, quartile_levels
import check_region_inputs as check


class PropagationPolicyTest(unittest.TestCase):
    def sample(self):
        regions = np.tile(np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64), (2, 1))
        target = np.zeros_like(regions, dtype=np.uint8)
        valid = np.zeros_like(target)
        for row, col, label in ((0, 0, 1), (0, 2, 0), (0, 4, 1), (1, 4, 0)):
            target[row, col] = label
            valid[row, col] = 1
        return regions, target, valid

    def test_foreground_background_conflict_and_unknown_rules(self):
        regions, target, valid = self.sample()
        y, mask, stats = propagate(regions, target, valid)
        self.assertEqual(stats["foreground_only"], 1)
        self.assertEqual(stats["background_only"], 1)
        self.assertEqual(stats["conflict"], 1)
        self.assertEqual(stats["empty"], 1)
        self.assertEqual(stats["expanded_foreground"], 3)
        self.assertEqual(stats["expanded_background"], 3)
        self.assertFalse(np.any(mask[:, 4:]))
        self.assertFalse(np.any(mask * valid))
        self.assertTrue(np.all(y[mask == 0] == 0))
        self.assertTrue(np.all(y[(regions == 10) & (mask == 1)] == 1))
        self.assertTrue(np.all(y[(regions == 20) & (mask == 1)] == 0))

    def test_original_arrays_are_not_modified(self):
        args = self.sample()
        copies = [x.copy() for x in args]
        propagate(*args)
        for original, copy in zip(args, copies):
            np.testing.assert_array_equal(original, copy)

    def test_no_observations_do_not_create_background(self):
        regions, target, valid = self.sample()
        valid[:] = 0
        y, mask, stats = propagate(regions, target, valid)
        self.assertEqual(int(mask.sum()), 0)
        self.assertEqual(int(y.sum()), 0)
        self.assertEqual(stats["empty"], 4)

    def test_large_ID_permutation_preserves_membership(self):
        regions, target, valid = self.sample()
        remapped = np.empty_like(regions)
        for before, after in zip((10, 20, 30, 40), (2 ** 40 + 1, 2 ** 40, 2 ** 40 + 3, 2 ** 40 + 2)):
            remapped[regions == before] = after
        a = propagate(regions, target, valid)
        b = propagate(remapped, target, valid)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual(a[2], b[2])

    def test_exact_matlab_double_IDs_and_invalid_labels(self):
        regions, _, _ = self.sample()
        np.testing.assert_array_equal(normalize_regions(regions.astype(np.float64), regions.shape), regions)
        for invalid in (np.array([[0.5]]), np.array([[np.nan]]), np.array([[-1]]), np.array([[float(2 ** 53)]])):
            with self.assertRaises(ValueError):
                normalize_regions(invalid, invalid.shape)

    def test_quartiles_preserve_short_hierarchy_slots(self):
        self.assertEqual(quartile_levels(60), [15, 30, 45])
        self.assertEqual(quartile_levels(10), [2, 5, 7])
        self.assertEqual(quartile_levels(1), [1, 1, 1])
        for invalid in (0, -1, True, 3.5):
            with self.assertRaises(ValueError):
                quartile_levels(invalid)

    def test_scribble_decode_matches_fetch4_numeric_encoding(self):
        raw = np.array([[0, 1, 2]], dtype=np.uint8)
        decoded = np.repeat(raw[:, :, None], 3, axis=2)
        target, valid = decode_scribble(decoded)
        np.testing.assert_array_equal(target, [[0, 1, 0]])
        np.testing.assert_array_equal(valid, [[0, 1, 1]])
        bad = decoded.copy(); bad[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            decode_scribble(bad)
        with self.assertRaises(ValueError):
            decode_scribble(np.full((1, 1, 3), 255, dtype=np.uint8))

    def test_native_cell_vector_and_shape_contract(self):
        cells = np.empty((1, 3), dtype=object)
        for i in range(3):
            cells[0, i] = np.zeros((2, 3), dtype=np.int32)
        self.assertEqual(len(check.hierarchy_cells(cells, (2, 3))), 3)
        cells[0, 1] = np.zeros((3, 2), dtype=np.int32)
        with self.assertRaises(ValueError):
            check.hierarchy_cells(cells, (2, 3))
        with self.assertRaises(ValueError):
            check.hierarchy_cells(np.zeros((2, 3, 4)), (2, 3))

    def test_outputs_cannot_escape_or_replace_existing_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = check.fresh_output(root, "check_once")
            (out / "keep.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                check.fresh_output(root, "check_once")
            for name in ("../outside", "/absolute", "nested/name", "..", "nested\\name"):
                with self.assertRaises(ValueError):
                    check.fresh_output(root, name)
            self.assertEqual((out / "keep.txt").read_text(), "keep")

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV is not installed in the local interpreter")
    def test_real_nearest_resize_keeps_observed_pixels_out(self):
        import cv2
        regions, target, valid = self.sample()
        y, mask, _ = propagate(regions, target, valid)
        ys, ms = check.resize_auxiliary(cv2, [y, y, y], [mask, mask, mask], valid, 352)
        observed = cv2.resize(valid, (352, 352), interpolation=cv2.INTER_NEAREST)
        self.assertEqual(ys.shape, (3, 352, 352))
        self.assertTrue(np.isin(ys, [0, 1]).all() and np.isin(ms, [0, 1]).all())
        self.assertFalse(np.any(ms * observed[None]))


if __name__ == "__main__":
    unittest.main()
