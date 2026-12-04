"""Contract checks for diagnostic-only NAMLab input inspection."""
import ast
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/namlab"))
from region_checks import normalize_regions, scalar_labels, hierarchy_cells, region_statistics, nesting_statistics
from check_pseudolabel_inputs import equal_ids, fresh_output


class HierarchyContracts(unittest.TestCase):
    def test_integer_double_labels_keep_native_non_square_coordinates(self):
        region = np.array([[3., 3., 80.], [3., 80., 80.]])
        result = normalize_regions(region, (2, 3))
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, region)
        with self.assertRaises(ValueError):
            normalize_regions(region.T, (2, 3))

    def test_invalid_region_numbers_are_rejected(self):
        for value in (np.array([[0.5]]), np.array([[-1]]), np.array([[np.nan]]),
                      np.array([[np.inf]]), np.array([[float(2 ** 53)]]),
                      np.array([[2 ** 63]], dtype=np.uint64), np.array([[True]])):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_regions(value, (1, 1))

    def test_scribble_channels_and_uncertain_codes_remain_distinct(self):
        raw = np.array([[0, 1, 2]], dtype=np.uint8)
        decoded = np.repeat(raw[:, :, None], 3, axis=2)
        np.testing.assert_array_equal(scalar_labels(decoded, [0, 1, 2], "scribble"), raw)
        decoded[0, 0, 1] = 1
        with self.assertRaises(ValueError):
            scalar_labels(decoded, [0, 1, 2], "scribble")
        wrong = np.full((1, 1, 3), 200, dtype=np.uint8)
        with self.assertRaises(ValueError):
            scalar_labels(wrong, [0, 1, 255], "confidence")

    def test_region_ids_do_not_assign_semantics_or_change_inputs(self):
        regions = np.array([[99, 99, 700], [99, 99, 700]])
        scribble = np.array([[1, 2, 0], [0, 0, 0]], dtype=np.uint8)
        conf = np.array([[1, 0, 255], [255, 255, 255]], dtype=np.uint8)
        before = [a.copy() for a in (regions, scribble, conf)]
        report = region_statistics(regions, scribble, conf)
        self.assertEqual(report["regions"], 2)
        self.assertEqual(report["scribble_conflict_regions"], 1)
        self.assertEqual(report["scribble_empty_regions"], 1)
        self.assertEqual(report["pixels_in_conflict_regions"], 4)
        self.assertEqual(report["cam_conf_mixed_regions"], 1)
        for value, prior in zip((regions, scribble, conf), before):
            np.testing.assert_array_equal(value, prior)

    def test_valid_nesting_accepts_arbitrary_relabeling(self):
        coarse = np.array([[42, 42, 9], [42, 42, 9]])
        fine = np.array([[5, 8, 11], [5, 8, 11]])
        self.assertTrue(nesting_statistics(coarse, fine)["nested"])
        equivalent = np.array([[7, 7, 20], [7, 7, 20]])
        self.assertTrue(nesting_statistics(coarse, equivalent)["nested"])

    def test_equal_region_counts_do_not_prove_nesting(self):
        coarse = np.array([[1, 1], [2, 2]])
        crossed = np.array([[3, 4], [3, 4]])
        report = nesting_statistics(coarse, crossed)
        self.assertFalse(report["nested"])
        self.assertEqual(report["violating_fine_regions"], 2)
        self.assertEqual(report["pixels_in_violating_regions"], 4)

    def test_mat_cell_contract_rejects_wrong_shape_or_layout(self):
        cells = np.empty((1, 2), dtype=object)
        cells[0, 0] = np.zeros((2, 3))
        cells[0, 1] = np.ones((2, 3))
        self.assertEqual(len(hierarchy_cells(cells, (2, 3))), 2)
        with self.assertRaises(ValueError):
            hierarchy_cells(cells, (3, 2))
        with self.assertRaises(ValueError):
            hierarchy_cells(np.empty((2, 2), dtype=object), (2, 3))

    def test_id_mismatch_stops_without_filling_missing_samples(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            equal_ids({"a": Path("a")}, ["a", "b"], "regions")

    def test_output_is_fresh_and_cannot_leave_results(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            out = fresh_output(root, "test")
            self.assertEqual(out, root / "results/test")
            with self.assertRaises(FileExistsError):
                fresh_output(root, "test")
            for name in ("../old", ".", "/tmp/old", "sub/old"):
                with self.assertRaises(ValueError):
                    fresh_output(root, name)

    def test_tools_parse_as_python38(self):
        for name in ("region_checks.py", "check_pseudolabel_inputs.py"):
            text = (ROOT / "tools/namlab" / name).read_text(encoding="utf-8")
            ast.parse(text, feature_version=(3, 8))


if __name__ == "__main__":
    unittest.main()
