"""Contracts for conservative regional uncertainty and frozen boundary semantics."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/namlab"))
from pseudolabel_candidates import point_seed_protection, region_ignore_candidate, native_box_mean, confidence_to_boundary


class CandidateContracts(unittest.TestCase):
    def test_point_protection_changes_only_observed_seeds(self):
        conf = np.array([[0, 255, 1], [255, 0, 255]], np.uint8)
        scribble = np.array([[1, 0, 2], [0, 0, 0]], np.uint8)
        before = conf.copy()
        np.testing.assert_array_equal(point_seed_protection(conf, scribble), [[1, 255, 0], [255, 0, 255]])
        np.testing.assert_array_equal(conf, before)

    def test_fg_region_withdraws_bg_without_inventing_fg(self):
        result, stats = region_ignore_candidate(np.zeros((1, 3), np.uint8),
            np.array([[1, 0, 0]], np.uint8), np.array([[7, 7, 7]]))
        np.testing.assert_array_equal(result, [[1, 255, 255]])
        self.assertEqual(stats["background_to_ignore_pixels"], 2)
        self.assertEqual(stats["new_confident_pixels_outside_scribbles"], 0)

    def test_bg_region_withdraws_fg_without_filling_bg(self):
        result, stats = region_ignore_candidate(np.array([[1, 1, 255]], np.uint8),
            np.array([[2, 0, 0]], np.uint8), np.array([[9, 9, 9]]))
        np.testing.assert_array_equal(result, [[0, 255, 255]])
        self.assertEqual(stats["foreground_to_ignore_pixels"], 1)

    def test_mixed_region_preserves_seeds_and_ignores_others(self):
        result, stats = region_ignore_candidate(np.array([[0, 1, 0, 1]], np.uint8),
            np.array([[1, 2, 0, 0]], np.uint8), np.full((1, 4), 81))
        np.testing.assert_array_equal(result, [[1, 0, 255, 255]])
        self.assertEqual(stats["conflict_regions"], 1)

    def test_seedless_regions_stay_unchanged(self):
        conf = np.array([[0, 255, 1]], np.uint8)
        result, stats = region_ignore_candidate(conf, np.zeros_like(conf), np.array([[3, 3, 4]]))
        np.testing.assert_array_equal(result, conf)
        self.assertEqual(stats["seedless_regions"], 2)

    def test_region_ids_have_no_semantic_meaning(self):
        conf = np.zeros((2, 2), np.uint8)
        scribble = np.array([[1, 0], [2, 0]], np.uint8)
        a, _ = region_ignore_candidate(conf, scribble, np.array([[1, 1], [2, 2]]))
        b, _ = region_ignore_candidate(conf, scribble, np.array([[90, 90], [17, 17]]))
        np.testing.assert_array_equal(a, b)

    def test_constant_boundary_maps_on_small_non_square_images(self):
        for value, expected in [(0, 0), (1, 50), (255, 200)]:
            np.testing.assert_array_equal(confidence_to_boundary(np.full((3, 7), value, np.uint8)),
                                          np.full((3, 7), expected, np.uint8))

    def test_box_mean_matches_clipped_native_windows(self):
        values = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], np.uint8)
        expected = np.empty(values.shape, np.float32)
        for y in range(3):
            for x in range(4):
                window = values[max(0, y-1):min(3, y+2), max(0, x-1):min(4, x+2)]
                expected[y, x] = np.float32(window.sum()) / np.float32(window.size)
        np.testing.assert_array_equal(native_box_mean(values, 3), expected)

    def test_unknown_pixels_are_in_denominator(self):
        result = confidence_to_boundary(np.array([[1, 255, 255]], np.uint8), window=3)
        self.assertEqual(result[0, 1], 200)

    def test_binary_boundary_has_fg_bg_but_no_fg_fg(self):
        conf = np.zeros((9, 20), np.uint8)
        conf[:, 10:] = 1
        result = confidence_to_boundary(conf, window=13)
        self.assertIn(150, np.unique(result))
        self.assertNotIn(100, np.unique(result))

    def test_invalid_codes_and_windows_fail(self):
        with self.assertRaises(ValueError):
            confidence_to_boundary(np.array([[2]], np.uint8))
        with self.assertRaises(ValueError):
            confidence_to_boundary(np.zeros((3, 3), np.uint8), window=4)


if __name__ == "__main__":
    unittest.main()
