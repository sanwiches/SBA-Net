"""Semantic quality and frozen CAM/CRF replay contracts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/namlab"))
from cam_diagnostics import (foreground_quality, describe_cam, threshold_indices,
                             combine_confidence, frozen_crf_callable)


class CamDiagnosticContracts(unittest.TestCase):
    def test_all_background_foreground_scribble_is_a_quality_warning(self):
        scribble = np.array([[1, 0], [2, 0]], dtype=np.uint8)
        confidence = np.zeros((2, 2), dtype=np.uint8)
        boundary = confidence.copy()
        before = [a.copy() for a in (scribble, confidence, boundary)]
        report = foreground_quality(scribble, confidence, boundary)
        self.assertTrue(report["all_foreground_seeds_confident_background"])
        self.assertTrue(report["foreground_seed_present_but_no_foreground_response"])
        self.assertEqual(report["foreground_seed_as_confident_background"], 1)
        for array, old in zip((scribble, confidence, boundary), before):
            np.testing.assert_array_equal(array, old)

    def test_uncertainty_is_not_confident_background(self):
        scribble = np.array([[1, 2]], dtype=np.uint8)
        report = foreground_quality(scribble, np.array([[255, 0]], dtype=np.uint8), np.zeros((1, 2), np.uint8))
        self.assertFalse(report["all_foreground_seeds_confident_background"])
        self.assertEqual(report["foreground_seed_as_uncertain"], 1)
        self.assertEqual(report["foreground_seed_as_confident_background"], 0)

    def test_unannotated_is_not_a_background_ground_truth_claim(self):
        empty = np.zeros((2, 3), np.uint8)
        report = foreground_quality(empty, empty, empty)
        self.assertTrue(report["unannotated"])
        self.assertFalse(report["foreground_seed_present_but_no_foreground_response"])
        self.assertFalse(report["all_foreground_seeds_confident_background"])

    def test_consistent_foreground_does_not_raise_all_background_flag(self):
        s = np.array([[1, 2]], np.uint8)
        c = np.array([[1, 0]], np.uint8)
        report = foreground_quality(s, c, np.array([[150, 0]], np.uint8))
        self.assertEqual(report["foreground_seed_as_foreground"], 1)
        self.assertFalse(report["all_foreground_seeds_confident_background"])

    def test_zero_cam_and_original_threshold_ties_are_distinguished(self):
        cams = np.zeros((1, 2, 2), np.float32)
        report, keys, values = describe_cam({"keys": np.array([4]), "high_res": cams, "is_background": False}, (2, 2))
        self.assertTrue(report["high_res_all_zero"])
        self.assertFalse(report["is_background"])
        np.testing.assert_array_equal(threshold_indices(values, .30), np.zeros((2, 2)))
        values = np.array([[[.30, .31]]], np.float64)
        np.testing.assert_array_equal(threshold_indices(values, .30), [[0, 1]])

    def test_background_flag_does_not_need_nonempty_cam_shape(self):
        report, keys, cams = describe_cam({"keys": np.array([], dtype=np.int64),
            "high_res": np.empty((0, 0, 0), np.float32), "is_background": True}, (10, 20))
        self.assertTrue(report["background_payload_empty"])
        self.assertEqual(keys.size, 0)

    def test_bad_cam_native_shape_and_nonfinite_values_stop(self):
        for values in (np.zeros((1, 3, 2)), np.full((1, 2, 3), np.nan)):
            with self.assertRaises(ValueError):
                describe_cam({"keys": np.array([0]), "high_res": values}, (2, 3))

    def test_original_confidence_combination_preserves_ignore(self):
        fg = np.array([[0, 1], [0, 0]])
        bg = np.array([[0, 1], [1, 0]])
        combined = combine_confidence(np.array([3]), fg, bg)
        np.testing.assert_array_equal(combined, [[0, 1], [255, 0]])

    def test_only_frozen_crf_function_executes_not_module_imports(self):
        calls = {}
        class Dense:
            def __init__(self, w, h, n):
                calls["shape"] = (w, h, n)
            def setUnaryEnergy(self, unary):
                calls["unary"] = unary
            def addPairwiseGaussian(self, **kwargs):
                calls["gaussian"] = kwargs
            def addPairwiseBilateral(self, **kwargs):
                calls["bilateral"] = {k: v for k, v in kwargs.items() if k != "rgbim"}
            def inference(self, t):
                calls["iterations"] = t
                return [[.1] * 4, [.9] * 4]
        def unary(labels, n, **kwargs):
            calls["unary_options"] = kwargs
            return "fixture unary"
        source = "raise RuntimeError('module top level must not execute')\n" + (ROOT / "core/libs/imutils.py").read_text(encoding="utf-8-sig")
        function = frozen_crf_callable(source, SimpleNamespace(DenseCRF2D=Dense), unary)
        result = function(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), np.int64), n_labels=2)
        np.testing.assert_array_equal(result, np.ones((2, 2)))
        self.assertEqual(calls["gaussian"], {"sxy": 3, "compat": 3})
        self.assertEqual(calls["bilateral"], {"sxy": 50, "srgb": 5, "compat": 10})
        self.assertEqual(calls["unary_options"], {"gt_prob": .7, "zero_unsure": False})
        self.assertEqual(calls["iterations"], 10)


if __name__ == "__main__":
    unittest.main()
