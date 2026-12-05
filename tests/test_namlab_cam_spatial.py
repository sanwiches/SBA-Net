"""Geometry and uncertainty contracts for read-only CAM spatial inspection."""
from pathlib import Path
import sys
import unittest
import hashlib
import tempfile
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/namlab"))
from cam_spatial import spatial_statistics
import audit_cam_spatial_provenance as diagnostic


class SpatialContracts(unittest.TestCase):
    def test_non_square_peak_keeps_y_x_coordinates(self):
        cam = np.zeros((5, 6), np.float32); cam[2, 4] = 1
        result = spatial_statistics(cam)
        self.assertEqual(result["first_max_yx"], [2, 4])
        self.assertEqual(result["first_max_normalized_yx"], [.5, .8])
        self.assertEqual(result["mass_centroid_yx"], [2, 4])

    def test_zero_map_has_no_peak_centroid_or_bbox(self):
        result = spatial_statistics(np.zeros((3, 7), np.float32))
        self.assertTrue(result["all_zero"])
        for key in ("first_max_yx", "mass_centroid_yx"):
            self.assertIsNone(result[key])
        self.assertIsNone(result["thresholds"]["030"]["bbox_y0_x0_y1_x1_exclusive"])

    def test_strict_threshold_ties_match_original_argmax_rule(self):
        result = spatial_statistics(np.array([[.07, .30, .31]], np.float64))
        self.assertEqual(result["thresholds"]["030"]["pixels"], 1)
        self.assertEqual(result["thresholds"]["007"]["pixels"], 2)
        self.assertEqual(result["thresholds"]["030"]["bbox_y0_x0_y1_x1_exclusive"], [0, 2, 1, 3])

    def test_nonzero_response_need_not_support_foreground_seed(self):
        result = spatial_statistics(np.array([[1., 0.], [0., 0.]]),
                                    np.array([[0, 0], [1, 2]], np.uint8))
        self.assertEqual(result["thresholds"]["030"]["pixels"], 1)
        self.assertEqual(result["scribble_support"]["foreground"]["gt007"], 0)

    def test_no_seed_has_no_invented_seed_mean(self):
        result = spatial_statistics(np.ones((2, 3)), np.zeros((2, 3), np.uint8))
        self.assertIsNone(result["scribble_support"]["foreground"]["mean"])
        self.assertEqual(result["scribble_support"]["unannotated"]["pixels"], 6)

    def test_multiple_maxima_report_tie_count(self):
        result = spatial_statistics(np.array([[1., 1.], [0., 0.]]))
        self.assertEqual(result["max_position_count"], 2)
        self.assertEqual(result["mass_centroid_yx"], [0, .5])

    def test_small_image_top_band_and_source_unchanged(self):
        cam = np.array([[1., 0.], [0., 1.]]); before=cam.copy()
        result = spatial_statistics(cam)
        self.assertEqual(result["thresholds"]["030"]["top_5percent_rows_fraction_of_response"], .5)
        np.testing.assert_array_equal(cam, before)

    def inventory_fixture(self, root):
        checkpoint=root / "results/cam_run/checkpoints/res50_cam_attention.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"not a pickle: must only hash these bytes")
        launcher=root / "tools/run_full_prep_s_eor_normfix_tf030.py"
        launcher.parent.mkdir()
        launcher.write_text("raise RuntimeError('never execute frozen module')\nCKPT = " + repr(str(checkpoint)) + "\n", encoding="utf-8")
        return checkpoint, {"checkpoint_discovery_roots":[str(root / "results")],
            "checkpoint_relative_pattern":"*/checkpoints/res50_cam_attention.pth",
            "max_checkpoint_candidates_hashed":1}

    def test_checkpoint_inventory_never_executes_launcher_or_loads_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); checkpoint,cfg=self.inventory_fixture(root)
            with patch.object(diagnostic,"ROOT",root):
                result=diagnostic.checkpoint_inventory(cfg)
            self.assertEqual(result["candidates"][0]["sha256"],hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertFalse(result["checkpoint_loaded"])
            self.assertFalse(result["training_recipe_and_saved_CAM_binding_proven"])

    def test_checkpoint_hashing_is_bounded_and_not_a_provenance_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); checkpoint,cfg=self.inventory_fixture(root)
            other=root / "results/second/checkpoints/res50_cam_attention.pth"
            other.parent.mkdir(parents=True);other.write_bytes(b"second independent candidate")
            with patch.object(diagnostic,"ROOT",root):
                result=diagnostic.checkpoint_inventory(cfg)
            self.assertEqual(len(result["candidates"]),2)
            self.assertEqual(sum("sha256" in row for row in result["candidates"]),1)
            self.assertTrue(all(not row["used_for_saved_CAM_proven"] for row in result["candidates"]))

    def test_invalid_arrays_and_scribbles_rejected(self):
        for value in (np.array([[np.nan]]), np.array([[-1.]]), np.ones((1, 1, 1))):
            with self.assertRaises(ValueError): spatial_statistics(value)
        with self.assertRaises(ValueError):
            spatial_statistics(np.ones((2, 3)), np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
