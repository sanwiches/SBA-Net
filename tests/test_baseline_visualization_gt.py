"""Run with Python plus NumPy/Pillow; matches the recorded evaluator GT contract."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("baseline_visualizer", ROOT / "tools/diagnostics/visualize_baseline.py")
visualizer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visualizer)


class GroundTruthDecoding(unittest.TestCase):
    def decode(self, gt):
        with tempfile.TemporaryDirectory(prefix="sbanet_gt_") as directory:
            directory = Path(directory)
            paths = {k: directory / (k + ".png") for k in ("image", "gt", "prediction")}
            Image.new("RGB", gt.size).save(paths["image"])
            Image.new("L", gt.size).save(paths["prediction"])
            gt.save(paths["gt"])
            return visualizer.load_sample(paths)

    def test_unequal_rgb_channels_follow_luminance_not_any_nonzero(self):
        gt = Image.fromarray(np.array([[(255, 0, 0), (0, 255, 0), (127, 127, 127), (128, 128, 128)]], dtype=np.uint8))
        _, binary, _, info = self.decode(gt)
        np.testing.assert_array_equal(binary, [[False, True, False, True]])
        self.assertEqual(info["gt_source_mode"], "RGB")
        self.assertEqual(info["gt_intermediate_pixels"], 4)

    def test_palette_uses_colors_not_indices(self):
        gt = Image.new("P", (4, 1))
        gt.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 255, 255] + [0] * (768 - 12))
        gt.putdata([0, 1, 2, 3])
        _, binary, _, info = self.decode(gt)
        np.testing.assert_array_equal(binary, [[False, False, True, True]])
        self.assertEqual(info["gt_source_mode"], "P")

    def test_gray_threshold_boundary(self):
        _, binary, _, _ = self.decode(Image.fromarray(np.array([[0, 1, 127, 128, 254, 255]], dtype=np.uint8)))
        np.testing.assert_array_equal(binary, [[False, False, False, True, True, True]])

    def test_one_bit_mask(self):
        gt = Image.fromarray(np.array([[False, True]], dtype=bool))
        _, binary, _, _ = self.decode(gt)
        np.testing.assert_array_equal(binary, [[False, True]])

    def test_rgba_follows_recorded_convert_l_even_with_transparency(self):
        gt = Image.fromarray(np.array([[(255, 255, 255, 0), (0, 0, 0, 255)]], dtype=np.uint8))
        _, binary, _, _ = self.decode(gt)
        np.testing.assert_array_equal(binary, [[True, False]])


if __name__ == "__main__":
    unittest.main()
