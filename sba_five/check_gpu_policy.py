"""Regression checks for the user-authorized GPU selection."""
import os
import unittest
from unittest.mock import patch
import gpu


class GPUSelectionTests(unittest.TestCase):
    def query(self, apps="", used=12, util=0, bus="00000000:3F:00.0", index=6):
        return ["0, GPU-BUSY, 00000000:1A:00.0, 0, 24576, 0\n"
                "{}, GPU-SIX, {}, {}, 24564, {}\n".format(index,bus,used,util), apps]

    def test_only_six_selected_even_if_other_cards_idle(self):
        with patch("gpu.subprocess.check_output", side_effect=self.query()):
            self.assertEqual(gpu.inspect()["uuid"], "GPU-SIX")

    def test_utilization_zero_with_compute_process_still_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=self.query(apps="GPU-SIX, 1024\n")):
            self.assertFalse(gpu.inspect()["idle"])

    def test_memory_reservation_still_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=self.query(used=2980)):
            self.assertFalse(gpu.inspect()["idle"])

    def test_hardware_identity_required(self):
        with patch("gpu.subprocess.check_output", side_effect=self.query(bus="00000000:40:00.0")):
            with self.assertRaises(RuntimeError):
                gpu.inspect()

    def test_no_fallback_when_six_missing(self):
        with patch("gpu.subprocess.check_output", side_effect=self.query(index=7)):
            with self.assertRaises(RuntimeError):
                gpu.inspect()

    def test_worker_must_use_six_uuid(self):
        with patch("gpu.require_idle",return_value={"uuid":"GPU-SIX"}), patch.dict(os.environ,CUDA_VISIBLE_DEVICES="7"):
            with self.assertRaises(RuntimeError):
                gpu.worker_guard()


if __name__ == "__main__":
    unittest.main()
