"""Regression checks for selecting only idle, user-authorized GPUs."""
import copy
import os
import unittest
from unittest.mock import patch
import gpu


def queries(idle=(), overrides=None):
    rows, processes = [], []
    for i in range(8):
        used, util = (12, 0) if i in idle else (4000, 0)
        value = {"used": used, "free": 24576-used, "util": util, "pids": [] if i in idle else [100+i]}
        value.update((overrides or {}).get(i, {}))
        rows.append("{}, GPU-{}, 00000000:{:02X}:00.0, {}, {}, {}".format(
            i, i, i+26, value["used"], value["free"], value["util"]))
        processes.extend("GPU-{}, {}".format(i, pid) for pid in value["pids"])
    return ["\n".join(rows), "\n".join(processes)]


class GPUSelectionTests(unittest.TestCase):
    def test_all_processes_present_even_at_zero_utilization(self):
        with patch("gpu.subprocess.check_output", side_effect=queries()):
            self.assertFalse(any(g["idle"] for g in gpu.inspect()))

    def test_select_other_idle_card_when_six_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(7,))*2), patch("gpu.time.sleep"):
            self.assertEqual(gpu.require_idle()["index"], 7)

    def test_requested_preference_order(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,7))*2), patch("gpu.time.sleep"):
            self.assertEqual(gpu.require_idle(allowed_indices=(7,1))["index"], 7)

    def test_allowed_indices_restrict_selection(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,))):
            with self.assertRaises(RuntimeError):
                gpu.require_idle(allowed_indices=(6,))

    def test_memory_reservation_is_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,),overrides={1:{"used":2980}})):
            self.assertFalse(gpu.inspect()[1]["idle"])

    def test_insufficient_free_memory_is_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,),overrides={1:{"free":21000}})):
            self.assertFalse(gpu.inspect()[1]["idle"])

    def test_nonzero_utilization_is_busy(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,),overrides={1:{"util":5}})):
            self.assertFalse(gpu.inspect()[1]["idle"])

    def test_new_process_between_snapshots_blocks_start(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(7,))+queries()), patch("gpu.time.sleep"):
            with self.assertRaises(RuntimeError):
                gpu.require_idle()

    def test_worker_binds_selected_uuid_even_when_another_card_idle(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,7))*2), patch("gpu.time.sleep"), \
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES="GPU-7",SBANET_ALLOWED_GPU_IDS="0,1,2,3,4,5,6,7"):
            self.assertEqual(gpu.worker_guard()["index"],7)

    def test_worker_does_not_switch_from_busy_selected_card(self):
        with patch("gpu.subprocess.check_output", side_effect=queries(idle=(1,))), \
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES="GPU-7",SBANET_ALLOWED_GPU_IDS="0,1,2,3,4,5,6,7"):
            with self.assertRaises(RuntimeError):
                gpu.worker_guard()

    def test_worker_rejects_multiple_visible_devices(self):
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES="GPU-1,GPU-7"):
            with self.assertRaises(RuntimeError):
                gpu.worker_guard()

    def test_malformed_query_fails_closed(self):
        with patch("gpu.subprocess.check_output",side_effect=["malformed",""]):
            with self.assertRaises(RuntimeError):
                gpu.inspect()


if __name__ == "__main__":
    unittest.main()

