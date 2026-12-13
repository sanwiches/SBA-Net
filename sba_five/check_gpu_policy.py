"""Regression checks for selecting only idle, user-authorized GPUs."""
import os
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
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

    def test_authorized_sharing_accepts_gpu7_existing_processes(self):
        sample = queries(overrides={7: {"used":2980, "free":21279, "util":0, "pids":[1686955,1688291]}})
        with patch("gpu.subprocess.check_output",side_effect=sample*2), patch("gpu.time.sleep"):
            card = gpu.require_idle(allowed_indices=(7,), share_gpu7=True)
            self.assertEqual(card["index"],7)
            self.assertTrue(card["shared_gpu7"])
            self.assertEqual(len(card["compute_pids"]),2)

    def test_sharing_requires_explicit_opt_in(self):
        with patch("gpu.subprocess.check_output",side_effect=queries()):
            with self.assertRaises(RuntimeError):
                gpu.require_idle(allowed_indices=(7,))

    def test_shared_mode_is_restricted_to_gpu7(self):
        with self.assertRaises(ValueError):
            gpu.require_idle(allowed_indices=(1,7),share_gpu7=True)

    def test_shared_mode_rejects_low_free_memory(self):
        with patch("gpu.subprocess.check_output",side_effect=queries(overrides={7:{"free":20479}})):
            with self.assertRaises(RuntimeError):
                gpu.require_idle(allowed_indices=(7,),share_gpu7=True)

    def test_shared_mode_rejects_active_utilization(self):
        with patch("gpu.subprocess.check_output",side_effect=queries(overrides={7:{"free":21279,"util":6}})):
            with self.assertRaises(RuntimeError):
                gpu.require_idle(allowed_indices=(7,),share_gpu7=True)

    def test_shared_mode_checks_second_snapshot(self):
        first = queries(overrides={7:{"free":21279,"util":0}})
        second = queries(overrides={7:{"free":10000,"util":0}})
        with patch("gpu.subprocess.check_output",side_effect=first+second), patch("gpu.time.sleep"):
            with self.assertRaises(RuntimeError):
                gpu.require_idle(allowed_indices=(7,),share_gpu7=True)

    def test_worker_rechecks_authorized_shared_uuid(self):
        sample = queries(overrides={7:{"free":21279,"util":0}})
        with patch("gpu.subprocess.check_output",side_effect=sample*2), patch("gpu.time.sleep"), \
             patch.dict(os.environ,CUDA_VISIBLE_DEVICES="GPU-7",SBANET_ALLOWED_GPU_IDS="7",SBANET_SHARE_GPU7="1"):
            self.assertTrue(gpu.worker_guard()["shared_gpu7"])


class SharedMemoryBudgetTests(unittest.TestCase):
    def torch_stub(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 1
        cuda.get_device_properties.return_value = SimpleNamespace(total_memory=24*1024**3)
        return SimpleNamespace(cuda=cuda)

    def test_shared_allocator_budget_applies_to_logical_zero(self):
        from runtime import configure_cuda
        torch = self.torch_stub()
        self.assertEqual(configure_cuda(torch,{"shared_gpu7":True,"index":7}),19456)
        torch.cuda.set_device.assert_called_once_with(0)
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(19/24,0)
        torch.cuda.reset_peak_memory_stats.assert_called_once_with(0)

    def test_idle_mode_keeps_original_allocator_behavior(self):
        from runtime import configure_cuda
        torch = self.torch_stub()
        self.assertIsNone(configure_cuda(torch,{"shared_gpu7":False,"index":1}))
        torch.cuda.set_per_process_memory_fraction.assert_not_called()

    def test_visible_device_count_is_restricted(self):
        from runtime import configure_cuda
        torch = self.torch_stub()
        torch.cuda.device_count.return_value = 2
        with self.assertRaises(RuntimeError):
            configure_cuda(torch,{"shared_gpu7":True,"index":7})
        torch.cuda.set_per_process_memory_fraction.assert_not_called()


if __name__ == "__main__":
    unittest.main()

