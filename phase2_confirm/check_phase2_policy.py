"""CPU/std-library checks for confirmation stages and strict idle policy."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from common import jobs, check_config, source_map
from worker import configure_idle_cuda, compute_policy


class ConfirmationPolicy(unittest.TestCase):
    def stub(self,total=24*1024**3):
        cuda=Mock()
        cuda.is_available.return_value=True
        cuda.device_count.return_value=1
        cuda.get_device_properties.return_value=SimpleNamespace(total_memory=total)
        return SimpleNamespace(cuda=cuda,backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True,deterministic=True)))

    def test_baseline_is_one_new_control(self):
        self.assertEqual(jobs('baseline'),[('mit_b1',10)])

    def test_repeats_are_paired(self):
        self.assertEqual(jobs('repeats'),[('mit_b1',20),('transnext_micro',20),('mit_b1',30),('transnext_micro',30)])

    def test_existing_transnext_seed10_not_duplicated(self):
        self.assertNotIn(('transnext_micro',10),jobs('all'))
        self.assertEqual(len(jobs('all')),5)

    def test_config_compute_policy(self):
        value={'activation_checkpointing':True,'cudnn_benchmark':False,'allocator_limit_mib':19456,
               'phase2_source_sha256':source_map()}
        check_config(value)
        value['cudnn_benchmark']=True
        with self.assertRaises(ValueError):check_config(value)

    def test_shared_card_is_rejected(self):
        torch=self.stub()
        with self.assertRaises(RuntimeError):configure_idle_cuda(torch,{'shared_gpu7':True})
        torch.cuda.set_device.assert_not_called()

    def test_idle_budget_matches_reviewed_compute_policy(self):
        torch=self.stub()
        self.assertEqual(configure_idle_cuda(torch,{'shared_gpu7':False}),19456)
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(19/24,0)

    def test_multiple_visible_devices_rejected(self):
        torch=self.stub();torch.cuda.device_count.return_value=2
        with self.assertRaises(RuntimeError):configure_idle_cuda(torch,{'shared_gpu7':False})

    def test_too_small_gpu_rejected(self):
        with self.assertRaises(RuntimeError):configure_idle_cuda(self.stub(16*1024**3),{'shared_gpu7':False})

    def test_compute_policy_independent_of_sharing(self):
        torch=self.stub();model=SimpleNamespace(memory_checkpointing=False)
        compute_policy(torch,model)
        self.assertTrue(model.memory_checkpointing)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertFalse(torch.backends.cudnn.deterministic)


if __name__=='__main__':unittest.main()
