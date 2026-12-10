"""CPU checks for the weight ablation, fresh acceptance and paired-run audit."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_nocoarse as pipeline
import s2_training_support as support
from s2_common import file_hash, write_json, idle_gpus


class NoCoarseTests(unittest.TestCase):
    def gpu_failure_fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / 'locks').mkdir()
        run = root / 'runs/train_20261209T185714Z_984ce4e7'
        state = {'state': 'failed', 'error': pipeline.GPU_RACE_ERROR,
                 'optimizer_updates': 0, 'formal_training_started': False, 'pid': 42}
        write_json(run / 'status.json', state)
        write_json(root / 'runs/latest_training.json', {'run': str(run), 'pid': 42})
        control = root / 'setup_runs/control'
        receipt = {'state': 'failed', 'run': str(run), 'training_status': state.copy()}
        write_json(control / 'receipt.json', receipt)
        info = {'state': 'failed', 'report_directory': str(control)}
        write_json(root / 'runs/latest_training_control.json', info)
        out = root / 'setup_runs/nocoarse_old'
        write_json(out / 'pipeline_status.json', {'state': 'failed'})
        return root, run, state, control, receipt, info, out

    def test_failed_pipeline_retry_requires_zero_updates_and_exited_processes(self):
        root, run, state, _, _, _, out = self.gpu_failure_fixture()
        previous = {'pipeline': str(out), 'pid': 41}
        with mock.patch.object(pipeline, 'process_matches', return_value=False):
            pipeline.validate_failed_retry(root, previous)
            for key, value in [('optimizer_updates', 1), ('formal_training_started', True),
                               ('error', 'Unrelated failure'), ('state', 'training')]:
                changed = dict(state, **{key: value})
                write_json(run / 'status.json', changed)
                with self.assertRaises(ValueError):
                    pipeline.validate_failed_retry(root, previous)
            write_json(run / 'status.json', state)
        with mock.patch.object(pipeline, 'process_matches', return_value=True):
            with self.assertRaises(ValueError):
                pipeline.validate_failed_retry(root, previous)
        self.assertTrue((out / 'pipeline_status.json').is_file())

    def test_old_gpu_failure_cannot_hide_a_new_controller_error(self):
        root, _, _, control, receipt, info, _ = self.gpu_failure_fixture()
        receipt.pop('training_status')
        write_json(control / 'receipt.json', receipt)
        self.assertFalse(pipeline.launch_lost_gpu(root, info))

    def test_worker_requeues_gpu_failure_even_when_controller_exits_nonzero(self):
        root, _, _, _, _, _, old = self.gpu_failure_fixture()
        out = root / 'setup_runs/nocoarse_new'
        out.mkdir()
        chosen = {'index': 3}
        with mock.patch.object(pipeline, 'wait_parent', return_value=root / 'parent'), \
             mock.patch.object(pipeline, 'prepare', return_value=(root / 'parent', Path('/python'))), \
             mock.patch.object(pipeline, 'command', side_effect=[0, 0, 2]) as commands, \
             mock.patch.object(pipeline, 'accept_new_check'), \
             mock.patch.object(pipeline, 'process_matches', return_value=False), \
             mock.patch.object(pipeline, 'wait_gpu', side_effect=[chosen, RuntimeError('test reached next GPU wait')]) as wait:
            with self.assertRaisesRegex(RuntimeError, 'test reached next GPU wait'):
                pipeline.worker(root, out, None)
            self.assertEqual(wait.call_count, 2)
            self.assertEqual(commands.call_count, 3)
        self.assertTrue((old / 'pipeline_status.json').is_file())

    def test_recipe_keeps_auxiliary_budget_and_training_protocol(self):
        current = json.loads((ROOT / 'configs/train_s2.json').read_text())
        support.validate_protocol(current)
        self.assertEqual(current['region_weights'], [0, .15, .35])
        self.assertEqual(sum(current['region_weights']), .5)
        self.assertEqual(current['original_loss_weight'], 1)
        changed = copy.deepcopy(current)
        changed['region_weights'] = [.1, .15, .25]
        with self.assertRaises(ValueError):
            support.validate_protocol(changed)

    def acceptance_fixture(self):
        root = Path(tempfile.mkdtemp())
        batch = {'state': 'passed', 'optimizer_updates': 0, 'batch_size': 4, 'code_commit': 'new',
                 'region_weights': [0, .15, .35], 'coarse_zero_and_weight_transfer_verified': True,
                 'initial_model_state_sha256': 'state', 'initial_parameter_sha256': 'parameters',
                 'learnable_parameters_unchanged': True}
        run = root / 'runs/check_test'
        write_json(run / 'batch_check.json', batch)
        proof = {'source_commit': 'old', 'check_run_relative': 'runs/old_check',
                 'batch_check_sha256': 'old', 'initial_model_state_sha256': 'state',
                 'initial_parameter_sha256': 'parameters', 'core_source_sha256': {},
                 'passed_checks': ['learnable_parameters_unchanged']}
        write_json(root / 'provenance/accepted_batch_check.json', proof)
        write_json(root / 'configs/s2.json', {'original_loss_weight': 1, 'region_weights': [0, .15, .35]})
        return root, run, batch

    def test_parent_check_cannot_authorize_new_loss(self):
        root, _, _ = self.acceptance_fixture()
        with self.assertRaises(FileNotFoundError):
            support.accepted_check(root)

    def test_fresh_check_bound_to_commit_weights_and_initialization(self):
        root, run, batch = self.acceptance_fixture()
        def store():
            write_json(run / 'batch_check.json', batch)
            write_json(root / 'runs/accepted_nocoarse_check.json',
                       {'source_commit': 'new', 'check_run_relative': 'runs/check_test',
                        'batch_check_sha256': file_hash(run / 'batch_check.json')})
        store()
        with mock.patch.object(support, 'git', return_value='new'):
            support.accepted_check(root)
            for key, value in [('region_weights', [.1, .15, .25]),
                               ('coarse_zero_and_weight_transfer_verified', False),
                               ('initial_model_state_sha256', 'wrong'), ('code_commit', 'old')]:
                old = batch[key]; batch[key] = value; store()
                with self.assertRaises(ValueError):
                    support.accepted_check(root)
                batch[key] = old

    def test_pairing_rejects_changed_augmentation_trace(self):
        root = Path(tempfile.mkdtemp()); parent = root / 'parent'; run = root / 'new'
        protocol = {'initial_model_state_sha256': 'same', 'code_commit': 'new'}
        for folder in (parent, run):
            write_json(folder / 'protocol.json', protocol)
            (folder / 'epochs.jsonl').write_text(''.join(json.dumps({'epoch': i,
                'data_stream_sha256': 'same_' + str(i), 'lr_used': 1e-4}) + '\n' for i in range(1, 81)))
        pipeline.verify_pair(parent, run)
        (run / 'epochs.jsonl').write_text((run / 'epochs.jsonl').read_text().replace('same_15', 'changed_15'))
        with self.assertRaises(ValueError):
            pipeline.verify_pair(parent, run)

    def test_gpu_policy_excludes_gpu1_and_busy_cards(self):
        snapshot = {'devices': {'returncode': 0, 'stdout':
            '1, GPU-one, RTX3090, 12, 24246, 0\n3, GPU-three, RTX3090, 12, 24246, 0\n'},
            'processes': {'returncode': 0, 'stdout': 'GPU-three, 42, python, 1\n'}}
        self.assertEqual(idle_gpus(snapshot), {})


if __name__ == '__main__':
    unittest.main(verbosity=2)
