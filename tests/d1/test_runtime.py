import ast
from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from d1 import runtime, common, evaluation_reference as ref
from namlab.losses import baseline_loss_function


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.conv = torch.nn.Conv2d(3, 2, 1)
    def forward(self, value):
        value = self.conv(value); return value[:, :1], value[:, 1:]


def fixture():
    torch.manual_seed(10)
    model = Tiny()
    image = torch.randn(1, 3, 8, 8)
    masks = torch.zeros(1, 1, 8, 8); masks[:, :, 0, :] = 1
    gt = torch.zeros_like(masks); gt[:, :, 0, :4] = 1
    edge = torch.zeros_like(masks); edge[:, :, 0, :] = 100
    gray = torch.rand_like(masks)
    targets = torch.ones(1, 3, 8, 8); valid = torch.ones_like(targets); valid[:, :, 0, :] = 0
    context = types.SimpleNamespace(loss_fn=torch.nn.BCELoss(), smooth_loss=lambda a,b:(a-b).square().mean(),
        loss_lsc=lambda value,*args:{'loss':value.square().mean()/5}, loss_lsc_kernels_desc_defaults=[], loss_lsc_radius=5)
    batch = dict(baseline=[image, masks, gt, edge, gray], region_targets=targets,
                 region_masks=valid, image_id=['0001'], flipped=torch.tensor([False]))
    trainer = ROOT / 'core/train/trainer_SSBANet.py'
    calculate = baseline_loss_function(trainer, common.digest(trainer))
    method = next(n for cls in ast.parse(trainer.read_text(encoding='utf-8')).body if isinstance(cls, ast.ClassDef) and cls.name=='Trainer'
                  for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='__train')
    cls = ast.ClassDef(name='Trainer', bases=[], keywords=[], body=[copy.deepcopy(method)], decorator_list=[])
    class Accuracy:
        def cal_mini_batch_acc(self, **kwargs): return 'fixture'
        def cal_train_epoch_acc(self): return [], 'fixture'
    module = types.ModuleType('original_reference_fixture')
    module.__dict__.update(torch=torch, F=torch.nn.functional, scaler=None, Accuracy=Accuracy,
        cfg=types.SimpleNamespace(TRAIN=types.SimpleNamespace(LR_SCHEDULE='exponential', EPOCHS=80)),
        logger=types.SimpleNamespace(debug=lambda *a:None))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(trainer), 'exec'), module.__dict__)
    return model, batch, context, calculate, module


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_real_entry_check_preserves_parameters_for_both_groups(self):
        for group in ('control', 'region'):
            model, batch, context, calculate, module = fixture()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            with mock.patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self), \
                 mock.patch.object(torch.cuda.amp,'GradScaler',lambda:torch.amp.GradScaler('cpu')), \
                 mock.patch.object(runtime,'GROUPS',['conv']):
                result = runtime.check_batch(torch, model, [batch], context, calculate, optimizer, module,
                                            common.config(ROOT / ('configs/d1/' + group + '.json')))
            self.assertEqual(result['optimizer_updates'],0)
            self.assertTrue(result['original_logit_gradients_equal'])
            self.assertTrue(result['learnable_parameters_unchanged'])
            self.assertEqual(bool(result['auxiliary_weighted']), group=='region')

    def test_training_loop_preserves_scheduler_save_placement_on_tiny_CPU_fixture(self):
        model, batch, context, calculate, _ = fixture()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
        cfg = common.config(ROOT / 'configs/d1/control.json')
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self), \
             mock.patch.object(torch.cuda.amp,'GradScaler',lambda:torch.amp.GradScaler('cpu')), redirect_stdout(io.StringIO()):
            result = runtime.train(torch, model, [batch], context, calculate, optimizer, cfg, Path(temp))
            rows = [__import__('json').loads(s) for s in (Path(temp)/'epochs.jsonl').read_text().splitlines()]
            self.assertEqual(result['optimizer_updates'],80)
            self.assertEqual(len(list((Path(temp)/'checkpoints').glob('*.pth'))),61)
            self.assertEqual(rows[19]['lr'],1e-4)
            self.assertAlmostEqual(rows[20]['lr'],1e-4*.9)
            self.assertAlmostEqual(rows[79]['lr'],1e-4*.9**60)
            self.assertEqual(torch.load(result['checkpoint'],weights_only=True)['epoch'],79)
            self.assertEqual(len(set(result['data_trace_sha256'])),1)

    def test_check_report_rejects_changed_code_or_initialization(self):
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp); cfg=common.config(ROOT/'configs/d1/control.json')
            keys=('implementation_sha256','initial_model_state_sha256','model_sources_lock_sha256',
                  'inputs_lock_sha256','preparation_lock_sha256','pretrained_sha256','environment_snapshot_sha256')
            state=dict.fromkeys(keys,'same'); state['config']=cfg
            common.write_new(temp/'resolved.json',state)
            common.write_new(temp/'check.json',dict(state='passed',optimizer_updates=0,learnable_parameters_unchanged=True))
            runtime.verify_report(temp/'check.json',state,cfg,'check')
            for key in ('implementation_sha256','initial_model_state_sha256'):
                changed=dict(state); changed[key]='changed'
                with self.assertRaises(ValueError): runtime.verify_report(temp/'check.json',changed,cfg,'check')

    def test_auxiliary_increases_total_and_supplies_gradient(self):
        model,batch,context,calculate,_=fixture()
        outputs=model(batch['baseline'][0])
        baseline,*_=runtime.compute(context,calculate,batch['baseline'],outputs,batch['region_targets'],batch['region_masks'],[0,0,0])
        total,parts,extra,terms=runtime.compute(context,calculate,batch['baseline'],outputs,batch['region_targets'],batch['region_masks'],[.1,.15,.25])
        self.assertGreater(float(extra.detach()),0)
        torch.testing.assert_close(total,baseline+extra)
        gradient=torch.autograd.grad(extra,outputs[1])[0]
        self.assertGreater(float(gradient.abs().sum()),0)
        self.assertTrue(torch.all(gradient[:,:,0,:]==0))

    def test_saved_PNG_uses_resize_before_sigmoid_and_uint8_truncation(self):
        logits=torch.tensor([[[[-8.,2.],[1.,6.]]]])
        actual=ref.saliency_png(logits,(7,9),torch,np)
        expected=(torch.sigmoid(torch.nn.functional.interpolate(logits,(7,9),mode='bilinear',align_corners=False))[0,0].numpy()*255).astype(np.uint8)
        self.assertTrue(np.array_equal(actual,expected))
        wrong=(torch.nn.functional.interpolate(torch.sigmoid(logits),(7,9),mode='bilinear',align_corners=False)[0,0].numpy()*255).astype(np.uint8)
        self.assertFalse(np.array_equal(actual,wrong))

    def test_nonfinite_logits_and_protocol_mismatch_are_rejected(self):
        with self.assertRaises(RuntimeError): ref.saliency_png(torch.full((1,1,2,2),float('nan')),(2,2),torch,np)
        baseline=dict.fromkeys(ref.METRIC_KEYS,.5); baseline['Images']=600
        changed=dict(baseline); changed['MAE']+=1e-5
        with self.assertRaises(RuntimeError): ref.compare_baseline(changed,baseline)


if __name__=='__main__': unittest.main()
