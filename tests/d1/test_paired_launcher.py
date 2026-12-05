import contextlib,hashlib,importlib.util,io,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest import mock
workspace=Path(__file__).resolve().parents[2];source=workspace/'tools/d1/launch_paired_training.py'
spec=importlib.util.spec_from_file_location('paired_launcher',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def setup(root):
 launch=root/'runs/d1/paired_train_fixture';launch.mkdir(parents=True);m.write_new(launch/'request.json',{'gpu':None});m.write_new(root/'runs/d1/.paired_training.lock',{'launch':str(launch)})
 return launch

class LaunchTests(unittest.TestCase):
 def temporary(self):return tempfile.TemporaryDirectory(prefix='launch_fixture_')
 def test_default_plan_never_starts_a_process(self):
  with mock.patch.object(sys,'argv',['launcher.py']),mock.patch.object(m.subprocess,'Popen') as popen,contextlib.redirect_stdout(io.StringIO()):m.main()
  popen.assert_not_called()
 def test_R1_command_requires_completed_control_report(self):
  p={'python':'private-python','checks':{'B1':'b-check','R1':'r-check'}}
  with self.assertRaises(ValueError):m.train_command(p,'R1')
  cmd=m.train_command(p,'R1','new-B1/train_complete.json')
  self.assertEqual(cmd[cmd.index('--pair-report')+1],'new-B1/train_complete.json')
  self.assertEqual(cmd[cmd.index('--mode')+1],'train')
  self.assertNotIn('--pair-report',m.train_command(p,'B1'))
 def test_GPU_filter_keeps_all_existing_limits(self):
  rows='0, GPU-good, NVIDIA GeForce RTX 3090, 24000, 0\n1, GPU-busy, NVIDIA GeForce RTX 3090, 24000, 0\n2, GPU-excluded, NVIDIA GeForce RTX 3090, 24000, 0\n3, '+m.EXCLUDED_UUID+', NVIDIA GeForce RTX 3090, 24000, 0\n4, GPU-low, NVIDIA GeForce RTX 3090, 20000, 0\n5, GPU-other, NVIDIA A100, 80000, 0\n'
  with mock.patch.object(m.subprocess,'check_output',side_effect=[rows,'GPU-busy, 123\n']):self.assertEqual(set(m.idle_gpus()),{'GPU-good'})
 def test_transient_busy_GPU_is_not_selected(self):
  a={'index':1,'uuid':'GPU-a'};b={'index':3,'uuid':'GPU-b'}
  with self.temporary() as tmp,mock.patch.object(m,'idle_gpus',side_effect=[{'GPU-a':a,'GPU-b':b},{'GPU-b':b},{'GPU-b':b}]),mock.patch.object(m.time,'sleep'):
   self.assertEqual(m.select_gpu(None,set(),Path(tmp),'B1',1)['uuid'],'GPU-b')
 def test_worker_orders_groups_and_links_new_B1(self):
  with self.temporary() as tmp:
   root=Path(tmp);launch=setup(root);calls=[];prepared={'code':{'commit':'reviewed'},'launcher_sha256':'sha'}
   def train(root,launch,p,group,gpu,pair_report=None):
    calls.append((group,pair_report));return root/('new_'+group),{'data_trace_sha256':['same']*80,'checkpoint_sha256':group}
   with mock.patch.object(m,'preflight',return_value=prepared),mock.patch.object(m,'run_group',side_effect=train):m.worker(root,launch)
   self.assertEqual(calls,[('B1',None),('R1',root/'new_B1/train_complete.json')]);self.assertEqual(m.read(launch/'status.json')['state'],'complete')
   self.assertFalse((root/'runs/d1/.paired_training.lock').exists())
 def test_B1_failure_prevents_R1_and_retains_failure_state(self):
  with self.temporary() as tmp:
   root=Path(tmp);launch=setup(root)
   with mock.patch.object(m,'preflight',return_value={}),mock.patch.object(m,'run_group',side_effect=RuntimeError('B1 failure')) as runner:
    with self.assertRaises(RuntimeError):m.worker(root,launch)
   self.assertEqual(runner.call_count,1);self.assertEqual(m.read(launch/'status.json')['state'],'failed')
 def test_start_detaches_and_records_owned_worker_PID(self):
  with self.temporary() as tmp:
   root=Path(tmp)
   with mock.patch.object(m,'preflight',return_value={'code':{},'launcher_sha256':'sha'}),mock.patch.object(m.subprocess,'Popen',return_value=types.SimpleNamespace(pid=1234)) as popen,contextlib.redirect_stdout(io.StringIO()):launch=m.start(root,None)
   self.assertTrue(popen.call_args.kwargs['start_new_session']);self.assertTrue(popen.call_args.kwargs['close_fds'])
   self.assertEqual(m.read(launch/'worker_process.json')['pid'],1234);self.assertIn('--worker',popen.call_args.args[0])
 def test_dirty_source_blocks_start_before_training(self):
  fake=types.SimpleNamespace(base_guard=lambda:None,model_guard=lambda:None,code_state=lambda:{'branch':'exp/mitb1-namlab-region-20261205','status':' M changed.py'})
  with mock.patch.object(m,'common_module',return_value=fake),mock.patch.object(m.subprocess,'Popen') as popen:
   with self.assertRaisesRegex(ValueError,'clean committed'):m.preflight(Path('unused'))
  popen.assert_not_called()
 def test_finite_training_group_requires_full_new_80_epoch_report(self):
  with self.temporary() as tmp:
   root=Path(tmp);launch=setup(root);group='B1';prepared={'python':'private','checks':{'B1':'passed-check'}}
   def popen(command,**kwargs):
    run=root/'runs/d1/train_B1_new';run.mkdir();(run/'checkpoints').mkdir();checkpoint=run/'checkpoints/80-ckpt.pth';checkpoint.write_bytes(b'synthetic-test-checkpoint')
    m.write_new(run/'train_complete.json',{'state':'complete','optimizer_updates':28000,'data_trace_sha256':['same']*80,'checkpoint_sha256':m.file_sha(checkpoint)})
    return types.SimpleNamespace(pid=1234,stdout=iter(['{"epoch": 80}\n','RESULT_DIRECTORY: '+str(run)+'\n']),wait=lambda:0)
   with mock.patch.object(m,'select_gpu',return_value={'uuid':'GPU-test'}),mock.patch.object(m.subprocess,'Popen',side_effect=popen),contextlib.redirect_stdout(io.StringIO()):run,result=m.run_group(root,launch,prepared,group,None)
   self.assertEqual(result['optimizer_updates'],28000);self.assertEqual(m.read(launch/'status.json')['last_epoch']['epoch'],80)
 def test_GPU_busy_before_model_setup_can_retry_without_repeating_training(self):
  with self.temporary() as tmp:
   root=Path(tmp);launch=setup(root);prepared={'python':'private','checks':{'B1':'check'}};calls=[]
   def launch_child(command,**kwargs):
    calls.append(command);run=root/('runs/d1/train_B1_attempt_'+str(len(calls)));run.mkdir()
    if len(calls)==1:
     m.write_new(run/'failure.json',{'error':'Requested GPU is busy or has less than 22 GiB free'})
     return types.SimpleNamespace(pid=1234,stdout=iter([]),wait=lambda:1)
    (run/'checkpoints').mkdir();checkpoint=run/'checkpoints/80-ckpt.pth';checkpoint.write_bytes(b'fixture')
    m.write_new(run/'train_complete.json',{'state':'complete','optimizer_updates':28000,'data_trace_sha256':['x']*80,'checkpoint_sha256':m.file_sha(checkpoint)})
    return types.SimpleNamespace(pid=1235,stdout=iter(['RESULT_DIRECTORY: '+str(run)+'\n']),wait=lambda:0)
   with mock.patch.object(m,'select_gpu',side_effect=[{'uuid':'GPU-a'},{'uuid':'GPU-b'}]),mock.patch.object(m.subprocess,'Popen',side_effect=launch_child),contextlib.redirect_stdout(io.StringIO()):m.run_group(root,launch,prepared,'B1',None)
   self.assertEqual(len(calls),2)
 def test_failure_after_model_setup_never_automatically_retries(self):
  with self.temporary() as tmp:
   root=Path(tmp);launch=setup(root);prepared={'python':'private','checks':{'B1':'check'}}
   def launch_child(command,**kwargs):
    run=root/'runs/d1/train_B1_partial';run.mkdir();m.write_new(run/'resolved.json',{});m.write_new(run/'failure.json',{'error':'nonfinite loss'})
    return types.SimpleNamespace(pid=1234,stdout=iter([]),wait=lambda:1)
   with mock.patch.object(m,'select_gpu',return_value={'uuid':'GPU-a'}),mock.patch.object(m.subprocess,'Popen',side_effect=launch_child) as popen:
    with self.assertRaises(RuntimeError):m.run_group(root,launch,prepared,'B1',None)
   self.assertEqual(popen.call_count,1);self.assertTrue((root/'runs/d1/train_B1_partial/failure.json').is_file())
 def test_Python38_syntax(self):
  import ast;ast.parse(source.read_text(encoding='utf-8'),feature_version=(3,8))

if __name__=='__main__':unittest.main()
