"""Focused tests for the only official-source change: batch patch export."""
import unittest,tempfile,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from mimoagent.run.extra import batch
from mimoagent.agents.base import LimitsExceeded

class PatchExportTests(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory();self.p=Path(self.temp.name)
 def tearDown(self):self.temp.cleanup()
 def test_modified_added_empty_unicode(self):
  for text in ['diff --git a/a b/a\n-old\n+new\n','diff --git a/new b/new\nnew file mode 100644\n+new\n','','中文\n']:
   env=SimpleNamespace(_capture_model_diff=lambda:(text,''));r=batch._export_model_patch(env,self.p,environment_ready=True)
   self.assertTrue(r['success']);self.assertEqual((self.p/'model.patch').read_bytes(),text.encode());self.assertEqual(r['sha256'],hashlib.sha256(text.encode()).hexdigest())
 def test_swesmith_export_requires_init_receipt(self):
  env = SimpleNamespace(instance={"dataset_type": "swesmith"}, _capture_model_diff=lambda: ("candidate", ""))
  failed = batch._export_model_patch(env, self.p, environment_ready=True)
  self.assertFalse(failed["success"])
  self.assertFalse((self.p / "model.patch").exists())
  receipt = {"instance_id": "case", "agent_tree": "a" * 40}
  env.initialization_receipt = receipt
  exported = batch._export_model_patch(env, self.p, environment_ready=True)
  self.assertEqual(exported["swesmith"], receipt)
  self.assertEqual(exported["sha256"], hashlib.sha256(b"candidate").hexdigest())
 def test_capture_error_is_not_empty_patch(self):
  (self.p/'model.patch').write_text('stale')
  r=batch._export_model_patch(SimpleNamespace(_capture_model_diff=lambda:('','git failed')),self.p,environment_ready=True)
  self.assertFalse(r['success']);self.assertFalse((self.p/'model.patch').exists());self.assertIn('git failed',r['error'])
 def test_setup_failure(self):
  r=batch._export_model_patch(None,self.p,environment_ready=False);self.assertFalse(r['success']);self.assertFalse((self.p/'model.patch').exists())
 def test_resume_requires_matching_patch_and_native_trajectory(self):
  d=self.p/'case';d.mkdir();(d/'model.patch').write_bytes(b'')
  traj=d/'case.traj.json';traj.write_text(json.dumps({'info':{'patch_export':{'success':True,'sha256':hashlib.sha256(b'').hexdigest()}}}))
  self.assertTrue(batch._patch_export_complete(self.p,'case','case'))
  (d/'model.patch').write_text('tampered');self.assertFalse(batch._patch_export_complete(self.p,'case','case'))
  (d/'model.patch').unlink();self.assertFalse(batch._patch_export_complete(self.p,'case','case'))
  traj.write_text('bad');self.assertFalse(batch._patch_export_complete(self.p,'case','case'))
 def test_real_diff_and_cleanup_order(self):
  import subprocess
  repo=self.p/'repo';repo.mkdir();run=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],stderr=subprocess.STDOUT).decode()
  run('init');run('config','user.name','Fixture');run('config','user.email','fixture@example.invalid');(repo/'tracked').write_text('before\n');run('add','.');run('commit','-m','base');(repo/'tracked').write_text('after\n');(repo/'new').write_text('added\n')
  def capture():run('add','-A');return run('-c','core.fileMode=false','diff','HEAD'),''
  r=batch._export_model_patch(SimpleNamespace(_capture_model_diff=capture),self.p,environment_ready=True);self.assertTrue(r['success']);s=(self.p/'model.patch').read_text();self.assertIn('+after',s);self.assertIn('+added',s)
 def test_process_finally_exports_on_agent_exception(self):
  events=[];directory=self.p/'case';directory.mkdir()
  class Env:
   env=SimpleNamespace(config={})
   def setup_environment(self):events.append('setup')
   def _capture_model_diff(self):events.append('export');return 'patch',''
   def cleanup(self):events.append('cleanup')
  model=SimpleNamespace(config=SimpleNamespace(model_name='fixture'),n_calls=0)
  class Agent:
   messages=[];tool_call_errors=[]
   def __init__(self):self.model=model
   def run(self,*a):raise LimitsExceeded('fixture step limit')
   def get_model_query_kwargs(self):return {}
  class Progress:
   def on_instance_start(self,*a):pass
   def update_instance_status(self,*a):pass
   def on_instance_end(self,*a):pass
  config={'agent':{'type':'cc-agent'},'model':{'model_name':'fixture'}}
  with patch.object(batch,'make_dataset_env',return_value=Env()),patch.object(batch,'get_model',return_value=model),patch.object(batch,'make_agent',return_value=Agent()):
   batch.process_instance({'instance_id':'case','problem_statement':'fixture'},self.p,'results.jsonl',config,Progress(),skip_reward=True,export_patch=True)
  self.assertEqual(events,['setup','export','cleanup']);self.assertEqual((directory/'model.patch').read_text(),'patch')
  traj=json.loads((directory/'case.traj.json').read_text());self.assertEqual(traj['trajectory_format'],'mimoagent');self.assertTrue(traj['info']['patch_export']['success']);self.assertIn('LimitsExceeded',traj['info']['exit_status'])
 def test_disabled_keeps_original_no_export_behavior(self):
  # Flag default is false at both CLI and worker boundary.
  import inspect
  self.assertIs(inspect.signature(batch.process_instance).parameters['export_patch'].default,False)

if __name__=='__main__':unittest.main(verbosity=2)
