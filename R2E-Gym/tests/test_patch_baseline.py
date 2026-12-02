import unittest,tempfile,subprocess,os
from pathlib import Path
from mimoagent.environments.datasets.generic import GenericGitEnvironment
class Local:
 def __init__(self,p):self.p=p;self.config=type('C',(),{'cwd':str(p)})()
 def execute(self,cmd,cwd=None,timeout=None):
  r=subprocess.run(cmd,shell=True,cwd=cwd or self.p,executable='/bin/bash',text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout);return {'returncode':r.returncode,'output':r.stdout}
class BaselineTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name);self.e=GenericGitEnvironment(Local(self.p),{'dataset_type':'generic'})
  self.run_git('init -q');self.run_git('config user.email test@example.invalid');self.run_git('config user.name Test');(self.p/'tracked').write_text('old\n');self.run_git('add tracked');self.run_git('commit -qm init')
  (self.p/'build').mkdir();(self.p/'build/existing').write_text('before\n');self.e._record_patch_baseline()
 def tearDown(self):self.tmp.cleanup()
 def run_git(self,args):return subprocess.check_output('git '+args,cwd=self.p,shell=True)
 def diff(self):
  s,error=self.e._capture_model_diff();self.assertEqual(error,'');return s
 def test_unchanged(self):self.assertEqual(self.diff(),'')
 def test_existing_untracked_modified(self):
  (self.p/'build/existing').write_text('after\n');s=self.diff();self.assertIn('-before\n+after',s);self.assertNotIn('new file mode',s)
 def test_new_file(self):
  (self.p/'new file').write_text('new\n');self.assertIn('new file mode',self.diff())
 def test_deleted_initial_file(self):
  (self.p/'build/existing').unlink();self.assertIn('deleted file mode',self.diff())
 def test_ignore_changed_initial_file(self):
  (self.p/'.gitignore').write_text('build/\n');(self.p/'build/existing').write_text('after\n');self.assertIn('-before\n+after',self.diff())
 def test_index_and_head_unchanged(self):
  (self.p/'tracked').write_text('staged\n');self.run_git('add tracked');before=(self.p/'.git/index').read_bytes();head=self.run_git('rev-parse HEAD');self.diff();self.assertEqual(before,(self.p/'.git/index').read_bytes());self.assertEqual(head,self.run_git('rev-parse HEAD'))
 def test_binary_and_apply(self):
  (self.p/'binary').write_bytes(b'\0binary\xff');(self.p/'build/existing').write_text('after\n');s=self.diff();self.assertIn('GIT binary patch',s)
  (self.p/'binary').unlink();(self.p/'build/existing').write_text('before\n');patch=self.p/'outside.patch';patch.write_text(s);self.run_git('apply --check outside.patch');self.run_git('apply outside.patch');self.assertEqual((self.p/'binary').read_bytes(),b'\0binary\xff');self.assertEqual((self.p/'build/existing').read_text(),'after\n')
 def test_tracked_modification(self):
  (self.p/'tracked').write_text('updated\n');self.assertIn('-old\n+updated',self.diff())
 def test_repeated_capture_identical(self):
  (self.p/'build/existing').write_text('after\n');self.assertEqual(self.diff(),self.diff())
 def test_hidden_git_lifecycle(self):
  with tempfile.TemporaryDirectory() as storage:
   self.e._git_stash_path=str(Path(storage)/'hidden');self.e._hide_git()
   try:
    self.assertFalse((self.p/'.git').exists());(self.p/'build/existing').write_text('after\n');self.assertIn('-before\n+after',self.diff());self.assertTrue(self.e._git_hidden);self.assertFalse((self.p/'.git').exists())
   finally:self.e._restore_git()
 def test_missing_baseline_fails_closed(self):
  self.e._patch_baseline_tree=None;self.assertTrue(self.e._capture_model_diff()[1])
if __name__=='__main__':unittest.main(verbosity=2)
