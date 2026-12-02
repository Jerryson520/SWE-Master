import json,threading,time,unittest
from mimoagent.agents.cc.cc_agent import CCAgent
from mimoagent.agents.base import FormatError
READS={'Read','Grep','Glob'}
class SchedulingTests(unittest.TestCase):
 def agent(self,workers=4):
  class Model:
   def get_template_vars(self):return {}
  class Env:
   def get_template_vars(self):return {'cwd':'/testbed'}
  return CCAgent(Model(),Env(),tools=[{'tool':n} for n in ['Read','Grep','Glob','Write','Edit','Bash']],tool_parallel_workers=workers)
 def calls(self,names):return [{'id':str(i),'type':'function','function':{'name':n,'arguments':json.dumps({'fixture_id':i})}} for i,n in enumerate(names)]
 def exercise(self,names,workers=4,fail=None):
  agent=self.agent(workers);lock=threading.Lock();state={'read':0,'write':0,'max_read':0,'overlap':False};events=[]
  def execute(a):
   i=a['params']['fixture_id'];read=a['tool'] in READS
   with lock:
    if state['write'] or (not read and state['read']):state['overlap']=True
    state['read' if read else 'write']+=1;state['max_read']=max(state['max_read'],state['read']);events.append(('start',i))
   time.sleep(.02 if read else .03)
   with lock:state['read' if read else 'write']-=1;events.append(('end',i))
   if i==fail:raise ValueError('fixture failure')
   return {'id':i,'output':str(i),'success':True}
  agent.execute_action=execute
  outcomes=agent._run_tool_calls(self.calls(names));return outcomes,state,events
 def test_reads_parallel_and_hard_cap_four(self):
  o,s,_=self.exercise(['Read','Grep','Glob','Read','Read','Grep','Read','Glob'],workers=12)
  self.assertEqual(s['max_read'],4);self.assertFalse(s['overlap']);self.assertEqual([r['id'] for r in o],list(range(8)))
 def test_write_edit_bash_are_barriers(self):
  names=['Read','Grep','Write','Read','Glob','Edit','Read','Bash','Grep','Read'];o,s,e=self.exercise(names)
  self.assertFalse(s['overlap']);self.assertEqual([r['id'] for r in o],list(range(len(names))))
  for i,n in enumerate(names):
   if n not in READS:
    start=e.index(('start',i));end=e.index(('end',i))
    self.assertTrue(all(e.index(('end',j))<start for j in range(i)))
    self.assertTrue(all(e.index(('start',j))>end for j in range(i+1,len(names))))
 def test_all_writers_serial(self):
  o,s,e=self.exercise(['Write','Edit','Bash','Write']);self.assertFalse(s['overlap']);self.assertEqual(e,[(kind,i) for i in range(4) for kind in ['start','end']])
 def test_one_worker_keeps_serial(self):
  _,s,e=self.exercise(['Read','Grep','Glob'],workers=1);self.assertEqual(s['max_read'],1);self.assertEqual(e,[(kind,i) for i in range(3) for kind in ['start','end']])
 def test_single_and_empty(self):
  o,_,_=self.exercise(['Read']);self.assertEqual(o[0]['id'],0);self.assertEqual(self.agent()._run_tool_calls([]),[])
 def test_failure_keeps_every_result(self):
  o,s,_=self.exercise(['Read','Grep','Edit','Read'],fail=1);self.assertEqual(len(o),4);self.assertFalse(s['overlap']);self.assertIn('fixture failure',str(o[1]));self.assertEqual(o[-1]['id'],3)
 def test_unknown_tool_is_a_barrier(self):
  o,s,e=self.exercise(['Read','UnknownTool','Read']);self.assertEqual(len(o),3);self.assertIsInstance(o[1],FormatError);self.assertLess(e.index(('end',0)),e.index(('start',2)))
 def test_official_tool_descriptions_preserved(self):
  # The accepted baseline uses upstream wording; scheduling is exercised above.
  from mimoagent.tools.cc.bash import BashTool
  from mimoagent.tools.cc.edit import EditTool
  self.assertIn('every tool call in a message runs concurrently',BashTool().description)
  self.assertIn('several Edit or Write calls on one file',EditTool().description)
if __name__=='__main__':unittest.main(verbosity=2)
