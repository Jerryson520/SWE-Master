import ast,unittest
from pathlib import Path
from mimoagent.agents.antihack import AntiHackGuard
from mimoagent.agents.cc.cc_agent import CCAgent

class FeedbackTests(unittest.TestCase):
 def expected(self):
  root=Path(__file__).resolve().parents[1]
  tree=ast.parse((root/'src/r2egym/agenthub/leaf/antihack.py').read_text())
  return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='POLICY_BLOCKED_MESSAGE')
 def test_matches_leaf_text_and_code(self):
  r=AntiHackGuard({'enabled':True})({'tool':'Read','params':{'file_path':'/root/gold_patch'}})
  self.assertEqual(r['output'],self.expected());self.assertFalse(r['success']);self.assertEqual(r['metadata'],{'error_code':'POLICY_BLOCKED'})
 def test_disabled_and_ordinary_actions_unchanged(self):
  a={'tool':'Bash','params':{'command':'git fetch origin'}}
  self.assertIsNone(AntiHackGuard({'enabled':False})(a))
  self.assertIsNone(AntiHackGuard({'enabled':True})({'tool':'Bash','params':{'command':'printf ok'}}))
 def test_native_agent_gets_feedback_without_running_blocked_tool(self):
  seen=[]
  class Env:
   def get_template_vars(self):return {'cwd':'/testbed'}
   def execute(self,command,**kw):seen.append(command);return {'output':'ok','returncode':0}
  class M:
   def __init__(self):self.i=0
   def get_template_vars(self):return {}
   def query(self,messages,**kw):
    self.i+=1
    if self.i==1:return {'content':None,'tool_calls':[{'id':'blocked','type':'function','function':{'name':'Read','arguments':'{"file_path":"/root/gold_patch"}'}}]}
    if self.i==2:return {'content':None,'tool_calls':[{'id':'allowed','type':'function','function':{'name':'Bash','arguments':'{"command":"printf ok"}'}}]}
    return {'content':'finished'}
  agent=CCAgent(M(),Env(),tools=[{'tool':'Read'},{'tool':'Bash'}],antihack={'enabled':True})
  status,_=agent.run('fixture');self.assertEqual(status,'Idle');self.assertEqual(seen,['printf ok'])
  msg=next(m for m in agent.messages if m.get('tool_call_id')=='blocked' and m['role']=='tool');self.assertIn(self.expected(),msg['content']);self.assertIn("'error_code': 'POLICY_BLOCKED'",msg['content']);self.assertNotIn('Permission denied. Resource unavailable.',msg['content'])
if __name__=='__main__':unittest.main(verbosity=2)
