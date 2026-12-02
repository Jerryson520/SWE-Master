import unittest
from types import SimpleNamespace as S
from mimoagent.models import get_model
from mimoagent.models.openai_chat import _build_assistant_payload
class AliasTests(unittest.TestCase):
 def test_nonstream_alias(self):self.assertEqual(_build_assistant_payload(S(content=None,tool_calls=None,reasoning='abc'))['reasoning_content'],'abc')
 def test_nonstream_original(self):self.assertEqual(_build_assistant_payload(S(content=None,tool_calls=None,reasoning_content='abc'))['reasoning_content'],'abc')
 def test_original_precedence(self):self.assertEqual(_build_assistant_payload(S(content=None,tool_calls=None,reasoning_content='original',reasoning='alias'))['reasoning_content'],'original')
 def test_no_reasoning(self):self.assertNotIn('reasoning_content',_build_assistant_payload(S(content='answer',tool_calls=None)))
 def test_stream_both_fields(self):
  for field in ['reasoning','reasoning_content']:
   model=get_model(config={'model_name':'fixture','protocol':'chat','model_kwargs':{'api_key':'EMPTY','base_url':'http://127.0.0.1:1/v1'}})
   ds=[S(content=None,tool_calls=[],**{field:s}) for s in ['a','b']]+[S(content='answer',tool_calls=[])]
   model.client.chat.completions.create=lambda **kw:iter([S(choices=[S(delta=d,finish_reason='stop' if i==2 else None)],usage=None) for i,d in enumerate(ds)])
   _,payload,_=model._query_streaming([{'role':'user','content':'test'}],{})
   self.assertEqual(payload['reasoning_content'],'ab');self.assertEqual(payload['content'],'answer')
 def test_wire_unchanged(self):
  model=get_model(config={'model_name':'fixture','protocol':'chat','model_kwargs':{'api_key':'EMPTY','base_url':'http://127.0.0.1:1/v1'}});sent=[]
  def create(**kw):
   sent.append(kw);return S(choices=[S(message=S(content='answer',tool_calls=None,reasoning='thought'),finish_reason='stop')],usage=S(prompt_tokens=1,completion_tokens=1))
  model.client.chat.completions.create=create
  first=model.query([{'role':'user','content':'test'}]);messages=[{'role':'assistant',**first},{'role':'user','content':'next'}];model.query(messages)
  self.assertEqual(sent[1]['messages'],messages);self.assertEqual(sent[1]['messages'][0]['reasoning_content'],'thought');self.assertNotIn('reasoning',sent[1]['messages'][0])
if __name__=='__main__':unittest.main(verbosity=2)
