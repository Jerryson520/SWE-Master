"""Default SWE-bench protocol, checked at the serialized OpenAI HTTP boundary."""
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import httpx2 as httpx
import openai
import yaml

from mimoagent.agents.cc.cc_agent import CCAgent
from mimoagent.config import expand_env_vars
from mimoagent.models import get_model
from mimoagent.tools.cc import CCToolRegistry

ROOT = Path(__file__).resolve().parents[1]
# Canonical six-tool JSON from the accepted official-description/no-Compact run.
# Descriptions were checked against upstream c3df8469f250b15e7906487a6d52be4c1827a509.
OFFICIAL_TOOLS_SHA256 = '5de4cd37c480b56018493ae9e5a0a0dacfe8118aa336366ddd1d49f872d17640'


def config():
    with patch.dict(os.environ, {'OPENAI_BASE_URL': 'http://fixture.invalid/v1',
                                 'OPENAI_API_KEY': 'EMPTY',
                                 'MIMOAGENT_MODEL_NAME': 'fixture-model'}):
        return expand_env_vars(yaml.safe_load((ROOT / 'configs/mimo_swebench.yaml').read_text()))


class DefaultSwebenchTests(unittest.TestCase):
    def test_official_tool_contract_and_no_compact(self):
        cfg = config()
        definitions = CCToolRegistry.from_config(cfg['agent']['tools']).get_function_definitions()
        self.assertEqual([d['function']['name'] for d in definitions],
                         ['Bash', 'Read', 'Write', 'Edit', 'Grep', 'Glob'])
        digest = hashlib.sha256(json.dumps(definitions, sort_keys=True,
                                separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        self.assertEqual(digest, OFFICIAL_TOOLS_SHA256)

    def test_default_agent_serialized_multiturn_requests_omit_seed_and_compact(self):
        cfg = config()
        model = get_model(config=cfg['model'])
        model.client.close()
        requests = []

        def serve(request):
            requests.append(json.loads(request.content))
            message = {'role': 'assistant', 'content': 'done', 'reasoning_content': 'Finished.'}
            if len(requests) == 1:
                message.update(content=None, reasoning_content='Inspect the file.', tool_calls=[{
                    'id': 'fixture-read', 'type': 'function',
                    'function': {'name': 'Read', 'arguments': '{"file_path":"/testbed/a.py"}'}}])
            return httpx.Response(200, json={
                'id': f'fixture-{len(requests)}', 'object': 'chat.completion',
                'created': 0, 'model': cfg['model']['model_name'],
                'choices': [{'index': 0, 'message': message,
                             'finish_reason': 'tool_calls' if len(requests) == 1 else 'stop'}],
                'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}})

        model.client = openai.OpenAI(base_url='http://fixture.invalid/v1', api_key='EMPTY',
                                    http_client=httpx.Client(transport=httpx.MockTransport(serve)))

        class Environment:
            def get_template_vars(self):
                return {'cwd': '/testbed'}

        agent_cfg = dict(cfg['agent'])
        agent_cfg.pop('type')
        agent = CCAgent(model, Environment(), **agent_cfg)
        try:
            with patch.object(agent, '_execute_tool', return_value={'output': 'fixture file', 'success': True}):
                status, _ = agent.run('Inspect this fixture issue.')
            self.assertEqual(status, 'Idle')
            self.assertEqual(len(requests), 2)
            for body in requests:
                self.assertNotIn('seed', body)
                self.assertEqual([d['function']['name'] for d in body['tools']],
                                 ['Bash', 'Read', 'Write', 'Edit', 'Grep', 'Glob'])
                self.assertNotIn('<context_usage>', json.dumps(body['messages']))
            previous = next(m for m in requests[1]['messages'] if m['role'] == 'assistant')
            self.assertEqual(previous['reasoning_content'], 'Inspect the file.')
            self.assertTrue(any(m['role'] == 'tool' and m['tool_call_id'] == 'fixture-read'
                                for m in requests[1]['messages']))
            self.assertEqual(agent._compact_count, 0)
        finally:
            model.client.close()


if __name__ == '__main__':
    unittest.main()
