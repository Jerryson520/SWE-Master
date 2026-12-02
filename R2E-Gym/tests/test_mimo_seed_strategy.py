import concurrent.futures
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tenacity import wait_none
from mimoagent.models.openai_chat import OpenAIChatModel
from mimoagent.agents.cc.cc_agent import CCAgent

ART = Path('/home/ecs-user/SWE-Master-artifacts/evaluations')
EXP = ART / 'mimo-official-prompt-seed-20261122-131336'
OLD = ART / 'qwen35-base-mimo-50-20261120'


def expected(iid, call):
    return int.from_bytes(hashlib.sha256(f'0:{iid}:{call}'.encode()).digest()[:4], 'big') % 2147483647


def response(content='done', tool_calls=None):
    message = SimpleNamespace(content=content, reasoning_content=None, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason='stop')],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


def model(strategy='fixed', seed=0):
    return OpenAIChatModel(model_name='fixture', seed_strategy=strategy,
                           model_kwargs={'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'EMPTY', 'seed': seed})


class SeedStrategyTests(unittest.TestCase):
    def test_default_fixed_wire_and_statistics(self):
        m = model(seed=42)
        messages = [{'role': 'user', 'content': 'fixture'}]
        with patch.object(m.client.chat.completions, 'create', return_value=response()) as call:
            m.query(messages)
            m.query(messages)
        self.assertEqual([c.kwargs for c in call.call_args_list],
                         [{'model': 'fixture', 'messages': messages, 'seed': 42}] * 2)
        self.assertEqual(m.n_calls, 2)
        self.assertEqual(m.token_stats.input_tokens, 20)

    def test_missing_seed_is_omitted_from_sdk_request(self):
        m = OpenAIChatModel(model_name='fixture', seed_strategy='fixed',
                           model_kwargs={'base_url': 'http://127.0.0.1:1/v1', 'api_key': 'EMPTY'})
        with patch.object(m.client.chat.completions, 'create', return_value=response()) as call:
            m.query([{'role': 'user', 'content': 'x'}])
        self.assertNotIn('seed', call.call_args.kwargs)
        self.assertNotIn('seed', call.call_args.kwargs.get('extra_body', {}))

    def test_fixed_explicit_call_override_preserved(self):
        m = model()
        with patch.object(m.client.chat.completions, 'create', return_value=response()) as call:
            m.query([{'role': 'user', 'content': 'x'}], seed=17)
        self.assertEqual(call.call_args.kwargs['seed'], 17)

    def test_all_291_historical_seed_values(self):
        ids = ['django__django-13363', 'django__django-14915', 'django__django-15022',
               'django__django-16493', 'pytest-dev__pytest-7571', 'sympy__sympy-16766']
        total = 0
        for iid in ids:
            old = [json.loads(line) for line in (OLD / 'tasks' / iid / 'requests.jsonl').read_text().splitlines()]
            seeds = [r['seed'] for r in old if r.get('kind') == 'request']
            m = model('legacy_derived'); m.set_seed_context(iid)
            with patch.object(m.client.chat.completions, 'create', return_value=response()) as call:
                for _ in seeds: m.query([{'role': 'user', 'content': 'x'}])
            self.assertEqual([c.kwargs['seed'] for c in call.call_args_list], seeds)
            total += len(seeds)
        self.assertEqual(total, 291)

    def test_transport_retry_reuses_logical_seed_and_audit_matches_sdk(self):
        iid = 'django__django-13363'; m = model('legacy_derived')
        with tempfile.TemporaryDirectory() as directory:
            audit = Path(directory) / 'seeds.jsonl'; m.set_seed_context(iid, audit)
            with patch.object(m.client.chat.completions, 'create',
                              side_effect=[RuntimeError('transient fixture'), response(), response()]) as call:
                with patch.object(m._query.retry, 'wait', wait_none()):
                    m.query([{'role': 'user', 'content': 'x'}])
                    m.query([{'role': 'user', 'content': 'y'}])
            rows = [json.loads(line) for line in audit.read_text().splitlines()]
        self.assertEqual([c.kwargs['seed'] for c in call.call_args_list],
                         [expected(iid, 1), expected(iid, 1), expected(iid, 2)])
        self.assertEqual([r['seed'] for r in rows], [c.kwargs['seed'] for c in call.call_args_list])
        self.assertEqual([(r['logical_call'], r['sdk_attempt']) for r in rows], [(1, 1), (1, 2), (2, 1)])
        self.assertEqual(m.n_calls, 2)

    def test_real_compact_summary_advances_seed_counter(self):
        class Environment:
            def get_template_vars(self): return {'cwd': '/testbed'}
        iid = 'compact-fixture'; m = model('legacy_derived'); m.set_seed_context(iid)
        compact = SimpleNamespace(id='call-compact', type='function',
                                  function=SimpleNamespace(name='Compact', arguments='{}'))
        replies = [response('', [compact]), response('Preserved issue and current state.'), response('finished')]
        agent = CCAgent(m, Environment(), tools=[{'tool': 'Compact'}], step_limit=5, show_context_usage=False)
        with patch.object(m.client.chat.completions, 'create', side_effect=replies) as call:
            status, _ = agent.run('Original fixture issue.')
        self.assertEqual(status, 'Idle'); self.assertEqual(agent._compact_count, 1)
        self.assertEqual([c.kwargs['seed'] for c in call.call_args_list], [expected(iid, n) for n in [1, 2, 3]])
        self.assertNotIn('tools', call.call_args_list[1].kwargs)

    def test_parallel_models_have_independent_task_counters(self):
        def check(iid):
            m = model('legacy_derived'); m.set_seed_context(iid)
            with patch.object(m.client.chat.completions, 'create', return_value=response()) as call:
                for _ in range(3): m.query([{'role': 'user', 'content': 'x'}])
            return iid, [c.kwargs['seed'] for c in call.call_args_list]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(check, [f'task-{i}' for i in range(8)]))
        for iid, seeds in results: self.assertEqual(seeds, [expected(iid, n) for n in [1, 2, 3]])

    def test_missing_context_and_invalid_policy_fail_before_request(self):
        m = model('legacy_derived')
        with patch.object(m.client.chat.completions, 'create') as call:
            with self.assertRaises(ValueError): m.query([{'role': 'user', 'content': 'x'}])
        call.assert_not_called()
        with self.assertRaises(ValueError): model('unknown')

    def test_official_tool_definitions_match_historical(self):
        import yaml, tarfile
        from mimoagent.tools.cc import CCToolRegistry
        root = Path('/home/ecs-user/SWE-Master/R2E-Gym')
        cfg = yaml.safe_load((EXP / 'official_fixed0/config.snapshot.yaml').read_text())
        definitions = CCToolRegistry.from_config(cfg['agent']['tools']).get_function_definitions()
        self.assertEqual(definitions, json.loads((EXP / 'historical-tool-definitions.json').read_text()))



if __name__ == '__main__': unittest.main()
