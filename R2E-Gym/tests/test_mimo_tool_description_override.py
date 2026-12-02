import copy
import json
import unittest
from pathlib import Path
import yaml
from mimoagent.tools.cc import CCToolRegistry
from mimoagent.tools.registry import ToolRegistry
from mimoagent.tools.cc.bash import BashTool
from mimoagent.tools.base import ToolException

EXP = Path('/home/ecs-user/SWE-Master-artifacts/evaluations/mimo-official-prompt-seed-20261122-131336')
PREVIOUS = Path('/home/ecs-user/SWE-Master-artifacts/evaluations/mimo-seed-compare-20261122-113948')


class DescriptionOverrideTests(unittest.TestCase):
    def configs(self):
        return [yaml.safe_load((EXP / name / 'config.snapshot.yaml').read_text())
                for name in ['official_no_seed', 'modified_no_seed']]

    def test_both_prompt_sets_match_saved_evidence_exactly(self):
        official, modified = self.configs()
        a = CCToolRegistry.from_config(official['agent']['tools']).get_function_definitions()
        b = CCToolRegistry.from_config(modified['agent']['tools']).get_function_definitions()
        self.assertEqual(a, json.loads((EXP / 'historical-tool-definitions.json').read_text()))
        self.assertEqual(b, json.loads((PREVIOUS / 'tool-definitions.json').read_text()))

    def test_only_two_descriptions_change_and_execution_classes_are_shared(self):
        official, modified = self.configs()
        a = CCToolRegistry.from_config(official['agent']['tools'])
        b = CCToolRegistry.from_config(modified['agent']['tools'])
        changed = []
        for x, y in zip(a.get_function_definitions(), b.get_function_definitions()):
            name = x['function']['name']
            if x != y:
                changed.append(name)
                x = copy.deepcopy(x); x['function']['description'] = y['function']['description']
                self.assertEqual(x, y)
            self.assertIs(type(a.get(name)), type(b.get(name)))
            self.assertEqual(a.get(name).config, b.get(name).config)
        self.assertEqual(changed, ['Bash', 'Edit'])

    def test_configurations_differ_only_in_descriptions_and_endpoint(self):
        a, b = copy.deepcopy(self.configs())
        for tool in b['agent']['tools']: tool.pop('description_override', None)
        b['model']['model_kwargs']['base_url'] = a['model']['model_kwargs']['base_url']
        self.assertEqual(a, b)
        for cfg in [a, b]: self.assertNotIn('seed', cfg['model']['model_kwargs'])

    def test_override_is_registry_local_and_returned_definitions_are_fresh(self):
        a = CCToolRegistry.from_config([{'tool': 'Bash', 'description_override': ''}])
        b = CCToolRegistry.from_config([{'tool': 'Bash'}])
        self.assertEqual(a.get_function_definitions()[0]['function']['description'], '')
        self.assertEqual(b.get_function_definitions()[0]['function']['description'], BashTool().description)
        self.assertEqual(a.get('Bash').description, b.get('Bash').description)
        definition = a.get_function_definitions()[0]; definition['function']['description'] = 'mutated'
        self.assertEqual(a.get_function_definitions()[0]['function']['description'], '')

    def test_generic_registry_and_invalid_override(self):
        registry = ToolRegistry.from_config([{'tool': 'bash', 'description_override': 'generic custom'}])
        self.assertEqual(registry.get_function_definitions()[0]['function']['description'], 'generic custom')
        registry = ToolRegistry()
        with self.assertRaises(ToolException): registry.register(BashTool(), description_override=123)
        self.assertEqual(registry.list_tools(), [])


if __name__ == '__main__': unittest.main()
