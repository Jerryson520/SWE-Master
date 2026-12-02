"""Adapt legacy verbose pytest result lines for official SWE-bench parsers.

Only reorder explicit node-id/status lines. Never infer a passing test from
exit codes or aggregate counts; retain unrecognized lines unchanged.
"""
import re

_LEGACY_RESULT = re.compile(
    r"^(\S+::.*?)\s+(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)"
    r"(?:\s+\[\s*\d+%\])?\s*$"
)


def normalize_legacy_pytest_output(content: str) -> str:
    def convert(match):
        return match.group(2) + " " + match.group(1)
    return "\n".join(
        _LEGACY_RESULT.sub(convert, line) for line in content.split("\n")
    )


def install_official_parser_compat():
    """Keep official grading while accepting legacy verbose pytest output."""
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    for repo, parser in list(MAP_REPO_TO_PARSER.items()):
        if getattr(parser, "_legacy_pytest_compat", False):
            continue
        def compatible(content, test_spec, _parser=parser):
            return _parser(normalize_legacy_pytest_output(content), test_spec)
        compatible._legacy_pytest_compat = True
        MAP_REPO_TO_PARSER[repo] = compatible
