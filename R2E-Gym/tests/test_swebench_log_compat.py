from types import SimpleNamespace

from swebench.harness.log_parsers import MAP_REPO_TO_PARSER

from swebench_log_compat import install_official_parser_compat, normalize_legacy_pytest_output


def test_legacy_results_keep_node_ids_and_statuses():
    raw = "tests/test_x.py::test_a PASSED\ntests/test_x.py::test_b FAILED\ntests/test_x.py::test_c ERROR\n"
    parsed = MAP_REPO_TO_PARSER["astropy/astropy"](normalize_legacy_pytest_output(raw), SimpleNamespace())
    assert parsed == {"tests/test_x.py::test_a": "PASSED", "tests/test_x.py::test_b": "FAILED", "tests/test_x.py::test_c": "ERROR"}


def test_modern_output_and_non_results_remain_unchanged():
    raw = "PASSED tests/test_x.py::test_a\nFAILED tests/test_x.py::test_b - reason\n8 passed, 1 skipped\nordinary diagnostic mentioning PASSED\n"
    assert normalize_legacy_pytest_output(raw) == raw


def test_parameter_ids_and_progress_are_preserved():
    assert normalize_legacy_pytest_output("tests/test_x.py::test_a[param with spaces] FAILED [ 50%]") == "FAILED tests/test_x.py::test_a[param with spaces]"


def test_official_parser_compat_wraps_each_parser_once(monkeypatch):
    from swebench.harness import log_parsers

    repo = "astropy/astropy"
    monkeypatch.setattr(log_parsers, "MAP_REPO_TO_PARSER", {repo: MAP_REPO_TO_PARSER[repo]})
    install_official_parser_compat()
    parser = log_parsers.MAP_REPO_TO_PARSER[repo]
    install_official_parser_compat()

    assert log_parsers.MAP_REPO_TO_PARSER[repo] is parser
    assert parser("tests/test_x.py::test_a FAILED", SimpleNamespace()) == {
        "tests/test_x.py::test_a": "FAILED",
    }
