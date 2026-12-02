import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mimo_dataset_common import public_task, validate_public_tasks
from prepare_mimo_swesmith_tasks import Image, SANITIZATION, load_gates, pilot_selection, publish, select


def test_generic_and_smith_working_tree_contracts():
    fields = {"instance_id": "example__1", "problem_statement": "issue", "docker_image": "reg/repo:tag@sha256:" + "0"*64}
    row = public_task(**fields, dataset_type="swesmith")
    assert set(row) == {"instance_id", "problem_statement", "docker_image", "dataset_type", "cwd"}
    with pytest.raises(ValueError):
        validate_public_tasks([dict(row, patch="gold")])
    with pytest.raises(ValueError):
        validate_public_tasks([dict(row, docker_image="reg/repo:latest")])
    with pytest.raises(ValueError):
        public_task(**fields)
    assert public_task(**fields, base_commit="abc")["dataset_type"] == "generic"


def test_selection_is_deterministic_capacity_aware_and_covers_groups():
    groups = {"z": ["e"], "b": ["y", "b", "w"], "a": ["n", "k", "i", "s", "p", "j", "u"]}
    ids = select(groups, 7, 42)
    assert ids == select({group: list(reversed(rows)) for group, rows in reversed(list(groups.items()))}, 7, 42)
    assert len(ids) == len(set(ids)) == 7
    assert [len(set(ids).intersection(groups[g])) for g in ("z","b","a")] == [1,2,4]
    assert select(groups, 7, 41) != ids
    assert len(select(groups, 3, 42)) == 3
    assert len(select(groups, 11, 42)) == 11


def test_report_disagreement_fails_closed(tmp_path):
    source = "src"
    passed = dict(status="passed", functional_audit_passed=True, sanitization_passed=True,
                  sanitization_version=SANITIZATION, f2p=1, p2p=2)
    group = dict(sanitized_instance_ids=["x"], instance_ids=["x"], task_audit={"x": passed},
                 source_image=source, status="published", agent_exposable=False, isolation_verified=True,
                 sanitization_version=SANITIZATION, prepared_tag_reference="reg/repo:tag",
                 prepared_digest="sha256:"+"1"*64, repo="r", profile="python",
                 offline_verification=dict(passed=True, network_blocked=True))
    gated = dict(schema_version="swesmith-offline-image-v2", dataset_type="swesmith",
                 sanitization_version=SANITIZATION, images={source: group})
    (tmp_path / "all-gated-v3.json").write_text(json.dumps(gated))
    r = dict(schema_version="swesmith-offline-audit-v3", images={source: dict(status="passed",
             verification=dict(passed=True, checks=dict(tasks={"x": dict(passed)})))})
    report = tmp_path / "all-audit-v3.json"
    report.write_text(json.dumps(r))
    assert set(load_gates(tmp_path)[0]) == {"x"}
    r["images"][source]["verification"]["checks"]["tasks"]["x"]["functional_audit_passed"] = False
    report.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="disagree"):
        load_gates(tmp_path)


def test_pilot_pairs_and_private_atomic_exports(tmp_path):
    one = Image("py", "py@sha", "py", "python")
    two = Image("go", "go@sha", "go", "go")
    assert pilot_selection(["a","b","c"], {"a":one,"b":two,"c":one}) == ["a","c","b"]
    rows = {"tasks2.jsonl": [{"instance_id":"a"},{"instance_id":"b"}]}
    out = tmp_path / "roster"
    assert publish(out, rows) == publish(out, rows)
    with pytest.raises(ValueError, match="differs"):
        publish(out, {"tasks2.jsonl": [{"instance_id":"changed"}]})
    assert [json.loads(l)["instance_id"] for l in (out / "tasks2.jsonl").read_text().splitlines()] == ["a","b"]
