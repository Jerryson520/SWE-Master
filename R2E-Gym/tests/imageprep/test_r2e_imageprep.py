from __future__ import annotations

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from r2egym.imageprep.r2e_tasks import load_r2e_tasks


def test_r2e_roster_can_skip_parsed_commit_without_changing_full_rows(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = []
    for index in range(2):
        commit_hash = f"{index + 1:040x}"
        parsed_commit = {
            "old_commit_hash": "a" * 40,
            "new_commit_hash": commit_hash,
            "commit_message": "test fixture",
            "commit_date": "2026-01-01T00:00:00Z",
            "file_diffs": [],
        }
        rows.append({
            "docker_image": f"fixture/repo:{commit_hash}",
            "repo_name": "repo",
            "commit_hash": commit_hash,
            "problem_statement": f"Task {index}",
            "parsed_commit_content": json.dumps(parsed_commit),
            "expected_output_json": json.dumps({"test": "PASSED"}),
            "extra_column": "kept by existing image builders",
        })
    shard = data_dir / "train-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), shard)
    instance_id = f"r2egym__repo__{rows[1]['commit_hash']}"

    full_rows, fingerprints = load_r2e_tasks(tmp_path)
    full = next(row for row in full_rows if row["instance_id"] == instance_id)
    projected, projected_fingerprints = load_r2e_tasks(
        tmp_path, instance_ids={instance_id}, load_parsed_commit=False
    )

    assert len(full_rows) == 2
    assert full == dict(rows[1], instance_id=instance_id)
    assert fingerprints == projected_fingerprints == {
        shard.name: hashlib.sha256(shard.read_bytes()).hexdigest()
    }
    assert len(projected) == 1
    assert projected[0]["instance_id"] == instance_id
    assert projected[0]["expected_output_json"] == full["expected_output_json"]
    assert projected[0]["_parsed_commit_omitted"] is True
    assert "parsed_commit_content" not in projected[0]

    with pytest.raises(ValueError, match="not in the selected R2E task set"):
        load_r2e_tasks(tmp_path, instance_ids={"unknown"}, load_parsed_commit=False)
