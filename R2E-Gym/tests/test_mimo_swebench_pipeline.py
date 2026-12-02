"""Exercise Verified collection and reporting boundaries without Docker."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import mimo_swebench
import run_mimo_swebench_verified as collector
import score_mimo_swebench_verified as scorer


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def public_row(instance_id="fixture__project-1"):
    return {
        "instance_id": instance_id,
        "problem_statement": "Fix the fixture.",
        "docker_image": "fixture:task",
        "base_commit": "a" * 40,
        "cwd": "/testbed",
        "dataset_type": "generic",
    }


def test_preflight_does_not_accept_head_output_after_command_failure(monkeypatch):
    results = iter((
        subprocess.CompletedProcess([], 0, "sha256:fixture\n", ""),
        subprocess.CompletedProcess([], 1, f"HEAD:{'a' * 40}\n", ""),
    ))
    monkeypatch.setattr(mimo_swebench.subprocess, "run", lambda *args, **kwargs: next(results))

    entry = mimo_swebench.inspect_task(public_row())
    assert entry["base_commit_available"] is False


def test_runner_uses_same_model_for_native_batch_and_export(monkeypatch, tmp_path):
    row = public_row()
    tasks = write_jsonl(tmp_path / "tasks.jsonl", [row])
    model = "fixture/model"
    patch = b"# patch fixture\n"
    generation = tmp_path / "generation" / row["instance_id"]
    generation.mkdir(parents=True)
    (generation / "model.patch").write_bytes(patch)
    status = {"success": True, "sha256": hashlib.sha256(patch).hexdigest()}
    (generation / f"{row['instance_id']}.traj.json").write_text(
        json.dumps({"info": {"patch_export": status}})
    )
    monkeypatch.setattr(sys, "argv", [
        "runner", "--tasks", str(tasks), "--config", "example.yaml",
        "--output", str(tmp_path), "--model", model, "--skip-preflight",
    ])

    def run(command, **kwargs):
        assert command[2:4] == ["-m", "mimoagent.run.extra.batch"]
        assert command[-2:] == ["--model", model]
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(collector.subprocess, "run", run)
    assert collector.main() == 0
    assert json.loads((tmp_path / "predictions.jsonl").read_text()) == {
        "instance_id": row["instance_id"], "model_name_or_path": model,
        "model_patch": patch.decode(),
    }
    (generation / "model.patch").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inconsistent patch export"):
        mimo_swebench.predictions(tasks, tmp_path / "generation", tmp_path / "invalid.jsonl", model)
    assert not (tmp_path / "invalid.jsonl").exists()


def test_official_report_counts_graded_and_empty_patches(monkeypatch, tmp_path):
    dataset = write_jsonl(tmp_path / "scoring.jsonl", [
        {"instance_id": "case1"}, {"instance_id": "case2"},
    ])
    predictions = write_jsonl(tmp_path / "predictions.jsonl", [
        {"instance_id": "case1", "model_name_or_path": "fixture", "model_patch": "patch\n"},
        {"instance_id": "case2", "model_name_or_path": "fixture", "model_patch": " \n"},
    ])
    output = tmp_path / "out"
    checked_images = []
    client = SimpleNamespace(
        images=SimpleNamespace(get=checked_images.append, list=lambda **kwargs: []),
        containers=SimpleNamespace(list=lambda **kwargs: []),
        close=lambda: None,
    )
    monkeypatch.setattr(scorer.docker, "from_env", lambda **kwargs: client)
    monkeypatch.setattr(scorer, "install_official_parser_compat", lambda: None)
    monkeypatch.setattr(scorer.official, "make_official_eval_spec", lambda row, namespace: (
        SimpleNamespace(instance_id=row["instance_id"], instance_image_key=f"{namespace}/{row['instance_id']}")
    ))

    class InlinePool:
        def __init__(self, *, initializer, **kwargs):
            initializer()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(scorer.concurrent.futures, "ProcessPoolExecutor", InlinePool)

    def run_instance(spec, prediction, rm_image, force_rebuild, client, run_id, timeout, rewrite_reports):
        assert spec.instance_id == "case1"
        assert prediction["model_patch"] == "patch\n"
        assert rm_image is False and force_rebuild is False and rewrite_reports is False
        report = Path("logs/run_evaluation") / run_id / "fixture/case1/report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"case1": {"resolved": False}}))
        return "case1", {"case1": {"resolved": False}}

    monkeypatch.setattr(scorer.run_evaluation, "run_instance", run_instance)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "scorer", "--dataset", str(dataset), "--predictions", str(predictions),
        "--output", str(output), "--run-id", "fixture-run", "--namespace", "local",
    ])
    assert scorer.main() == 0

    summary = json.loads((output / "score-summary.json").read_text())
    official = json.loads(Path(summary["official_report"]).read_text())
    assert checked_images == ["local/case1", "local/case2"]
    assert (summary["tasks"], summary["nonempty"], summary["reports"], summary["resolved"]) == (2, 1, 1, 0)
    assert not summary["errors"]
    assert official["empty_patch_ids"] == ["case2"]
    assert official["unresolved_ids"] == ["case1"]
