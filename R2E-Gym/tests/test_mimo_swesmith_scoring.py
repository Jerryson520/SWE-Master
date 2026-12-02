"""Verify SWE-smith scoring with a real local Git repo and native trace fixtures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("smith_score", ROOT / "scripts/score_mimo_swesmith_rollouts.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)

IID = "owner__repo.abcd"
IMAGE = "local/repo:prepared@sha256:" + "d" * 64
ROW = dict(instance_id=IID, repo="owner/repo", docker_image=IMAGE,
           FAIL_TO_PASS=["fix"], PASS_TO_PASS=["regression"])
PROFILE = SimpleNamespace(log_parser=json.loads, get_test_files=lambda row: (["test.py"], ["test.py"]))


def receipt(tree):
    return dict(dataset_type="swesmith", instance_id=IID, docker_image=IMAGE,
                baseline_commit="b" * 40, agent_tree=tree)


def make_delivery(gen, unit, data):
    directory = gen / unit
    directory.mkdir(parents=True)
    exported = dict(success=True, sha256=hashlib.sha256(data).hexdigest(), swesmith=receipt("a" * 40))
    info = dict(exit_status="Idle", patch_export=exported,
                request_trace=dict(attempt_id="pilot", request_count=1, complete=True,
                                   instance_id=IID, unit_id=unit,
                                   rollout_idx=None if unit == IID else int(unit.rsplit("_", 1)[1])))
    trajectory = dict(instance_id=IID, info=info, trajectory_format="mimoagent")
    (directory / f"{IID}.traj.json").write_text(json.dumps(trajectory))
    (directory / "model.patch").write_bytes(data)
    (directory / "requests.jsonl").write_text("\n".join(json.dumps(dict(
        attempt_id="pilot", kind=kind, request_id="1", complete=True))
        for kind in ("rollout_start", "request", "response", "rollout_end")))
    return directory


@pytest.mark.parametrize("num,index", [(1, 0), (3, 2)])
def test_native_delivery_layout_cache_and_digest(tmp_path, num, index):
    gen, output = tmp_path / "generation", tmp_path / "scores"
    unit = IID if num == 1 else f"{IID}/rollout_{index}"
    directory = make_delivery(gen, unit, b"candidate patch")
    args = dict(num_rollouts=num, generation=gen, output=output, timeout=5)
    with patch.object(score, "grade", return_value={"reward": 1}) as grade:
        assert score.score_unit(ROW, index, **args)["reward"] == 1
        assert score.score_unit(ROW, index, **args)["reward"] == 1
        grade.assert_called_once()
        other = {**ROW, "docker_image": IMAGE[:-1] + "e"}
        assert score.score_unit(other, index, **args)["stage"] == "delivery"
        (directory / "model.patch").write_bytes(b"tampered")
        assert score.score_unit(ROW, index, **args)["reward"] is None
        grade.assert_called_once()


def test_offline_scoring_restores_private_test(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def run(command):
        return subprocess.run(command, shell=True, cwd=repo, text=True, capture_output=True)

    def git(cmd):
        completed = run("git " + cmd)
        assert completed.returncode == 0, completed.stderr
        return completed.stdout.strip()

    git("init -q")
    git("config user.email fixture@example.com")
    git("config user.name fixture")
    (repo / "app.py").write_text("broken\n")
    (repo / "test.py").write_text("real tests\n")
    git("add -A")
    git("commit -qm bug")
    git("rm test.py")
    git("commit -qm hide")
    git("update-ref refs/r2egym/instances/" + IID + " HEAD")
    tip = git("rev-parse HEAD^{tree}")
    git("checkout --detach HEAD~1")
    (repo / "app.py").write_text("fixed\n")
    (repo / "test.py").write_text("tampered\n")
    candidate = git("diff") + "\n"
    git("restore -- .")
    patch_path = tmp_path / "candidate.patch"

    def execute(container, command, timeout=None):
        command = command.replace("/testbed", shlex.quote(str(repo))).replace(
            "/tmp/mimo-candidate.patch", shlex.quote(str(patch_path)))
        completed = run(command)
        return completed.returncode, completed.stdout + completed.stderr

    def checked(*args):
        code, out = execute(*args)
        assert code == 0, out
        return out

    test_command = """grep -qx 'real tests' test.py || exit 2
if grep -qx fixed app.py; then echo '{"fix":"PASSED","regression":"PASSED"}'
else echo '{"fix":"FAILED","regression":"PASSED"}'; exit 1; fi"""
    monkeypatch.setattr(score, "_exec", checked)
    monkeypatch.setattr(score, "_exec_result", execute)
    monkeypatch.setattr(score, "_runtime_command", lambda row: (PROFILE, test_command))
    monkeypatch.setattr(score, "put_patch", lambda c, data: patch_path.write_bytes(data))
    with pytest.raises(ValueError, match="tip"):
        score.score_container(None, ROW, b"", receipt("f"*40), tmp_path, 5)
    assert score.score_container(None, ROW, b"", receipt(tip), tmp_path, 5)["reward"] == 0
    assert score.score_container(None, ROW, candidate.encode(), receipt(tip), tmp_path, 5)["reward"] == 1
    assert (repo / "test.py").read_text() == "real tests\n"
    monkeypatch.setattr(score, "_runtime_command", lambda row: (PROFILE, "exit 124"))
    with pytest.raises(score.OfflineVerificationError, match="timed out"):
        score.score_container(None, ROW, b"", receipt(tip), tmp_path, 5)


def test_pr_and_incomplete_parser():
    pr = {**ROW, "instance_id": "owner__repo.pr_123", "PASS_TO_PASS": []}
    assert score.grade_statuses(pr, PROFILE, '{"fix":"PASSED"}')["reward"] == 1
    with pytest.raises(score.OfflineVerificationError, match="missing"):
        score.grade_statuses(ROW, PROFILE, '{"fix":"PASSED"}')
