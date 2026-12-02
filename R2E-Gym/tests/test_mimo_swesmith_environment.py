"""Exercise the prepared-ref layout and real Git commands without Docker or a teacher."""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import subprocess

import pytest

from mimoagent.environments.datasets import DATASET_REGISTRY, create_from_registry
from r2egym.imageprep.sanitization import build_swesmith_sanitize_command


IMAGE = "registry.example/smith@sha256:" + "a" * 64
IMAGE_ID = "sha256:" + "b" * 64


class LocalContainer:
    """Map the few absolute container paths used by the adapter into a temp directory."""

    def __init__(self, root):
        self.root = root
        self.work = root / "testbed"
        self.work.mkdir(parents=True)
        for path in ("home", "tmp", "opt/r2egym", "etc/profile.d"):
            (root / path).mkdir(parents=True)
        self.config = SimpleNamespace(image=IMAGE, cwd="/testbed", env={}, executable="docker")
        self.container_id = "fixture"
        self.process_env = {**os.environ, "HOME": str(root / "home"), "TMPDIR": str(root / "tmp"),
                            "GIT_CONFIG_NOSYSTEM": "1"}

    def start(self):
        pass

    def git(self, *args, check=True):
        return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=t@example.test", *args],
                              cwd=self.work, env=self.process_env, capture_output=True,
                              text=True, check=check)

    def execute(self, command, cwd=None, timeout=None):
        for name in ("/testbed", "/opt/r2egym", "/tmp/mimo-index", "/etc/profile.d"):
            command = command.replace(name, str(self.root) + name)
        p = subprocess.run(["bash", "-c", command], cwd=self.work, env=self.process_env,
                           capture_output=True, text=True, timeout=timeout)
        return {"returncode": p.returncode, "output": p.stdout + p.stderr}


def prepared_repo(root, *, submodule=False):
    container = LocalContainer(root)
    container.git("init", "-q")
    (container.work / ".gitignore").write_text("tracked.bin\n")
    (container.work / "tracked.bin").write_text("tracked despite ignore\n")
    (container.work / "project.py").write_text("correct\n")
    (container.work / "hidden_test.py").write_text("target\n")
    if submodule:
        module = container.work / "module"
        module.mkdir()
        container.git("-C", "module", "init", "-q")
        (module / "file").write_text("original\n")
        container.git("-C", "module", "add", "file")
        container.git("-C", "module", "commit", "-qm", "module baseline")
        (container.work / ".gitmodules").write_text(
            '[submodule "module"]\n\tpath = module\n\turl = ./module\n\tignore = all\n'
        )
    container.git("add", "-A")
    container.git("add", "-f", "tracked.bin")
    container.git("commit", "-qm", "working repo")
    clean = container.git("rev-parse", "HEAD").stdout.strip()
    for iid in ("A", "B"):
        container.git("checkout", "-q", "--detach", clean)
        (container.work / "project.py").write_text(f"bug-{iid}\n")
        container.git("commit", "-qam", "Bug Patch")
        container.git("rm", "hidden_test.py")
        container.git("commit", "-qm", "remove hidden test")
        container.git("update-ref", f"refs/r2egym/instances/{iid}", "HEAD")
    container.git("checkout", "-q", "--detach", clean)
    container.git("remote", "add", "origin", "https://example.invalid/repo")
    return container


@pytest.fixture
def inspected(monkeypatch):
    record = {"Image": IMAGE_ID, "Mounts": [],
              "HostConfig": {"NetworkMode": "none", "Privileged": False}}

    def inspect(args, **kwargs):
        if args[:2] == ["docker", "inspect"]:
            return json.dumps([record])
        assert args[:3] == ["docker", "image", "inspect"] and args[-1] == IMAGE
        return IMAGE_ID

    monkeypatch.setattr("mimoagent.environments.datasets.swesmith.subprocess.check_output", inspect)
    return record


def environment(container, iid):
    return create_from_registry("swesmith", container, {
        "instance_id": iid, "dataset_type": "swesmith", "docker_image": IMAGE,
        "cwd": "/testbed", "problem_statement": "fix the problem"
    })


def test_two_tasks_share_image_and_export_committed_changes(tmp_path, inspected, monkeypatch):
    original = prepared_repo(tmp_path / "prepared")
    digests = original.git("rev-list", "--all").stdout.splitlines()
    baseline_trees = {}
    for iid in ("A", "B"):
        container = LocalContainer(tmp_path / iid)
        shutil.copytree(original.work, container.work, dirs_exist_ok=True)
        profile = container.root / "etc/profile.d/r2egym-offline.sh"
        profile.write_text("export GOFLAGS=-mod=mod\nexport GOWORK=off\n")
        for name in ("image-manifest.json", "instances.txt"):
            (container.root / "opt/r2egym" / name).write_text("private")
        env = environment(container, iid)
        snapshots = []
        snapshot = env._snapshot_patch_tree

        def record_snapshot(baseline="HEAD"):
            snapshots.append(baseline)
            return snapshot(baseline)

        monkeypatch.setattr(env, "_snapshot_patch_tree", record_snapshot)
        expected = container.git("rev-parse", f"refs/r2egym/instances/{iid}^{{tree}}").stdout.strip()
        env.setup_environment()
        assert snapshots == []
        assert isinstance(env, DATASET_REGISTRY["swesmith"])
        assert env.initialization_receipt == {
            "dataset_type": "swesmith", "instance_id": iid,
            "docker_image": IMAGE, "baseline_commit": container.git("rev-parse", "HEAD").stdout.strip(),
            "agent_tree": expected,
        }
        baseline_trees[iid] = env._patch_baseline_tree
        assert baseline_trees[iid] == expected
        assert (container.work / "project.py").read_text() == f"bug-{iid}\n"
        assert not (container.work / "hidden_test.py").exists()
        assert not list((container.root / "opt/r2egym").iterdir())
        assert container.config.env == {"GOFLAGS": "-mod=mod", "GOWORK": "off"}
        assert container.git("rev-list", "--all", "--count").stdout.strip() == "1"
        assert container.git("remote").stdout == ""
        for old in digests:
            assert container.git("cat-file", "-e", old, check=False).returncode != 0
        (container.work / "project.py").write_text("correct\n")
        container.git("commit", "-qam", "my fix")
        (container.work / "new.py").write_text("new untracked code\n")
        patch, error = env._capture_model_diff()
        assert snapshots == [expected]
        assert error == "" and f"-bug-{iid}\n+correct\n" in patch
        assert "diff --git a/new.py b/new.py" in patch and "+new untracked code" in patch
        assert "hidden_test" not in patch
    assert baseline_trees["A"] != baseline_trees["B"]


@pytest.mark.parametrize("change", [
    "ignored_tracked", "untracked", "committed", "assume_unchanged", "skip_worktree", "submodule",
])
def test_setup_hook_changes_invalidate_receipt(tmp_path, inspected, monkeypatch, change):
    c = prepared_repo(tmp_path / "fixture", submodule=change == "submodule")
    env = environment(c, "A")
    env.anti_hack_cleanup = True

    def change_after_sanitization():
        if change == "untracked":
            c.git("config", "status.showUntrackedFiles", "no")
            (c.work / "extra.txt").write_text("stray\n")
        elif change == "committed":
            c.git("commit", "--allow-empty", "-qm", "unexpected HEAD")
        elif change == "submodule":
            (c.work / "module/file").write_text("changed\n")
        else:
            if change in ("assume_unchanged", "skip_worktree"):
                c.git("update-index", "--" + change.replace("_", "-"), "tracked.bin")
            (c.work / "tracked.bin").write_text("changed despite ignore\n")

    monkeypatch.setattr(env, "_run_build_env_anti_hack_cleanup", change_after_sanitization)
    with pytest.raises(RuntimeError, match="public task tree"):
        env.setup_environment()
    assert env.initialization_receipt is None and env._patch_baseline_tree is None
    assert env._capture_model_diff()[1]


def test_baseline_check_requires_explicit_confirmation(tmp_path, inspected, monkeypatch):
    c = prepared_repo(tmp_path / "fixture")
    env = environment(c, "A")
    execute = env.execute

    def drop_confirmation(command, **kwargs):
        result = execute(command, **kwargs)
        if "MIMO_SWESMITH_CLEAN" in command:
            assert result["returncode"] == 0
            result["output"] = ""
        return result

    monkeypatch.setattr(env, "execute", drop_confirmation)
    with pytest.raises(RuntimeError, match="public task tree"):
        env.setup_environment()
    assert env.initialization_receipt is None and env._patch_baseline_tree is None


def test_audit_keeps_bug_parent_and_tests(tmp_path):
    c = prepared_repo(tmp_path/"fixture")
    result = c.execute(build_swesmith_sanitize_command("A"))
    assert result["returncode"] == 0, result
    assert (c.work / "hidden_test.py").is_file()
    assert (c.work / "project.py").read_text() == "bug-A\n"


def test_unsafe_or_missing_ref_never_records_a_baseline(tmp_path, inspected):
    c = prepared_repo(tmp_path/"fixture")
    with pytest.raises(ValueError, match="instance_id"):
        environment(c, "../invalid")
    env = environment(c, "missing")
    with pytest.raises(RuntimeError, match="checkout/sanitization"):
        env.setup_environment()
    assert env.initialization_receipt is None and env._patch_baseline_tree is None


@pytest.mark.parametrize("mutate", ["privileged", "bind", "wrong_image", "network"])
def test_unsafe_container_stops_before_checkout(tmp_path, inspected, mutate):
    c = prepared_repo(tmp_path/"fixture")
    if mutate == "privileged":
        inspected["HostConfig"]["Privileged"] = True
    elif mutate == "bind":
        inspected["Mounts"].append({"Type": "bind"})
    elif mutate == "wrong_image":
        inspected["Image"] = "different"
    else:
        inspected["HostConfig"]["NetworkMode"] = "bridge"
    env = environment(c, "A")
    with pytest.raises(RuntimeError, match="isolation"):
        env.setup_environment()
    assert env.initialization_receipt is None
    assert c.git("rev-parse", "--verify", "refs/r2egym/instances/B").returncode == 0
