"""MiMo setup for one public SWE-smith task from a shared prepared image."""

from __future__ import annotations

import json
import re
import subprocess

from mimoagent.environments.datasets.base import DatasetEnvironment

_SHA = re.compile(r"[0-9a-f]{40}")
_IMAGE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
_INSTANCE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9._-]*")


class SWESmithEnvironment(DatasetEnvironment):
    """Materialize the public task in a private, offline Docker container."""

    CAPTURE_FROM_INITIAL_TREE = True
    PATCH_CAPTURE_TIMEOUT_SECONDS = 900
    HAS_VERIFIER = False

    def __init__(self, base_env, instance: dict):
        super().__init__(base_env, instance)
        self.initialization_receipt: dict | None = None
        if not _INSTANCE.fullmatch(self.instance_id):
            raise ValueError(f"invalid SWE-smith instance_id: {self.instance_id!r}")
        self.image_ref = instance.get("docker_image", "")
        if not _IMAGE.fullmatch(self.image_ref) or self.env.config.image != self.image_ref:
            raise ValueError("SWE-smith requires the task's digest-pinned prepared image")
        if self.env.config.cwd != self.REPO_PATH:
            raise ValueError("SWE-smith requires cwd=/testbed")

    def setup_environment(self) -> None:
        self._patch_baseline_tree = None
        try:
            super().setup_environment()
        except BaseException:
            self.initialization_receipt = None
            raise

    def _record_patch_baseline(self) -> None:
        # Sanitization already hashed the tracked files and verified their tree.
        # Check the live checkout after all setup hooks, using that fresh index.
        receipt = self.initialization_receipt
        if receipt is None:
            raise RuntimeError(f"{self.instance_id}: missing SWE-smith baseline receipt")
        command = (
            "set -eo pipefail; "
            # Assume-unchanged and skip-worktree entries can conceal edits.
            "git ls-files -v | LC_ALL=C awk 'substr($0,1,2) != \"H \" {bad=1} END {exit bad}'; "
            "changes=$(git -c core.fsmonitor=false -c core.untrackedCache=false "
            "-c core.trustctime=true -c core.checkStat=default -c core.fileMode=false "
            "status --porcelain=v1 --untracked-files=all --ignore-submodules=none --no-renames); "
            "test -z \"$changes\"; head=$(git rev-parse --verify HEAD); "
            "tree=$(git rev-parse --verify 'HEAD^{tree}'); "
            "printf 'MIMO_SWESMITH_CLEAN %s %s\\n' \"$head\" \"$tree\""
        )
        result = self.execute(command, cwd=self.repo_path, timeout=self.PATCH_CAPTURE_TIMEOUT_SECONDS)
        expected = f"MIMO_SWESMITH_CLEAN {receipt['baseline_commit']} {receipt['agent_tree']}"
        confirmations = [line for line in str(result.get("output", "")).splitlines()
                         if line.startswith("MIMO_SWESMITH_CLEAN ")]
        if (result.get("returncode") != 0 or result.get("reason") not in (None, "", "ok")
                or confirmations != [expected]):
            raise RuntimeError(f"{self.instance_id}: cannot verify workspace against the public task tree")
        self._patch_baseline_tree = receipt["agent_tree"]

    def _check_container(self) -> None:
        """Inspect the running container on the same Docker daemon used by MiMo."""
        executable = self.env.config.executable
        container = json.loads(subprocess.check_output(
            [executable, "inspect", "--type", "container", self.env.container_id],
            text=True, timeout=30,
        ))[0]
        image_id = subprocess.check_output(
            [executable, "image", "inspect", "--format", "{{.Id}}", self.image_ref],
            text=True, timeout=30,
        ).strip()
        host = container["HostConfig"]
        if (container["Image"] != image_id
                or host["NetworkMode"] != "none" or host["Privileged"]
                or container["Mounts"] or host.get("CapAdd") or host.get("Devices")
                or any(host.get(key) == "host" for key in ("PidMode", "IpcMode", "UTSMode"))):
            raise RuntimeError(f"{self.instance_id}: unexpected image or container isolation settings")

    def _setup_dataset_specific(self) -> None:
        # Import the local image adapter only for SWE-smith. The other MiMo
        # datasets can still be used from a standalone MiMo installation.
        from r2egym.imageprep.sanitization import build_swesmith_sanitize_command

        self.initialization_receipt = None
        self._check_container()
        command = build_swesmith_sanitize_command(self.instance_id, task_version="agent")
        # The profile script in prepared Go images can contain repository-specific
        # offline module flags. Docker exec uses bash -c, so relay those two flags
        # explicitly to later tool calls; never source arbitrary repository code.
        command += (
            '; printf "MIMO_SWESMITH_BASELINE %s %s\\n" "$(git rev-parse HEAD)" "$(git rev-parse HEAD^{tree})"; '
            "if [ -r /etc/profile.d/r2egym-offline.sh ]; then "
            "grep -Fx -e 'export GOFLAGS=-mod=mod' -e 'export GOWORK=off' "
            "/etc/profile.d/r2egym-offline.sh || true; fi"
        )
        result = self.execute(command, cwd=self.REPO_PATH, timeout=300)
        if result.get("returncode") != 0 or result.get("reason") not in (None, "", "ok"):
            raise RuntimeError(f"{self.instance_id}: SWE-smith task checkout/sanitization failed: "
                               f"{str(result.get('output', ''))[-1000:]}")
        lines = result["output"].splitlines()
        receipt_lines = [line.split() for line in lines if line.startswith("MIMO_SWESMITH_BASELINE ")]
        if len(receipt_lines) != 1 or len(receipt_lines[0]) != 3:
            raise RuntimeError(f"{self.instance_id}: missing SWE-smith baseline receipt")
        _, head, tree = receipt_lines[0]
        if not _SHA.fullmatch(head) or not _SHA.fullmatch(tree):
            raise RuntimeError(f"{self.instance_id}: invalid SWE-smith baseline receipt")
        env = self.env.config.env.copy()
        for setting in ("GOFLAGS=-mod=mod", "GOWORK=off"):
            if f"export {setting}" in lines:
                key, value = setting.split("=", 1)
                env[key] = value
        self.env.config.env = env
        self.initialization_receipt = {
            "dataset_type": "swesmith", "instance_id": self.instance_id,
            "docker_image": self.image_ref, "baseline_commit": head, "agent_tree": tree,
        }

    def _do_calculate_reward(self, timeout=None, model_patch=""):
        raise NotImplementedError("Use --skip-reward and the independent SWE-smith grader.")
