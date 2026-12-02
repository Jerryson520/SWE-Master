"""Shared public-task contract and native MiMo collection command.

Dataset-specific adapters select images and implement grading. The agent only
receives public task inputs; verifier inputs remain on the host.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

PUBLIC_KEYS = ("instance_id", "problem_statement", "docker_image", "cwd")
PINNED_IMAGE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
PRIVATE_KEYS = frozenset(("test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "expected_output_json", "verifier_image_id"))


def public_task(*, instance_id: str, problem_statement: str, docker_image: str,
                base_commit: str | None = None, cwd: str = "/testbed",
                dataset_type: str = "generic") -> dict:
    row = dict(instance_id=instance_id, problem_statement=problem_statement,
               docker_image=docker_image, cwd=cwd)
    if base_commit is not None:
        row["base_commit"] = base_commit
    row["dataset_type"] = dataset_type
    validate_public_tasks([row])
    return row


def validate_public_tasks(rows: list[dict]) -> list[dict]:
    if not rows:
        raise ValueError("public task dataset is empty")
    seen = set()
    for row in rows:
        iid = row.get("instance_id")
        if not all(isinstance(row.get(key), str) and row[key] for key in PUBLIC_KEYS):
            raise ValueError(f"missing public task field: {iid}")
        kind = row.get("dataset_type")
        if kind == "generic":
            if not isinstance(row.get("base_commit"), str) or not row["base_commit"]:
                raise ValueError(f"missing generic task base_commit: {iid}")
        elif kind == "swesmith":
            if set(row) != {*PUBLIC_KEYS, "dataset_type"}:
                raise ValueError(f"unexpected fields in public SWE-smith task: {iid}")
            if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", iid)
                    or not PINNED_IMAGE.fullmatch(row["docker_image"])
                    or row["cwd"] != "/testbed" or not row["problem_statement"].strip()):
                raise ValueError(f"invalid SWE-smith public task: {iid}")
        else:
            raise ValueError(f"unsupported dataset type: {kind}")
        if PRIVATE_KEYS.intersection(row):
            raise ValueError(f"private scoring fields in public task: {iid}")
        if iid in seen:
            raise ValueError(f"duplicate instance_id: {iid}")
        seen.add(iid)
    return rows


def load_public_tasks(path: str | Path) -> list[dict]:
    with Path(path).open() as handle:
        return validate_public_tasks([json.loads(line) for line in handle if line.strip()])


def batch_command(*, python: str, config: str | Path, tasks: str | Path,
                  output: str | Path, workers: int, num_rollouts: int = 1) -> list[str]:
    if workers < 1 or num_rollouts < 1:
        raise ValueError("workers and num_rollouts must be positive")
    command = [str(python), "-u", "-m", "mimoagent.run.extra.batch",
               "--config", str(config), "--dataset", str(tasks),
               "--output", str(output), "--workers", str(workers)]
    if num_rollouts != 1:
        command.extend(("--num-rollouts", str(num_rollouts)))
    command.extend(("--skip-reward", "--export-patch"))
    return command
