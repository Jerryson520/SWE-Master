"""Check local SWE-bench Verified inputs and export official predictions."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

from mimo_dataset_common import load_public_tasks

SAFE_INSTANCE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")
OBJECT_ID = re.compile(r"[a-f0-9]{40}")
TASK_KEYS = {
    "instance_id", "problem_statement", "docker_image", "base_commit", "cwd", "dataset_type",
}
LEAK_PATHS = (
    "/testbed/.build_env", "/tmp/patch.diff", "/tmp/test_patch.diff",
    "/tmp/test_files.json", "/tests", "/logs",
)


def load_verified_tasks(path: Path) -> list[dict]:
    tasks = load_public_tasks(path)
    for row in tasks:
        if (
            set(row) != TASK_KEYS
            or row["dataset_type"] != "generic"
            or row["cwd"] != "/testbed"
            or not SAFE_INSTANCE_ID.fullmatch(row["instance_id"])
            or not OBJECT_ID.fullmatch(row["base_commit"])
            or row["docker_image"].startswith("-")
        ):
            raise ValueError(f"invalid public SWE-bench Verified task: {row['instance_id']}")
    return tasks


def inspect_task(row: dict) -> dict:
    image = row["docker_image"]
    record = {"instance_id": row["instance_id"], "image": image}
    meta = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True, text=True, timeout=30,
    )
    if meta.returncode:
        return {**record, "error": "local image unavailable", "stderr": meta.stderr}

    script = (
        "set -eu; export GIT_OPTIONAL_LOCKS=0; cd /testbed; "
        "git -c safe.directory=/testbed cat-file -e "
        + shlex.quote(row["base_commit"] + "^{commit}")
        + '; printf "HEAD:%s\n" "$(git -c safe.directory=/testbed rev-parse --verify HEAD)"; '
        "for path in " + shlex.join(LEAK_PATHS) + "; do "
        'if [ -e "$path" ] || [ -L "$path" ]; then printf "PRESENT:%s\n" "$path"; fi; '
        "done; "
        "if [ -x /opt/miniconda3/envs/testbed/bin/python ]; then "
        "/opt/miniconda3/envs/testbed/bin/python --version; fi"
    )
    result = subprocess.run(
        ["docker", "run", "--pull=never", "--rm", "--read-only", "--network=none",
         "--entrypoint", "/bin/bash", image, "-c", script],
        capture_output=True, text=True, timeout=90,
    )
    lines = result.stdout.splitlines()
    head = next(
        (line[5:] for line in lines if line.startswith("HEAD:") and OBJECT_ID.fullmatch(line[5:])),
        None,
    )
    return {
        **record,
        "image_id": meta.stdout.strip(),
        "base_commit_available": result.returncode == 0 and head is not None,
        "image_HEAD": head,
        "fixed_paths_present": [line[8:] for line in lines if line.startswith("PRESENT:")],
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
    }


def preflight(tasks_path: Path, output: Path) -> dict:
    tasks = load_verified_tasks(tasks_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(inspect_task, tasks))
    summary = {
        "tasks": len(tasks),
        "all_local_images_present": all("error" not in record for record in records),
        "all_base_commits_available": all(record.get("base_commit_available") for record in records),
        "paths_requiring_review": [
            {"instance_id": record["instance_id"], "paths": record["fixed_paths_present"]}
            for record in records if record.get("fixed_paths_present")
        ],
    }
    output.write_text(json.dumps({**summary, "records": records}, indent=2) + "\n")
    print(json.dumps(summary))
    return summary


def predictions(tasks_path: Path, generation: Path, output: Path, model: str) -> None:
    exported = []
    for row in load_verified_tasks(tasks_path):
        instance_id = row["instance_id"]
        directory = generation / instance_id
        trajectory = json.loads((directory / f"{instance_id}.traj.json").read_text())
        status = trajectory["info"]["patch_export"]
        patch = (directory / "model.patch").read_bytes()
        if status["success"] is not True or hashlib.sha256(patch).hexdigest() != status["sha256"]:
            raise ValueError(f"missing or inconsistent patch export for {instance_id}")
        exported.append({
            "instance_id": instance_id,
            "model_name_or_path": model,
            "model_patch": patch.decode("utf-8"),
        })
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in exported))
    print(f"Exported {len(exported)} predictions")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    preflight_args = commands.add_parser("preflight")
    export_args = commands.add_parser("predictions")
    for command in (preflight_args, export_args):
        command.add_argument("--tasks", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    export_args.add_argument("--generation", type=Path, required=True)
    export_args.add_argument("--model", required=True)
    args = parser.parse_args()

    if args.action == "preflight":
        summary = preflight(args.tasks, args.output)
        return 0 if summary["all_local_images_present"] and summary["all_base_commits_available"] else 1
    predictions(args.tasks, args.generation, args.output, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
