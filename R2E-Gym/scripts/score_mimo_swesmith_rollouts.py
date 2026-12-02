#!/usr/bin/env python3
"""Score exported MiMo patches on local, immutable SWE-smith verifier images."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import docker
from mimoagent.run.extra.batch import _completed_unit
from r2egym.imageprep.verifier import (
    OfflineVerificationError, _exec, _exec_result, _expected_tests,
    _parse_complete, _runtime_command,
)
from swebench.harness.constants import ResolvedStatus
from swebench.harness.grading import get_resolution_status
from swesmith.harness.grading import get_eval_tests_report
from swesmith.profiles.golang import GoProfile

DOCKER_SOCKET = "unix:///run/docker-swesmith.sock"
SCORER_VERSION = "mimo-swesmith-offline-v1"


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_manifest(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            iid = row["instance_id"]
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", iid) or iid in rows:
                raise ValueError(f"invalid or duplicate instance ID: {iid!r}")
            if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", row["docker_image"]):
                raise ValueError(f"{iid}: verifier requires an immutable digest")
            if not isinstance(row["repo"], str) or not row["repo"]:
                raise ValueError(f"{iid}: missing upstream repo")
            for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                if not isinstance(row[key], list) or not all(isinstance(x, str) and x for x in row[key]):
                    raise ValueError(f"{iid}: invalid {key}")
            _expected_tests(row)
            rows[iid] = row
    if not rows:
        raise ValueError("verifier manifest is empty")
    return rows


def load_delivery(generation, unit, row):
    iid = row["instance_id"]
    directory = generation / unit
    trajectory = json.loads((directory / f"{iid}.traj.json").read_text())
    if trajectory.get("instance_id") != iid or trajectory.get("trajectory_format") != "mimoagent":
        raise ValueError("trajectory task or format mismatch")
    info = trajectory["info"]
    trace = info["request_trace"]
    expected_index = None if unit == iid else int(unit.rsplit("_", 1)[1])
    if (trace.get("instance_id") != iid or trace.get("unit_id") != unit
            or trace.get("rollout_idx") != expected_index):
        raise ValueError("request trace belongs to another rollout")
    complete = _completed_unit(generation, unit, {"instance_id": iid, "exit_status": info["exit_status"]},
                               record_requests=True, export_patch=True)
    if not complete:
        raise ValueError("incomplete MiMo trajectory, request trace, or patch")
    exported = info["patch_export"]
    receipt = exported["swesmith"]
    if (receipt["dataset_type"] != "swesmith" or receipt["instance_id"] != iid
            or receipt["docker_image"] != row["docker_image"]
            or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", receipt["agent_tree"])
            or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", receipt["baseline_commit"])):
        raise ValueError("initialization receipt does not match verifier")
    patch = (directory / "model.patch").read_bytes()
    if hashlib.sha256(patch).hexdigest() != exported["sha256"]:
        raise ValueError("patch changed after export")
    return patch, receipt, trace["attempt_id"]


def protected_paths(container, profile, row):
    if isinstance(profile, GoProfile):
        # Upstream GoProfile scans a host-side clone. Read the same declarations
        # from this verifier checkout while it is still pristine and offline.
        code, lines = _exec_result(container,
            "cd /testbed && git grep -I -z -E '^[[:space:]]*func[[:space:]]+[[:alnum:]_]+' -- '*_test.go'", 120)
        if code not in (0, 1):
            raise ValueError("failed to identify Go test files")
        wanted = set(row["FAIL_TO_PASS"]) | set(row["PASS_TO_PASS"])
        paths = set()
        for line in lines.splitlines():
            path, sep, declaration = line.partition("\0")
            name = re.match(r"^\s*func\s+(\w+)", declaration)
            if sep and name and name[1] in wanted:
                paths.add(path)
    else:
        f2p, p2p = profile.get_test_files(row)
        paths = set(f2p) | set(p2p)
    for path in paths:
        p = PurePosixPath(path)
        if p.is_absolute() or ".." in p.parts or ".git" in p.parts or not p.parts:
            raise ValueError(f"unexpected protected test path: {path!r}")
    return sorted(paths)


def put_patch(container, patch):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        entry = tarfile.TarInfo("mimo-candidate.patch")
        entry.size = len(patch)
        entry.mode = 0o600
        tar.addfile(entry, io.BytesIO(patch))
    if not container.put_archive("/tmp", archive.getvalue()):
        raise ValueError("failed to deliver patch to verifier")


def grade_statuses(row, profile, output):
    f2p, p2p, _ = _expected_tests(row)
    statuses = _parse_complete(profile, output, f2p + p2p, row["instance_id"])
    report = get_eval_tests_report(statuses, {"FAIL_TO_PASS": f2p, "PASS_TO_PASS": p2p})
    resolution = get_resolution_status(report)
    return {"reward": int(resolution == ResolvedStatus.FULL.value), "resolution": resolution,
            "parsed_tests": len(statuses), "fail_to_pass_failed": report["FAIL_TO_PASS"]["failure"],
            "pass_to_pass_failed": report["PASS_TO_PASS"]["failure"]}


def score_container(container, row, patch, receipt, directory, timeout):
    ref = "refs/r2egym/instances/" + row["instance_id"]
    tree = _exec(container, "cd /testbed && git rev-parse --verify " + shlex.quote(ref + "^{tree}"), 60)
    if tree.strip() != receipt["agent_tree"]:
        raise ValueError("agent tree does not match this verifier's task tip")
    _exec(container, "set -eu; cd /testbed; git checkout --detach " + shlex.quote(ref + "~1") +
          "; git reset --hard HEAD; git clean -fdq", 120)
    profile, command = _runtime_command(row)
    paths = protected_paths(container, profile, row)
    if patch.strip():
        put_patch(container, patch)
        code, reason = _exec_result(container,
            "cd /testbed && git apply --binary --whitespace=nowarn /tmp/mimo-candidate.patch", 120)
        if code == 1:
            return {"reward": 0, "resolution": "patch_did_not_apply", "detail": reason[-2000:]}
        if code:
            raise OfflineVerificationError(f"git apply exited {code}: {reason[-1000:]}")
        # Restore from HEAD explicitly even if a patch modifies the index.
        for start in range(0, len(paths), 100):
            names = shlex.join(paths[start:start + 100])
            _exec(container, f"cd /testbed && git --literal-pathspecs checkout HEAD -- {names}", 120)
    exit_code, output = _exec_result(container, command, timeout)
    with gzip.open(directory / "test-output.log.gz", "wt", encoding="utf-8") as stream:
        stream.write(output)
    if exit_code in {124, 137}:
        raise OfflineVerificationError(f"verifier timed out or was killed (exit {exit_code})", "test_timeout")
    return {**grade_statuses(row, profile, output), "exit_code": exit_code}


def grade(row, patch, receipt, directory, timeout):
    socket = os.environ.get("SWESMITH_DOCKER_HOST", DOCKER_SOCKET)
    if not socket.startswith("unix:///"):
        raise ValueError("SWESMITH_DOCKER_HOST must name an absolute Unix socket")
    client = docker.DockerClient(base_url=socket, timeout=max(timeout + 120, 180))
    try:
        image = client.images.get(row["docker_image"])
        # create() by local ID, unlike run(), has no pull fallback.
        container = client.containers.create(image=image.id, command=["sleep", "infinity"],
            entrypoint=[], working_dir="/testbed", network_mode="none",
            privileged=False, mem_limit="10g")
        try:
            container.start()
            return score_container(container, row, patch, receipt, directory, timeout)
        finally:
            container.remove(force=True, v=True)
    finally:
        client.close()


def score_unit(row, index, *, num_rollouts, generation, output, timeout):
    iid = row["instance_id"]
    unit = f"{iid}/rollout_{index}" if num_rollouts > 1 else iid
    directory = output / unit
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "score.json"
    result = {"instance_id": iid, "rollout_index": index, "unit_id": unit,
              "docker_image": row["docker_image"], "reward": None, "status": "error"}
    stage = "delivery"
    try:
        patch, receipt, attempt_id = load_delivery(generation, unit, row)
        result.update(patch_sha256=hashlib.sha256(patch).hexdigest(), agent_tree=receipt["agent_tree"],
                      attempt_id=attempt_id)
        cache_key = json_hash([SCORER_VERSION, row, receipt, result["patch_sha256"], attempt_id])
        if path.is_file():
            try:
                cached = json.loads(path.read_text())
            except (ValueError, OSError):
                cached = {}
            if (cached.get("cache_key") == cache_key and cached.get("status") == "graded"
                    and cached.get("unit_id") == unit and cached.get("reward") in (0, 1)):
                return cached
        result["cache_key"] = cache_key
        stage = "verification"
        result.update(grade(row, patch, receipt, directory, timeout), status="graded")
    except Exception as exc:
        result.update(stage=stage, error_code=getattr(exc, "reason_code", type(exc).__name__),
                      detail=str(exc)[:2000])
    atomic_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", required=True, type=Path)
    parser.add_argument("--verifiers", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-rollouts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()
    if min(args.num_rollouts, args.workers, args.timeout) < 1:
        parser.error("workers, timeout and num-rollouts must be positive")
    if not args.generation.is_dir():
        parser.error("generation directory does not exist")
    rows = read_manifest(args.verifiers)
    output = args.output.resolve()
    if output == args.generation.resolve():
        parser.error("scoring output must be separate from generation")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".score.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roster = [(row, k) for row in rows.values() for k in range(args.num_rollouts)]
        def work(item):
            return score_unit(*item, num_rollouts=args.num_rollouts, generation=args.generation,
                              output=output, timeout=args.timeout)
        summary = {"expected": len(roster), "passed": 0, "failed": 0, "errors": 0}
        with ThreadPoolExecutor(max_workers=args.workers) as pool, (output / "score-index.tmp").open("w") as stream:
            for result in pool.map(work, roster):
                category = "errors" if result["reward"] is None else "passed" if result["reward"] else "failed"
                summary[category] += 1
                stream.write(json.dumps({key: result.get(key) for key in (
                    "instance_id", "rollout_index", "unit_id", "patch_sha256", "status", "reward", "error_code"
                )}) + "\n")
        (output / "score-index.tmp").replace(output / "score-index.jsonl")
        atomic_json(output / "score-summary.json", summary)
        print(json.dumps(summary))
        return 2 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
