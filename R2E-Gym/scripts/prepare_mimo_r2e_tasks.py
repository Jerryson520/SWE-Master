"""Export the original 300 paired R2E tasks without exposing verifier data."""

from pathlib import Path
import argparse, concurrent.futures, hashlib, json, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
from mimo_dataset_common import public_task
sys.path.insert(0, str(ROOT / "src"))
PRIVATE = [
    "/r2e_tests",
    "/root/r2e_tests",
    "/testbed/r2e_tests",
    "/root/run_tests.sh",
    "/testbed/run_tests.sh",
    "/root/expected_test_output.json",
    "/testbed/expected_test_output.json",
]
FIXED = [
    "/testbed/.build_env",
    "/tmp/patch.diff",
    "/tmp/test_patch.diff",
    "/tmp/test_files.json",
    "/tests",
    "/logs",
]


def inspect_pair(item):
    import docker, shlex

    row, v = item
    client = docker.from_env()
    result = {"instance_id": row["instance_id"], "roles": {}}
    try:
        for role in ["agent", "verifier"]:
            image = client.images.get(v[role + "_image_id"])
            assert image.id == v[role + "_image_id"]
            script = 'set -e; cd /testbed; git -c safe.directory=/testbed rev-parse HEAD; cat /opt/r2egym/r2e-security.json; /testbed/.venv/bin/python -c "import sys;print(sys.executable)"; cat /opt/r2egym/dataset-adapter; git -c safe.directory=/testbed diff --quiet HEAD; '
            if role == "agent":
                script += "git -c safe.directory=/testbed rev-parse HEAD^; "
                script += (
                    "for p in "
                    + " ".join(shlex.quote(p) for p in PRIVATE + FIXED)
                    + '; do test ! -e "$p" && test ! -L "$p" || { echo "UNEXPECTED_PATH:$p"; exit 2; }; done'
                )
            else:
                script += "test -f /testbed/run_tests.sh; test -d /r2e_tests"
            q = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--read-only",
                    "--network=none",
                    "--entrypoint",
                    "/bin/bash",
                    image.id,
                    "-c",
                    script,
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if q.returncode:
                raise RuntimeError(
                    f"{role} preflight failed: {q.stdout[-1000:]} {q.stderr[-1000:]}"
                )
            lines = q.stdout.splitlines()
            security = json.loads(lines[1])
            assert security["prepared_base_sha"] == v["prepared_base_sha"]
            assert security["sanitization_version"] == "r2e-base-history-v1"
            if role == "agent":
                assert (
                    lines[3] == "r2e-gym-subset-agent-v1"
                    and lines[4] == v["prepared_base_sha"]
                )
            else:
                assert lines[0] == v["prepared_base_sha"]
            result["roles"][role] = dict(
                image_id=image.id,
                head=lines[0],
                python=lines[2],
                path=next(
                    x[5:] for x in image.attrs["Config"]["Env"] if x.startswith("PATH=")
                ),
            )
        result["success"] = True
    except Exception as exc:
        result.update(success=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        client.close()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=Path.home() / "swe_datasets/R2E-Gym-Subset")
    p.add_argument(
        "--manifest",
        default=str(ROOT / "image_manifests/r2e-gym-subset-300-paired-v1.json"),
    )
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    from r2egym.imageprep.r2e_tasks import load_r2e_tasks
    from r2egym.imageprep.manifest import resolve_prepared_image

    tasks, fingerprints = load_r2e_tasks(
        a.source, count=300, selection_seed=42, load_parsed_commit=False
    )
    manifest = json.loads(Path(a.manifest).read_text())
    assert manifest["selection"] == dict(
        task_count=300, selection_seed=42, fingerprints=fingerprints
    )
    assert len(tasks) == len(manifest["images"]) == 300
    pairs = []
    for row in tasks:
        v = manifest["images"][row["docker_image"]]
        resolve_prepared_image(a.manifest, row["docker_image"], row["instance_id"])
        assert (
            v["status"] == "published"
            and v["isolation_verified"]
            and v["sanitization_version"] == "r2e-base-history-v1"
        )
        assert all(
            v["security_checks"].get(k)
            for k in [
                "base_history_preserved",
                "future_history_removed",
                "solution_unreachable",
                "refs_removed",
                "reflog_removed",
                "ancestor_tags_preserved",
                "tests_preserved",
            ]
        )
        pairs.append((row, v))
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        checks = list(pool.map(inspect_pair, pairs))
    (out / "preflight.json").write_text(json.dumps(checks, indent=2))
    failed = [x for x in checks if not x["success"]]
    if failed:
        raise SystemExit(f"{len(failed)} pairs failed; inspect {out}/preflight.json")
    byid = {c["instance_id"]: c for c in checks}
    agent = []
    verifier = []
    for row, v in pairs:
        c = byid[row["instance_id"]]
        agent.append(public_task(
            instance_id=row["instance_id"],
            problem_statement=row["problem_statement"],
            docker_image=c["roles"]["agent"]["image_id"],
            cwd="/testbed",
            base_commit=c["roles"]["agent"]["head"],
        ))
        verifier.append(
            dict(
                instance_id=row["instance_id"],
                repo_name=row["repo_name"],
                expected_output_json=row["expected_output_json"],
                agent_base_sha=c["roles"]["agent"]["head"],
                prepared_base_sha=v["prepared_base_sha"],
                agent_image_id=v["agent_image_id"],
                verifier_image_id=v["verifier_image_id"],
                agent_digest=v["agent_digest"],
                verifier_digest=v["verifier_digest"],
                source_image=row["docker_image"],
            )
        )
    for name, rows in [("tasks300.jsonl", agent), ("verifiers300.jsonl", verifier)]:
        dest = out / name
        if dest.exists():
            assert dest.read_text() == "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in rows
            ), "Refuse changing an existing run task selection"
        else:
            dest.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            )
    selected = []
    for repo in sorted({r["repo_name"] for r in verifier})[:3]:
        selected.append(
            sorted(r["instance_id"] for r in verifier if r["repo_name"] == repo)[0]
        )
    (out / "pilot-tasks.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False) + "\n"
            for r in agent
            if r["instance_id"] in selected
        )
    )
    (out / "pilot-ids.json").write_text(json.dumps(selected, indent=2))
    (out / "image-manifest.snapshot.json").write_text(Path(a.manifest).read_text())
    hashes = {
        str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (ROOT / "src/mimoagent").rglob("*.py")
    }
    for f in [
        ROOT / "scripts/prepare_mimo_r2e_tasks.py",
        ROOT / "scripts/score_mimo_r2e_rollouts.py",
    ]:
        hashes[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "source-sha256.json").write_text(json.dumps(hashes, indent=2))
    (out / "data-fingerprints.json").write_text(json.dumps(fingerprints, indent=2))
    (out / "run-manifest.json").write_text(
        json.dumps(
            dict(
                tasks=300,
                num_rollouts=3,
                expected_units=900,
                pilot_ids=selected,
                workers=20,
                source=a.source,
                manifest_sha256=hashlib.sha256(
                    Path(a.manifest).read_bytes()
                ).hexdigest(),
                task_sha256=hashlib.sha256(
                    (out / "tasks300.jsonl").read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
    )
    print(
        json.dumps(
            dict(
                tasks=len(agent),
                pairs_passed=len(checks),
                pilot_ids=selected,
                output=str(out),
            )
        )
    )


if __name__ == "__main__":
    main()
