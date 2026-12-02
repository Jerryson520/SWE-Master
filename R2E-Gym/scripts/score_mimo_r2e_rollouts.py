"""Independent paired-image grading using MiMo DockerEnvironment, never RepoEnv."""

from pathlib import Path
import argparse, concurrent.futures, hashlib, json, shlex, subprocess, sys, tempfile, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimoagent.environments.docker import DockerEnvironment
from r2egym.repo_analysis.execution_log_parser import parse_log_fn, decolor_dict_keys

PROTECTED = {
    ".git",
    ".eval",
    "r2e_tests",
    "hidden_tests",
    "private_tests",
    "secret_cases",
    "run_tests.sh",
    "expected_test_output.json",
}


def patch_paths(patch):
    paths = set()
    for line in patch.splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = shlex.split(line)
        if len(parts) != 4:
            raise ValueError("patch_invalid")
        for field, prefix in [(parts[2], "a/"), (parts[3], "b/")]:
            if not field.startswith(prefix):
                raise ValueError("patch_path_rejected")
            path = field[2:]
            bits = path.split("/")
            if any(x in {"", "..", "."} or x.lower() in PROTECTED for x in bits):
                raise ValueError("patch_path_rejected")
            paths.add(path)
    if patch.strip() and not paths:
        raise ValueError("patch_invalid")
    return paths


def grade(repo, expected_json, output):
    parsed = decolor_dict_keys(parse_log_fn(repo)(output))
    expected = decolor_dict_keys(json.loads(expected_json))
    parsed = {k.split(" - ")[0]: parsed[k] for k in sorted(parsed)}
    expected = {k.split(" - ")[0]: expected[k] for k in sorted(expected)}
    if not parsed:
        raise ValueError("test_parser_empty")
    reward = float(
        len(parsed) == len(expected)
        and all(not k or k in expected and parsed[k] == expected[k] for k in parsed)
    )
    return reward, parsed, expected


def local_image_id(reference):
    return subprocess.check_output(
        ["docker", "image", "inspect", reference, "--format", "{{.Id}}"],
        text=True,
        timeout=30,
    ).strip()


def verify(row, patch, output, timeout=1800):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    env = None
    start = time.monotonic()
    stage = "image"
    result = dict(
        instance_id=row["instance_id"],
        reward=None,
        status="error",
        error_code=None,
        patch_sha256=hashlib.sha256(patch.encode()).hexdigest(),
        verifier_image_id=row["verifier_image_id"],
    )
    try:
        assert local_image_id(row["verifier_image_id"]) == row["verifier_image_id"]
        patch_paths(patch)
        env = DockerEnvironment(
            image=row["verifier_image_id"],
            cwd="/testbed",
            timeout=300,
            env={
                "PATH": "/testbed/.venv/bin:/root/.venv/bin:/usr/local/go/bin:/opt/miniconda3/envs/testbed/bin:/root/.local/bin:/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            run_args=["--network=none", "--pull=never"],
        )
        env.start()
        stage = "baseline"
        base = env.execute("git -c safe.directory=/testbed rev-parse HEAD")[
            "output"
        ].strip()
        assert base == row["prepared_base_sha"]
        check = env.execute(
            "git -c safe.directory=/testbed diff --quiet HEAD -- . ':(exclude)run_tests.sh' ':(exclude)r2e_tests' ':(exclude)r2e_tests/**'"
        )
        assert check["returncode"] == 0
        # Match the old verifier's asset layout, only inside this fresh verifier container.
        setup = env.execute(
            "set -e; if [ -f /testbed/run_tests.sh ]; then mv /testbed/run_tests.sh /root/run_tests.sh; fi; if [ -d /testbed/r2e_tests ] && [ ! -L /testbed/r2e_tests ]; then mv /testbed/r2e_tests /root/r2e_tests; fi; if [ -d /r2e_tests ]; then mv /r2e_tests /root/r2e_tests; fi; ln -sfn /root/r2e_tests /testbed/r2e_tests; test -f /root/run_tests.sh; test -d /root/r2e_tests"
        )
        assert setup["returncode"] == 0
        stage = "patch"
        if patch.strip():
            with tempfile.NamedTemporaryFile("w", suffix=".patch") as f:
                f.write(patch)
                f.flush()
                env.copy_to(f.name, "/tmp/model.patch")
            for command in [
                "git -c safe.directory=/testbed apply --check /tmp/model.patch",
                "git -c safe.directory=/testbed apply /tmp/model.patch",
            ]:
                q = env.execute(command)
                if q["returncode"]:
                    raise ValueError("patch_apply_failed: " + q["output"][-1500:])
        stage = "test"
        q = env.execute("bash /root/run_tests.sh", timeout=timeout)
        (out / "test_output.txt").write_text(q["output"])
        stage = "parser"
        reward, parsed, expected = grade(
            row["repo_name"], row["expected_output_json"], q["output"]
        )
        result.update(
            status="completed",
            reward=reward,
            patch_applied=bool(patch.strip()),
            parsed=parsed,
            expected=expected,
            test_returncode=q["returncode"],
        )
    except subprocess.TimeoutExpired as exc:
        raw = exc.output or b""
        (out / "test_output.txt").write_text(
            raw.decode(errors="replace") if isinstance(raw, bytes) else raw
        )
        result.update(
            error_code="test_timeout" if stage == "test" else "infrastructure_timeout",
            error=str(exc)[:1000],
        )
    except Exception as exc:
        code = (
            "patch_invalid"
            if str(exc) == "patch_invalid"
            else "patch_path_rejected"
            if "patch_path_rejected" in str(exc)
            else "patch_apply_failed"
            if stage == "patch"
            else "test_parser_empty"
            if stage == "parser"
            else "verifier_infrastructure_error"
        )
        result.update(error_code=code, error=f"{type(exc).__name__}: {exc}")
    finally:
        if env is not None:
            env.cleanup()
    result["stage"] = stage
    result["elapsed_sec"] = time.monotonic() - start
    (out / "score.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--generation", default="generation")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--expected-units", type=int, default=900)
    p.add_argument(
        "--audit", help="Generation audit; grade only complete delivered units"
    )
    a = p.parse_args()
    run = Path(a.run)
    rows = {
        r["instance_id"]: r
        for r in map(json.loads, (run / "verifiers300.jsonl").read_text().splitlines())
    }
    gen = run / a.generation
    allowed = None
    if a.audit:
        audit = json.loads(Path(a.audit).read_text())
        if audit["expected_units"] != a.expected_units:
            raise ValueError("Audit roster differs from the expected scoring roster")
        allowed = {row["unit_id"] for row in audit["units"] if row["delivery_complete"]}
    jobs = []
    seen = set()
    for f in sorted(gen.glob("**/*.traj.json")):
        unit = str(f.parent.relative_to(gen))
        if allowed is not None and unit not in allowed:
            continue
        r = json.loads(f.read_text())
        iid = r["instance_id"]
        assert iid in rows and unit not in seen
        seen.add(unit)
        patch = (f.parent / "model.patch").read_text()
        assert (
            r["info"]["patch_export"]["success"]
            and hashlib.sha256(patch.encode()).hexdigest()
            == r["info"]["patch_export"]["sha256"]
        )
        jobs.append((unit, rows[iid], patch, str(f)))

    def work(j):
        unit, row, patch, traj = j
        dest = run / "verification" / unit
        existing = dest / "score.json"
        if existing.exists():
            old = json.loads(existing.read_text())
            if (
                old["status"] == "completed"
                and old.get("verifier_image_id") == row["verifier_image_id"]
                and old["patch_sha256"] == hashlib.sha256(patch.encode()).hexdigest()
            ):
                return old | dict(
                    unit_id=unit,
                    rollout_idx=int(Path(unit).name.removeprefix("rollout_"))
                    if Path(unit).name.startswith("rollout_")
                    else None,
                    trajectory=traj,
                )
        return verify(row, patch, dest) | dict(
            unit_id=unit,
            rollout_idx=int(Path(unit).name.removeprefix("rollout_"))
            if Path(unit).name.startswith("rollout_")
            else None,
            trajectory=traj,
        )

    if len(jobs) > a.expected_units:
        raise ValueError("More trajectory units than declared roster")
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(work, jobs):
            records.append(r)
            print(r["unit_id"], r["status"], r["reward"], flush=True)
    (run / "verification-index.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )
    summary = dict(
        expected_units=a.expected_units,
        delivered_units=len(jobs),
        missing_units=a.expected_units - len(jobs),
        scored=len(records),
        passed=sum(r["reward"] == 1 for r in records),
        failed=sum(r["status"] == "completed" and r["reward"] == 0 for r in records),
        errors=sum(r["status"] == "error" for r in records),
    )
    (run / "verification-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
