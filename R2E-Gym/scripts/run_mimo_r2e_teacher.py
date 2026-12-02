"""One entry point: native MiMo collection, audit, then independent R2E grading."""

from pathlib import Path
import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mimo_dataset_common import batch_command

DEFAULT_CONFIG = ROOT / "configs/teacher/mimo_deepseek_flash_r2e.yaml"
DEFAULT_CREDENTIAL_FILE = Path.home() / ".config/r2e/deepseek_api_key"
DEFAULT_RG = Path.home() / ".cache/r2egym/ripgrep/15.1.0/rg"


def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def system_path(path):
    path = Path(path).resolve()
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    if ancestor.stat().st_dev != Path("/").stat().st_dev:
        raise ValueError(f"Output must be on the system disk: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def pipeline(
    run,
    *,
    config=DEFAULT_CONFIG,
    workers=100,
    verify_workers=20,
    tasks="tasks300.jsonl",
    generation="generation",
    num_rollouts=3,
    credential_file=DEFAULT_CREDENTIAL_FILE,
    stage_runner=None,
):
    run = system_path(run)
    if min(workers, verify_workers, num_rollouts) < 1:
        raise ValueError("Worker and rollout counts must be positive")
    for relative in [tasks, generation]:
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(
                "Task and generation names must be relative to the run directory"
            )
    config = Path(config).resolve()
    if not config.is_file():
        raise FileNotFoundError(config)
    for name in [tasks, "verifiers300.jsonl"]:
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    for directory in [run / generation, run / "verification"]:
        target = system_path(directory)
        if not target.is_relative_to(run):
            raise ValueError(f"Output directory escapes the run root: {directory}")
    rows = [
        json.loads(line)
        for line in (run / tasks).read_text().splitlines()
        if line.strip()
    ]
    ids = {r["instance_id"] for r in rows}
    verifier_ids = {
        json.loads(line)["instance_id"]
        for line in (run / "verifiers300.jsonl").read_text().splitlines()
        if line.strip()
    }
    if not rows or len(ids) != len(rows) or not ids <= verifier_ids:
        raise ValueError("Tasks must be unique and covered by the verifier mapping")
    expected = len(rows) * num_rollouts
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MIMOAGENT_RG_PATH", str(DEFAULT_RG))
    if not env.get("LEAF_TEACHER_API_KEY"):
        env["LEAF_TEACHER_API_KEY"] = Path(credential_file).read_text().strip()
    if not env["LEAF_TEACHER_API_KEY"]:
        raise ValueError("Teacher API credential is empty")
    lock = (run / ".pipeline.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(
            "A collection/verification pipeline already owns this run"
        ) from None
    (run / "pipeline.pid").write_text(str(os.getpid()) + "\n")
    state = dict(
        stage="starting",
        pid=os.getpid(),
        workers=workers,
        verify_workers=verify_workers,
        expected_units=expected,
        output_root=str(run),
        started_unix=time.time(),
        config=str(config),
    )
    status_path = run / "pipeline-status.json"
    child = None

    def persist():
        state["updated_unix"] = time.time()
        atomic(status_path, state)
        manifest_path = run / "run-manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            manifest.update(
                stage=state["stage"],
                pipeline_status="pipeline-status.json",
                automatic_verification=True,
                generation_workers=workers,
                verification_workers=verify_workers,
                output_root=str(run),
            )
            if generation == "generation":
                manifest["formal_collection_started"] = True
            atomic(manifest_path, manifest)

    def stage(name, command, log_name):
        nonlocal child
        state.update(stage=name, updated_unix=time.time())
        persist()
        print(f"{name}: {expected} units; log={run / log_name}", flush=True)
        if stage_runner is not None:
            return stage_runner(name, command, run / log_name, env)
        with (run / log_name).open("a") as stream:
            child = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return child.wait()
            finally:
                if child.poll() is not None:
                    child = None

    try:
        collect = batch_command(
            python=sys.executable, config=config,
            tasks=run / tasks, output=run / generation,
            workers=workers, num_rollouts=num_rollouts,
        )
        code = stage("collecting", collect, "generation.log")
        state["collection_returncode"] = code
        if code < 0:
            raise KeyboardInterrupt
        code = stage(
            "auditing",
            [
                sys.executable,
                str(ROOT / "scripts/audit_mimo_r2e_rollouts.py"),
                "--run",
                str(run),
                "--generation",
                generation,
                "--tasks",
                tasks,
                "--num-rollouts",
                str(num_rollouts),
            ],
            "generation-audit.log",
        )
        if code:
            raise RuntimeError(f"Generation audit failed with exit code {code}")
        audit_path = run / (generation + "-audit.json")
        audit = json.loads(audit_path.read_text())
        state.update(
            complete_units=audit["complete_units"],
            retry_or_missing_units=audit["retry_or_missing_units"],
        )
        code = stage(
            "verifying",
            [
                sys.executable,
                "-u",
                str(ROOT / "scripts/score_mimo_r2e_rollouts.py"),
                "--run",
                str(run),
                "--generation",
                generation,
                "--workers",
                str(verify_workers),
                "--expected-units",
                str(expected),
                "--audit",
                str(audit_path),
            ],
            "verification.log",
        )
        if code:
            raise RuntimeError(f"Independent verifier failed with exit code {code}")
        scored = json.loads((run / "verification-summary.json").read_text())
        state.update(verification=scored, finished_unix=time.time())
        good = (
            state["collection_returncode"] == 0
            and audit["expected_units"] == expected
            and audit["complete_units"] == expected
            and scored["scored"] == expected
            and scored["errors"] == 0
        )
        state["stage"] = "completed" if good else "completed_with_errors"
        persist()
        print(json.dumps(state, ensure_ascii=False), flush=True)
        return 0 if good else 2
    except KeyboardInterrupt:
        state.update(stage="interrupted", finished_unix=time.time())
        persist()
        raise
    except Exception as exc:
        state.update(
            stage="pipeline_error",
            error=f"{type(exc).__name__}: {exc}",
            finished_unix=time.time(),
        )
        persist()
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="MiMo agent YAML")
    p.add_argument("--workers", type=int, default=100)
    p.add_argument("--verify-workers", type=int, default=20)
    p.add_argument("--tasks", default="tasks300.jsonl")
    p.add_argument("--generation", default="generation")
    p.add_argument("--num-rollouts", type=int, default=3)
    p.add_argument("--credential-file", type=Path, default=DEFAULT_CREDENTIAL_FILE)
    a = p.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(pipeline(**vars(a)))


if __name__ == "__main__":
    main()
