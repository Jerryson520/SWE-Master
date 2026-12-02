#!/usr/bin/env python3
"""Run native MiMo batch generation for public SWE-bench Verified task rows.

Task rows must contain instance_id, problem_statement, docker_image,
base_commit, cwd, and dataset_type=generic. Scoring data stays separate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from mimo_dataset_common import batch_command
from mimo_swebench import load_verified_tasks, predictions, preflight


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--model", default=os.environ.get("MIMOAGENT_MODEL_NAME"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.model:
        parser.error("set MIMOAGENT_MODEL_NAME or pass --model")
    tasks = load_verified_tasks(args.tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    generation = args.output / "generation"
    if not args.skip_preflight:
        report = args.output / "preflight.json"
        checks = preflight(args.tasks, report)
        if not checks["all_local_images_present"] or not checks["all_base_commits_available"]:
            print(f"Preflight failed; see {report}", file=sys.stderr)
            return 2
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    source = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = batch_command(
        python=args.python, config=args.config.resolve(), tasks=args.tasks.resolve(),
        output=generation.resolve(), workers=args.workers,
    )
    cmd.extend(("--model", args.model))
    with (args.output / "generation.log").open("a") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        print(f"MiMo batch exited {result.returncode}; see {args.output / 'generation.log'}", file=sys.stderr)
        return result.returncode
    output = args.output / "predictions.jsonl"
    predictions(args.tasks, generation, output, args.model)
    print(json.dumps({"tasks": len(tasks), "predictions": str(output),
        "generation": str(generation)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
