#!/usr/bin/env python3
"""Score MiMo SWE-bench Verified predictions with the official local-image harness."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import time

import docker
from swebench.harness import run_evaluation

import evaluate_official_local_images as official
from mimo_swebench import SAFE_INSTANCE_ID
from swebench_log_compat import install_official_parser_compat

CLIENT = None
SPECS = {}
PREDS = {}
RUN_ID = ""
TIMEOUT = 1800


def init_worker() -> None:
    global CLIENT
    CLIENT = docker.from_env(timeout=120)


def score_one(instance_id: str) -> dict:
    try:
        result = run_evaluation.run_instance(
            SPECS[instance_id], PREDS[instance_id], False, False, CLIENT, RUN_ID, TIMEOUT, False,
        )
        return {
            "instance_id": instance_id,
            "status": "report" if result is not None else "no_report",
        }
    except Exception as exc:
        return {
            "instance_id": instance_id,
            "status": "infrastructure_error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True,
        help="Host-only scoring JSONL with test_patch and expected test lists")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--namespace", help="Namespace of the pre-existing official scoring images")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.workers < 1 or args.timeout < 1:
        parser.error("workers and timeout must be positive")
    if not SAFE_INSTANCE_ID.fullmatch(args.run_id):
        parser.error("--run-id must be a file-safe identifier")
    dataset_rows = official.read_jsonl(args.dataset)
    prediction_rows = official.read_jsonl(args.predictions)
    data = {row["instance_id"]: row for row in dataset_rows}
    preds = {row["instance_id"]: row for row in prediction_rows}
    if len(data) != len(dataset_rows) or len(preds) != len(prediction_rows) or not preds:
        parser.error("dataset/predictions must contain unique IDs and predictions cannot be empty")
    if set(preds) - set(data):
        parser.error("predictions contain IDs missing from scoring dataset")
    for instance_id, row in preds.items():
        if not isinstance(instance_id, str) or not SAFE_INSTANCE_ID.fullmatch(instance_id):
            parser.error("prediction instance IDs must be file-safe")
        model = row.get("model_name_or_path")
        if not isinstance(model, str) or not SAFE_INSTANCE_ID.fullmatch(model.replace("/", "__")):
            parser.error(f"{instance_id}: model_name_or_path must be file-safe")
        patch = row.get("model_patch")
        if patch is not None and not isinstance(patch, str):
            parser.error(f"{instance_id}: model_patch must be text")
        if not patch or not patch.strip():
            row["model_patch"] = ""
    global SPECS, PREDS, RUN_ID, TIMEOUT
    PREDS, RUN_ID, TIMEOUT = preds, args.run_id, args.timeout
    SPECS = {iid: official.make_official_eval_spec(data[iid], args.namespace) for iid in preds}
    client = docker.from_env(timeout=120)
    try:
        for spec in SPECS.values():
            client.images.get(spec.instance_image_key)
    finally:
        client.close()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output)
    install_official_parser_compat()
    jobs = [iid for iid, row in preds.items() if row["model_patch"]]
    events = []
    with (args.output / "score-events.jsonl").open("w") as event_file, (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=init_worker,
        )
    ) as pool:
        for event in pool.map(score_one, jobs):
            events.append(event)
            event_file.write(json.dumps(event) + "\n")
            event_file.flush()
            print("SCORE", len(events), "/", len(jobs), event, flush=True)

    def local_test_spec(instance, **kwargs):
        return SPECS[instance["instance_id"]]

    client = docker.from_env(timeout=120)
    original_test_spec = run_evaluation.make_test_spec
    try:
        run_evaluation.make_test_spec = local_test_spec
        official_report = run_evaluation.make_run_report(
            preds, [data[iid] for iid in preds], client, args.run_id,
            namespace=args.namespace, report_dir=str(args.output),
        )
    finally:
        run_evaluation.make_test_spec = original_test_spec
        client.close()

    report = json.loads(official_report.read_text())
    summary = {
        "tasks": len(preds),
        "nonempty": len(jobs),
        "reports": report["completed_instances"],
        "resolved": report["resolved_instances"],
        "resolved_ids": report["resolved_ids"],
        "errors": [event for event in events if event["status"] != "report"],
        "official_report": str(official_report),
        "updated_unix": time.time(),
    }
    (args.output / "score-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "resolved_ids"}))
    return int(bool(summary["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
