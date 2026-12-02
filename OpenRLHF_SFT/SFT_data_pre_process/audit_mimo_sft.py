#!/usr/bin/env python3
"""Read back every saved row and compare with source rendering and causal masks."""

import argparse
import concurrent.futures
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import prepare_mimo_sft as prep
from mimo_sft_data import SCHEMA, sha256_file


def check(item):
    source, stored = item
    expected, stats, _, _ = prep.audit_sample(source, prefix_checks=False)
    for key in (
        "input_ids",
        "attention_mask",
        "loss_mask",
        "assistant_target_ranges",
        "assistant_message_indices",
        "loss_masked_assistant_message_indices",
        "num_tokens",
        "num_supervised_tokens",
        "preprocess_schema_version",
    ):
        if stored[key] != expected[key]:
            raise ValueError(f"{stored['unit_id']}: saved {key} differs from source")
    if (
        stored["num_tokens"] > prep.MAX_LENGTH
        or stored["preprocess_schema_version"] != SCHEMA
    ):
        raise ValueError("invalid saved schema/length")
    return dict(
        unit_id=stored["unit_id"],
        instance_id=stored["instance_id"],
        input_tokens=stored["num_tokens"],
        supervised_tokens=stored["num_supervised_tokens"],
        policy_masked_turns=stats["policy_masked_turns"],
        tool_responses=stats["tool_responses"],
        empty_reasoning_turns=stats["empty_reasoning_turns"],
        native_full_render_equal=stats["native_full_render_equal"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    root = Path(args.data)
    manifest = json.loads((root / "template_manifest.json").read_text())
    for name, expected in manifest["tokenizer_file_sha256"].items():
        if sha256_file(Path(manifest["source_tokenizer"]) / name) != expected:
            raise ValueError("base tokenizer changed after preprocessing")
    training = root / "templates/qwen3_5_think_training.jinja"
    serving = root / "templates/qwen3_5_think_serving.jinja"
    assert sha256_file(training) == manifest["training_template_sha256"]
    assert sha256_file(serving) == manifest["serving_template_sha256"]
    counts, tasks, units = Counter(), {"train": set(), "validation": set()}, set()
    reports = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=prep.init_worker,
        initargs=(
            manifest["source_tokenizer"],
            str(training),
            str(serving),
            str(root),
            manifest["max_length"],
        ),
    ) as pool:
        for split in ("train", "validation"):
            sources = {
                row["unit_id"]: row
                for row in map(
                    json.loads, (root / "filtered" / (split + ".jsonl")).open()
                )
            }

            def items():
                for row in map(
                    json.loads, (root / "tokenized" / (split + ".jsonl")).open()
                ):
                    yield sources[row["unit_id"]], row

            for result in pool.map(check, items(), chunksize=1):
                if result["unit_id"] in units:
                    raise ValueError("duplicate saved work unit")
                units.add(result["unit_id"])
                tasks[split].add(result["instance_id"])
                counts[split + "_samples"] += 1
                counts.update(
                    {
                        key: result[key]
                        for key in (
                            "input_tokens",
                            "supervised_tokens",
                            "policy_masked_turns",
                            "tool_responses",
                            "empty_reasoning_turns",
                            "native_full_render_equal",
                        )
                    }
                )
                reports.append(result)
    assert not tasks["train"] & tasks["validation"]
    summary = json.loads((root / "final_summary.json").read_text())
    assert len(units) == summary["accepted"]
    assert len(units) + summary["over_max_length"] == summary["verifier_passed"]
    report = dict(
        status="passed",
        saved_samples_checked=len(units),
        saved_token_differences=0,
        saved_loss_mask_differences=0,
        split_overlap=0,
        counts=dict(counts),
        units=reports,
        scope="Every accepted row read back, source re-rendered with serving template and offsets; no model forward or training",
    )
    prep.dump(root / "saved_data_audit.json", report)
    print(
        json.dumps({key: value for key, value in report.items() if key != "units"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
