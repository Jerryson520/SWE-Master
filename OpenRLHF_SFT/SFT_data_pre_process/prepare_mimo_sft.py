#!/usr/bin/env python3
"""Convert scored native MiMo trajectories into audited Qwen3.5 OpenRLHF data."""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import shutil
import time
from collections import Counter
from pathlib import Path

from mimo_sft_data import SCHEMA, load_success, read_scores, sha256_file, split_for

TOKENIZER = TRAINING = SERVING = NATIVE = OUTPUT = None
MAX_LENGTH = 81920
DEFAULT_TOKENIZER = Path.home() / "models/Qwen3.5-4B-tokenizer"
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "chat_template.jinja",
)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def init_worker(model, training, serving, output, max_length):
    global TOKENIZER, TRAINING, SERVING, NATIVE, OUTPUT, MAX_LENGTH
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer

    TOKENIZER = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if not TOKENIZER.is_fast:
        raise ValueError("offset audit requires the model's fast tokenizer")
    NATIVE = TOKENIZER.chat_template
    TRAINING, SERVING = Path(training).read_text(), Path(serving).read_text()
    OUTPUT, MAX_LENGTH = Path(output), max_length


def render(messages, tools, template, generation=False):
    return TOKENIZER.apply_chat_template(
        messages,
        tools=tools,
        chat_template=template,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=generation,
    )


def independently_map_spans(offsets, spans):
    """Map generation characters to targets without using HF assistant_masks."""
    mask, ranges, cursor = [0] * len(offsets), [], 0
    for start, end in spans:
        while cursor < len(offsets) and offsets[cursor][1] <= start:
            cursor += 1
        first = cursor
        if first >= len(offsets) or offsets[first][0] != start:
            raise ValueError(
                f"generation start crosses token boundary at character {start}"
            )
        while cursor < len(offsets) and offsets[cursor][0] < end:
            if offsets[cursor][1] > end:
                raise ValueError("generation end crosses token boundary")
            mask[cursor] = 1
            cursor += 1
        if cursor == first or offsets[cursor - 1][1] != end:
            raise ValueError("generation span does not cover complete tokens")
        ranges.append([first, cursor])
    return mask, ranges


def shift_targets(mask):
    if mask and mask[0]:
        raise ValueError("assistant target at position zero has no predictor")
    return mask[1:] + [0] if mask else []


def audit_sample(sample, *, prefix_checks=True):
    from transformers.utils.chat_template_utils import render_jinja_template

    messages, tools = sample["input"], sample["tools"]
    encoded = TOKENIZER.apply_chat_template(
        messages,
        tools=tools,
        chat_template=TRAINING,
        tokenize=True,
        enable_thinking=True,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids, assistant_mask = encoded["input_ids"], encoded["assistant_masks"]
    texts, groups = render_jinja_template(
        [messages],
        tools=tools,
        chat_template=TRAINING,
        return_assistant_tokens_mask=True,
        add_generation_prompt=False,
        **(TOKENIZER.special_tokens_map | {"enable_thinking": True}),
    )
    training_text, generation_spans = texts[0], groups[0]
    serving_text = render(messages, tools, SERVING)
    if training_text != serving_text:
        raise ValueError("training and serving text differ")
    serving_encoding = TOKENIZER(
        serving_text, add_special_tokens=False, return_offsets_mapping=True
    )
    serving_ids, offsets = (
        serving_encoding["input_ids"],
        serving_encoding["offset_mapping"],
    )
    if ids != serving_ids:
        raise ValueError("training and serving token IDs differ")
    expected_assistant, ranges = independently_map_spans(offsets, generation_spans)
    if expected_assistant != assistant_mask:
        raise ValueError("HF assistant mask differs from independent offset audit")
    assistants = [
        i for i, message in enumerate(messages) if message["role"] == "assistant"
    ]
    if len(assistants) != len(ranges):
        raise ValueError("assistant range count differs from source turn count")
    masked = set(sample["loss_masked_assistant_message_indices"])
    if not masked.issubset(assistants):
        raise ValueError("masked assistant index is invalid")
    expected_targets = expected_assistant.copy()
    stats = Counter(
        input_tokens_compared=len(ids),
        loss_mask_positions_compared=len(ids),
        assistant_turns=len(assistants),
        assistant_mask_tokens=sum(assistant_mask),
        tool_responses=sum(m["role"] == "tool" for m in messages),
        native_full_render_equal=int(render(messages, tools, NATIVE) == training_text),
        native_full_render_different=int(
            render(messages, tools, NATIVE) != training_text
        ),
    )
    for ordinal, (message_index, (first, end)) in enumerate(zip(assistants, ranges)):
        message = messages[message_index]
        start_char, end_char = generation_spans[ordinal]
        # An independent per-turn rendering supplies boundaries, rather than regexes
        # that could mistake strings inside source files for message headers.
        prompt_text = render(messages[:message_index], tools, SERVING, True)
        through_text = render(messages[: message_index + 1], tools, SERVING)
        if not serving_text.startswith(prompt_text) or not serving_text.startswith(
            through_text
        ):
            raise ValueError(
                f"text-prefix instability at assistant message {message_index}"
            )
        empty_reasoning = not message["reasoning_content"].strip()
        expected_start = len(prompt_text) + int(empty_reasoning)
        if (expected_start, len(through_text)) != (start_char, end_char):
            raise ValueError(
                "generation tags disagree with independent turn boundaries"
            )
        if empty_reasoning and not serving_text.startswith(prompt_text + "\n"):
            raise ValueError(
                "empty reasoning differs from the official extra-newline prefix"
            )
        if prefix_checks:
            prompt_ids = TOKENIZER(prompt_text, add_special_tokens=False)["input_ids"]
            through_ids = TOKENIZER(through_text, add_special_tokens=False)["input_ids"]
            if ids[: len(through_ids)] != through_ids:
                raise ValueError(
                    f"completed-turn prefix instability at assistant message {message_index}"
                )
            if ids[: len(prompt_ids)] != prompt_ids:
                # Preserve the explicitly accepted upstream TRL empty-reasoning
                # boundary: only the final prompt newline 198 changes to 271.
                allowed = (
                    empty_reasoning
                    and prompt_ids[-1] == 198
                    and ids[len(prompt_ids) - 1] == 271
                    and prompt_ids[:-1] == ids[: len(prompt_ids) - 1]
                )
                if not allowed:
                    raise ValueError(
                        f"unexpected prompt-prefix instability at assistant message {message_index}"
                    )
                stats["known_empty_reasoning_boundary_differences"] += 1
            else:
                stats["exact_prompt_prefixes"] += 1
            if len(prompt_ids) != first or len(through_ids) != end:
                raise ValueError("token-prefix boundaries disagree with target ranges")
            stats["prompt_prefix_checks"] += 1
            stats["completed_turn_prefix_checks"] += 1
            stats["prefix_token_ids_compared"] += len(prompt_ids) + len(through_ids)
        target_text = serving_text[start_char:end_char]
        if not message["reasoning_content"].strip():
            stats["empty_reasoning_turns"] += 1
            if not target_text.startswith("</think>"):
                raise ValueError("empty reasoning must first supervise </think>")
        else:
            stats["nonempty_reasoning_turns"] += 1
        if "</think>" not in target_text:
            raise ValueError("assistant turn has no closing think marker")
        if message_index in masked:
            expected_targets[first:end] = [0] * (end - first)
            stats["policy_masked_turns"] += 1
            stats["policy_masked_tokens"] += end - first
        elif not message["reasoning_content"].strip():
            stats["empty_reasoning_supervised_tokens"] += end - first
    loss = shift_targets(expected_targets)
    # Every predictor is checked against its next-token target. Positions outside
    # generation spans include system/user/tool observations and assistant prefixes.
    for target_position in range(1, len(ids)):
        if loss[target_position - 1] != expected_targets[target_position]:
            raise ValueError("predictor/target alignment differs")
    if not any(loss) or len(loss) != len(ids) or loss[-1] != 0:
        raise ValueError("invalid causal loss mask")
    stats["supervised_tokens"] = sum(loss)
    row = {
        key: sample[key]
        for key in (
            "unit_id",
            "instance_id",
            "rollout_idx",
            "repo",
            "trajectory_file",
            "trajectory_sha256",
            "trajectory_fingerprint",
            "patch_sha256",
            "verification_file",
        )
    }
    row.update(
        preprocess_schema_version=SCHEMA,
        input_ids=ids,
        attention_mask=[1] * len(ids),
        loss_mask=loss,
        assistant_target_ranges=ranges,
        assistant_message_indices=assistants,
        loss_masked_assistant_message_indices=sorted(masked),
        loss_mask_alignment="predictor; loss_mask[t] supervises input_ids[t+1]",
        num_tokens=len(ids),
        num_supervised_tokens=sum(loss),
    )
    return row, stats, serving_text, expected_targets


def process_sample(sample):
    try:
        if sample.get("exit_status") == "LimitsExceeded":
            # Preserve the full transcript for the length decision. A capped
            # trajectory has no final answer and may never become a training row.
            ids = TOKENIZER.apply_chat_template(
                sample["input"], tools=sample["tools"], chat_template=TRAINING,
                tokenize=True, enable_thinking=True, add_generation_prompt=False,
                truncation=False, return_dict=True,
            )["input_ids"]
            if len(ids) <= MAX_LENGTH:
                raise ValueError("LimitsExceeded trajectory within token budget has no complete final answer")
            return dict(unit_id=sample["unit_id"], split=sample["split"],
                        status="over_max_length", num_tokens=len(ids),
                        reason="LimitsExceeded")
        row, stats, text, target_mask = audit_sample(sample)
        too_long = row["num_tokens"] > MAX_LENGTH
        if too_long:
            return dict(
                unit_id=sample["unit_id"],
                split=sample["split"],
                status="over_max_length",
                num_tokens=row["num_tokens"],
                stats=dict(stats),
            )
        relative = Path("_work") / (sample["unit_id"].replace("/", "--") + ".json")
        dump(OUTPUT / relative, row)
        if sample.get("decode"):
            destination = (
                OUTPUT / "decoded_samples" / sample["unit_id"].replace("/", "--")
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.with_name(destination.name + ".txt").write_text(text)
            with destination.with_name(destination.name + ".tokens.tsv").open("w") as stream:
                stream.write(
                    "position\ttoken_id\ttarget_mask\tpredictor_loss_mask\ttoken_text_json\n"
                )
                for i, token in enumerate(row["input_ids"]):
                    stream.write(
                        f"{i}\t{token}\t{target_mask[i]}\t{row['loss_mask'][i]}\t"
                        + json.dumps(TOKENIZER.decode([token]), ensure_ascii=False)
                        + "\n"
                    )
        return dict(
            unit_id=sample["unit_id"],
            split=sample["split"],
            status="accepted",
            num_tokens=row["num_tokens"],
            file=str(relative),
            stats=dict(stats),
        )
    except Exception as exc:
        return dict(
            unit_id=sample["unit_id"],
            split=sample["split"],
            status="audit_error",
            error=f"{type(exc).__name__}: {exc}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--dataset", choices=("r2e", "swesmith"), default="r2e")
    parser.add_argument("--verifiers", type=Path, help="SWE-smith verifier manifest JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=os.environ.get("QWEN35_TOKENIZER", DEFAULT_TOKENIZER),
        help="Local Qwen3.5-4B tokenizer directory (default: $QWEN35_TOKENIZER or ~/models/Qwen3.5-4B-tokenizer)",
    )
    templates = Path(__file__).resolve().parents[1] / "chat_templates"
    parser.add_argument(
        "--training-template", default=str(templates / "qwen3_5_think_training.jinja")
    )
    parser.add_argument(
        "--serving-template", default=str(templates / "qwen3_5_think_serving.jinja")
    )
    parser.add_argument("--max-length", type=int, default=81920)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--validation-percent", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--expected-successes", type=int,
                        help="Expected passes (R2E default: 722; SWE-smith: from score-summary.json)")
    args = parser.parse_args()
    if args.workers < 1 or args.max_length < 1 or not 0 < args.validation_percent < 100:
        parser.error("invalid workers, max length or validation percent")
    if args.dataset == "swesmith" and args.verifiers is None:
        parser.error("--dataset swesmith requires --verifiers")
    if args.dataset == "r2e" and args.verifiers is not None:
        parser.error("--verifiers applies only to --dataset swesmith")
    args.model = args.model.expanduser().resolve()
    missing = [name for name in TOKENIZER_FILES if not (args.model / name).is_file()]
    if missing:
        parser.error(f"missing tokenizer files in {args.model}: {', '.join(missing)}; set --model")
    out, run = Path(args.output_dir).resolve(), Path(args.run).resolve()
    if out.exists():
        parser.error("output directory already exists; preserve existing artifacts")
    if out.is_relative_to(run):
        parser.error("choose an output directory outside the source run")
    verifiers = args.verifiers.resolve() if args.verifiers else None
    expected_successes = args.expected_successes
    if args.dataset == "r2e" and expected_successes is None:
        expected_successes = 722
    index_path, scores, passed = read_scores(
        run, dataset=args.dataset, verifiers=verifiers, expected_successes=expected_successes
    )
    source_files = dict(
        dataset=args.dataset,
        source_score_index=str(index_path),
        source_score_index_sha256=sha256_file(index_path),
    )
    if verifiers is not None:
        summary_path = index_path.with_name("score-summary.json")
        source_files.update(
            source_score_summary=str(summary_path),
            source_score_summary_sha256=sha256_file(summary_path),
            source_verifiers=str(verifiers),
            source_verifiers_sha256=sha256_file(verifiers),
        )
    out.mkdir(parents=True)
    started = time.time()
    dump(out / "status.json", dict(stage="converting", started_unix=started))
    samples, conversion_errors = [], []
    for index, score in enumerate(passed):
        try:
            sample = load_success(run, score, dataset=args.dataset)
            sample["split"] = split_for(
                sample["instance_id"], args.validation_percent, args.split_seed
            )
            sample["decode"] = index < 20
            samples.append(sample)
        except Exception as exc:
            conversion_errors.append(
                dict(unit_id=score["unit_id"], error=f"{type(exc).__name__}: {exc}")
            )
        if (index + 1) % 50 == 0:
            print(
                f"converted {index + 1}/{len(passed)}; errors={len(conversion_errors)}",
                flush=True,
            )
    dump(out / "conversion-errors.json", conversion_errors)
    if conversion_errors:
        raise ValueError("conversion audit failed; see conversion-errors.json")
    for split in ("train", "validation"):
        path = out / "filtered" / (split + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        with path.open("w") as stream:
            for sample in samples:
                if sample["split"] == split:
                    stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    bundle = out / "templates"
    bundle.mkdir()
    for path in (
        Path(args.training_template),
        Path(args.serving_template),
        templates / "qwen3_5_think_template_provenance.json",
        templates / "LICENSE-TRL",
    ):
        shutil.copy2(path, bundle / path.name)
    tokenizer_dir = out / "tokenizer"
    tokenizer_dir.mkdir()
    for name in TOKENIZER_FILES:
        shutil.copy2(args.model / name, tokenizer_dir / name)
    # An explicit serving template is mandatory: this bundle is ready for a future
    # model export but does not change the original base tokenizer on disk.
    (tokenizer_dir / "chat_template.jinja").write_text(
        Path(args.serving_template).read_text()
    )
    config_path = tokenizer_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["chat_template"] = Path(args.serving_template).read_text()
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    manifest = dict(
        model="Qwen/Qwen3.5-4B",
        source_tokenizer=str(Path(args.model).resolve()),
        tokenizer_file_sha256={
            p.name: sha256_file(p) for p in Path(args.model).iterdir() if p.is_file()
        },
        training_template_sha256=sha256_file(args.training_template),
        serving_template_sha256=sha256_file(args.serving_template),
        provenance=json.loads(
            (templates / "qwen3_5_think_template_provenance.json").read_text()
        ),
        **source_files,
        schema=SCHEMA,
        max_length=args.max_length,
        reasoning_policy="preserve_native_reasoning_content",
        loss_policy="assistant generation targets; whole POLICY_BLOCKED assistant turn masked",
        split_policy=dict(
            group_by="instance_id",
            seed=args.split_seed,
            validation_percent=args.validation_percent,
        ),
        training_started=False,
    )
    dump(out / "template_manifest.json", manifest)
    dump(
        out / "status.json",
        dict(
            stage="tokenizing_and_auditing",
            started_unix=started,
            candidates=len(samples),
        ),
    )
    totals, outcomes, accepted_tasks = (
        Counter(),
        [],
        {"train": set(), "validation": set()},
    )
    handles = {}
    for split in ("train", "validation"):
        path = out / "tokenized" / (split + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        handles[split] = path.open("w")
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(
                args.model,
                args.training_template,
                args.serving_template,
                str(out),
                args.max_length,
            ),
        ) as pool:
            for i, result in enumerate(pool.map(process_sample, samples, chunksize=1)):
                outcomes.append(result)
                totals[result["status"]] += 1
                totals.update(result.get("stats", {}))
                if result["status"] == "accepted":
                    path = out / result.pop("file")
                    handles[result["split"]].write(
                        json.dumps(json.loads(path.read_text()), ensure_ascii=False)
                        + "\n"
                    )
                    path.unlink()
                    accepted_tasks[result["split"]].add(samples[i]["instance_id"])
                    totals[result["split"] + "_samples"] += 1
                dump(
                    out / "status.json",
                    dict(
                        stage="tokenizing_and_auditing",
                        done=i + 1,
                        total=len(samples),
                        counts=dict(totals),
                        last=result,
                        started_unix=started,
                    ),
                )
                print(
                    f"audited {i + 1}/{len(samples)}: {result['unit_id']} {result['status']} "
                    f"tokens={result.get('num_tokens')} error={result.get('error', '')}",
                    flush=True,
                )
    finally:
        for stream in handles.values():
            stream.close()
    assert not accepted_tasks["train"] & accepted_tasks["validation"]
    assert totals["accepted"] + totals["over_max_length"] + totals[
        "audit_error"
    ] == len(passed)
    dump(out / "sample-audit.json", outcomes)
    dump(out / "rejected.json", [x for x in outcomes if x["status"] != "accepted"])
    summary = dict(
        source_rollouts=len(scores),
        verifier_passed=len(passed),
        accepted=totals["accepted"],
        train=totals["train_samples"],
        validation=totals["validation_samples"],
        over_max_length=totals["over_max_length"],
        audit_errors=totals["audit_error"],
        task_split_overlap=0,
        counts=dict(totals),
        max_length=args.max_length,
        wall_seconds=round(time.time() - started, 1),
        output=str(out),
        training_started=False,
        wire_response_pairs_checked=sum(
            x["wire_response_pairs_checked"] for x in samples
        ),
        strict_train_serving_token_differences=0 if not totals["audit_error"] else None,
        unexpected_token_prefix_failures=0 if not totals["audit_error"] else None,
        known_empty_reasoning_boundary_differences=totals[
            "known_empty_reasoning_boundary_differences"
        ],
        loss_mask_differences=0 if not totals["audit_error"] else None,
    )
    dump(out / "final_summary.json", summary)
    dump(
        out / "status.json",
        dict(
            stage="completed" if not totals["audit_error"] else "failed_audit",
            **summary,
        ),
    )
    if (out / "_work").is_dir():
        (out / "_work").rmdir()
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if (
        totals["audit_error"]
        or not totals["train_samples"]
        or not totals["validation_samples"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
