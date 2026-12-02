"""Export MiMo SWE-smith public tasks and host-only verifier rows from local audit data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass

from mimo_dataset_common import PINNED_IMAGE, public_task, validate_public_tasks


REVISION = "ea6d7173829c7ec8fa16c22055699ff2e9188091"
DATA_DIR = Path.home() / "swe-smith-v3-data"
HF_SNAPSHOT = Path.home() / ".cache/huggingface/hub/datasets--SWE-bench--SWE-smith/snapshots" / REVISION
SANITIZATION = "swesmith-git-reinit-v1"


@dataclass(frozen=True)
class Image:
    source: str
    reference: str
    repo: str
    profile: str


def strict(task):
    return (task.get("status") == "passed" and task.get("functional_audit_passed") is True
            and task.get("sanitization_passed") is True and task.get("sanitization_version") == SANITIZATION)


def load_gates(directory):
    gate = json.loads((directory / "all-gated-v3.json").read_bytes())
    if (gate["schema_version"] != "swesmith-offline-image-v2" or gate["dataset_type"] != "swesmith"
            or gate["sanitization_version"] != SANITIZATION):
        raise ValueError("Unexpected gated manifest schema or sanitization version")
    eligible = {}
    counts = {}
    by_source = {}
    for source, record in gate["images"].items():
        allowed = set(record["sanitized_instance_ids"])
        tasks = record["task_audit"]
        if (allowed != {iid for iid, task in tasks.items() if strict(task)}
                or len(allowed) != len(record["sanitized_instance_ids"])
                or not allowed.issubset(record["instance_ids"])):
            raise ValueError(f"Inconsistent sanitized task list in {source}")
        by_source[source] = allowed
        if not allowed:
            continue
        reference = f"{record['prepared_tag_reference']}@{record['prepared_digest']}"
        if (not PINNED_IMAGE.fullmatch(reference) or record["source_image"] != source
                or record["status"] != "published" or record["agent_exposable"] is not False
                or record["isolation_verified"] is not True or record["sanitization_version"] != SANITIZATION
                or record["offline_verification"].get("passed") is not True
                or record["offline_verification"].get("network_blocked") is not True):
            raise ValueError(f"Ineligible shared image: {source}")
        image = Image(source, reference, record["repo"], record["profile"])
        for iid in allowed:
            if iid in eligible:
                raise ValueError(f"Duplicate gated ID: {iid}")
            eligible[iid] = image
            counts[iid] = (tasks[iid]["f2p"], tasks[iid]["p2p"])
    del gate
    report = json.loads((directory / "all-audit-v3.json").read_bytes())
    if report["schema_version"] != "swesmith-offline-audit-v3" or report["images"].keys() != by_source.keys():
        raise ValueError("Audit report and gated manifest use different schemas or image groups")
    for source, image in report["images"].items():
        result = image.get("verification", {})
        tasks = result.get("checks", {}).get("tasks", {})
        passed = {iid for iid, task in tasks.items() if strict(task)}
        if (passed != by_source[source]
                or (passed and (image["status"] != "passed" or result.get("passed") is not True))
                or any(counts[iid] != (tasks[iid]["f2p"], tasks[iid]["p2p"]) for iid in passed)):
            raise ValueError(f"Audit report and gate disagree for {source}")
    return eligible, counts


def load_prompts(snapshot, eligible):
    import pyarrow.parquet as pq

    parts = sorted((snapshot / "data").glob("train*.parquet"))
    if snapshot.name != REVISION or not parts:
        raise ValueError(f"Expected local SWE-smith train shards from {REVISION}: {snapshot}")
    seen = set()
    prompts = {}
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(batch_size=1024, columns=[
                "instance_id", "repo", "image_name", "problem_statement"]):
            for row in batch.to_pylist():
                iid = row["instance_id"]
                if iid in seen:
                    raise ValueError(f"Duplicate dataset ID: {iid}")
                seen.add(iid)
                if iid not in eligible:
                    continue
                if row["repo"] != eligible[iid].repo:
                    raise ValueError(f"Dataset and gate disagree on repo: {iid}")
                statement = row["problem_statement"]
                if isinstance(statement, str) and statement.strip():
                    prompts[iid] = (statement, row["image_name"])
    if not eligible.keys() <= seen:
        raise ValueError("Some gated IDs are missing in the pinned dataset")
    return prompts


def select(groups, count, seed):
    """One per image, then largest-remainder allocation on residual capacities."""
    groups = {group: sorted(ids) for group, ids in sorted(groups.items()) if ids}
    total = sum(map(len, groups.values()))
    if not groups or not len(groups) <= count <= total:
        raise ValueError(f"count must be between {len(groups)} image groups and {total} eligible tasks")
    free = total - len(groups)
    extra = count - len(groups)
    quota = {g: 1 for g in groups}
    if extra:
        remainders = {}
        for group, ids in groups.items():
            places, remainder = divmod(extra * (len(ids) - 1), free)
            quota[group] += places
            remainders[group] = remainder
        for group in sorted(groups, key=lambda g: (-remainders[g], g))[:count - sum(quota.values())]:
            quota[group] += 1
    rng = random.Random(seed)
    ids = [iid for group in groups for iid in rng.sample(groups[group], quota[group])]
    rng.shuffle(ids)
    return ids


def pilot_selection(selected, eligible):
    """Choose two tasks sharing a Python image and one Go task when available."""
    groups = defaultdict(list)
    for iid in selected:
        groups[eligible[iid]].append(iid)
    result = []
    for image, ids in groups.items():
        if image.profile == "python" and len(ids) >= 2:
            result = ids[:2]
            break
    different = next((iid for iid in selected if eligible[iid].profile == "go"), None)
    if different:
        result.append(different)
    for iid in selected:
        if len(result) >= 3:
            break
        if iid not in result:
            result.append(iid)
    return result


def load_verifiers(path, ids, eligible, counts, prompts):
    rows = {}
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(line)
            iid = task["instance_id"]
            if iid not in ids:
                continue
            image = eligible[iid]
            if (iid in rows or task["dataset_revision"] != REVISION or task["docker_image"] != image.source
                    or task["repo"] != image.repo or task["image_name"] != prompts[iid][1]):
                raise ValueError(f"Inconsistent source task metadata: {iid}")
            tests = [task[name] for name in ("FAIL_TO_PASS", "PASS_TO_PASS")]
            if (not all(isinstance(cases, list) and all(isinstance(case, str) and case for case in cases)
                        for cases in tests) or tuple(map(len, tests)) != counts[iid] or not tests[0]
                    or (not tests[1] and ".pr_" not in iid)):
                raise ValueError(f"Grading test list disagrees with audit: {iid}")
            rows[iid] = {
                "instance_id": iid, "docker_image": image.reference, "repo": image.repo,
                "image_name": task["image_name"], "FAIL_TO_PASS": tests[0], "PASS_TO_PASS": tests[1],
            }
    if rows.keys() != ids:
        raise ValueError("Missing selected verifier rows in offline audit dataset")
    return rows


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def publish(output, files):
    """Publish a complete private directory, or verify an identical earlier export."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "roster"
        staged.mkdir(mode=0o700)
        for name, records in files.items():
            write_jsonl(staged / name, records)
        hashes = {name: file_hash(staged / name) for name in files}
        if output.exists():
            for name, digest in hashes.items():
                if not (output / name).is_file() or file_hash(output / name) != digest:
                    raise ValueError(f"Existing roster differs: {output / name}; use a new output directory")
        else:
            staged.rename(output)
        return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--hf-snapshot", type=Path, default=HF_SNAPSHOT)
    parser.add_argument("--output", type=Path, required=True, help="Destination for public/private task rosters")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    eligible, counts = load_gates(args.audit_dir)
    prompts = load_prompts(args.hf_snapshot, eligible)
    groups = defaultdict(list)
    for iid in prompts:
        groups[eligible[iid].source].append(iid)
    ids = select(groups, args.count, args.seed)
    pilot = pilot_selection(ids, eligible)
    public = {iid: public_task(instance_id=iid, problem_statement=prompts[iid][0],
                               docker_image=eligible[iid].reference, dataset_type="swesmith") for iid in ids}
    validate_public_tasks(list(public.values()))
    private = load_verifiers(args.audit_dir / "swesmith-all-59136-audit.jsonl", set(ids), eligible, counts, prompts)
    files = {
        f"tasks{len(ids)}.jsonl": public.values(),
        f"verifiers{len(ids)}.jsonl": (private[iid] for iid in ids),
        "pilot-tasks.jsonl": (public[iid] for iid in pilot),
        "pilot-verifiers.jsonl": (private[iid] for iid in pilot),
    }
    hashes = publish(args.output, files)
    print(json.dumps({"output": str(args.output), "revision": REVISION, "seed": args.seed,
                      "strict_pass": len(eligible), "nonempty_prompts": len(prompts), "images": len(groups),
                      "selected": len(ids), "profiles": dict(Counter(eligible[iid].profile for iid in ids)),
                      "pilot_ids": pilot, "sha256": hashes}, indent=2))


if __name__ == "__main__":
    main()
