"""Lossless conversion of native MiMo messages; verifier assets never enter inputs."""

import copy
import hashlib
import json
from pathlib import Path

SCHEMA = "mimo-pretokenized-qwen35-thinking-v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_object(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate argument key: {key}")
            result[key] = value
        return result

    value = json.loads(
        text,
        object_pairs_hook=pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )
    if not isinstance(value, dict):
        raise ValueError("tool arguments must be a JSON object")
    return value


def convert_messages(messages, tools, *, limit_ended=False):
    """Preserve all source strings; parse only tool-call argument JSON for Jinja."""
    if not messages or messages[0].get("role") != "system":
        raise ValueError("expected a leading system message")
    names = {tool["function"]["name"] for tool in tools}
    if len(names) != len(tools) or not names:
        raise ValueError("missing or duplicate tool definitions")
    result, pending, masked = [], {}, set()
    for index, source in enumerate(messages):
        message = copy.deepcopy(source)
        role = message.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"unsupported message role: {role}")
        if role != "tool" and pending:
            raise ValueError("unanswered tool calls before next message")
        if role == "system" and index:
            raise ValueError("unexpected later system message")
        if not isinstance(message.get("content"), str):
            raise ValueError("text-only SFT requires native string content")
        if role == "assistant":
            if not isinstance(message.get("reasoning_content"), str):
                raise ValueError(
                    "missing native reasoning_content; do not fabricate it"
                )
            for call in message.get("tool_calls", []):
                function = call["function"]
                if call.get("type") != "function" or function["name"] not in names:
                    raise ValueError("unknown tool call")
                identifier = call["id"]
                if identifier in pending:
                    raise ValueError("duplicate pending tool-call ID")
                pending[identifier] = (index, function["name"])
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    function["arguments"] = strict_object(arguments)
                elif not isinstance(arguments, dict):
                    raise ValueError("invalid tool arguments")
        elif role == "tool":
            identifier = message.get("tool_call_id")
            if identifier not in pending:
                raise ValueError("orphan tool response")
            assistant_index, name = pending.pop(identifier)
            if message.get("name", name) != name:
                raise ValueError("tool response name differs from call")
            if message["content"].startswith("POLICY_BLOCKED:"):
                masked.add(assistant_index)
        result.append(message)
    if pending:
        raise ValueError("successful trajectory has unanswered tool calls")
    if limit_ended:
        if result[-1]["role"] != "user":
            raise ValueError("unexpected LimitsExceeded trajectory boundary")
    elif result[-1]["role"] != "assistant" or result[-1].get("tool_calls"):
        raise ValueError("successful trajectory has no complete final assistant answer")
    return result, sorted(masked)


def verify_wire(path, info, messages, tools):
    """Cross-check native assistant payloads and tool definitions against actual HTTP."""
    attempt = info["request_trace"]["attempt_id"]
    native = [message for message in messages if message["role"] == "assistant"]
    position = request_count = 0
    seen_start = seen_end = False
    requests, answered = set(), set()
    with Path(path).open() as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("attempt_id") != attempt:
                continue
            kind = event["kind"]
            if kind == "rollout_start":
                seen_start = True
            elif kind == "request":
                if event["body"]["tools"] != tools:
                    raise ValueError("native tool definitions differ from HTTP request")
                requests.add(event["request_id"])
                request_count += 1
            elif kind in {"response", "error"}:
                answered.add(event["request_id"])
                if kind != "response" or event["status_code"] != 200:
                    continue
                body = event["body"]
                payload = body["choices"][0]["message"]
                if position >= len(native):
                    raise ValueError("extra successful HTTP response")
                saved = native[position]
                if (payload.get("content") or "") != saved["content"]:
                    raise ValueError(
                        "native assistant content differs from HTTP response"
                    )
                if payload.get("reasoning_content") != saved["reasoning_content"]:
                    raise ValueError("native reasoning differs from HTTP response")
                actual = payload.get("tool_calls") or []
                expected = saved.get("tool_calls") or []
                if len(actual) != len(expected):
                    raise ValueError("HTTP tool-call count differs")
                for left, right in zip(actual, expected):
                    for key in ("id", "type"):
                        if left[key] != right[key]:
                            raise ValueError("HTTP tool identity differs")
                    if left["function"] != right["function"]:
                        raise ValueError("HTTP tool arguments differ")
                position += 1
            elif kind == "rollout_end":
                seen_end = event.get("complete") is True
    if not (
        seen_start
        and seen_end
        and requests == answered
        and position == len(native)
        and request_count == info["request_trace"]["request_count"]
    ):
        raise ValueError("incomplete or mismatched HTTP audit")
    return position


def read_scores(run, dataset="r2e", verifiers=None, expected_successes=None):
    """Read a published scoring index; return its path, all rows and passing rows."""
    run = Path(run).resolve()
    if dataset == "r2e":
        index = run / "verification-index.jsonl"
    elif dataset == "swesmith":
        index = run / "scoring" / "score-index.jsonl"
    else:
        raise ValueError(f"unsupported dataset: {dataset}")
    with index.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len({row["unit_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate scoring units")
    if dataset == "r2e":
        passed = [
            row for row in rows
            if row.get("status") == "completed" and row.get("reward") == 1
        ]
        if expected_successes is None:
            expected_successes = 722
    else:
        with (index.parent / "score-summary.json").open() as stream:
            summary = json.load(stream)
        passed = _swesmith_passing_rows(rows, summary, verifiers)
    if expected_successes is not None and len(passed) != expected_successes:
        raise ValueError(f"expected {expected_successes} passes, got {len(passed)}")
    return index, rows, passed


def _swesmith_passing_rows(rows, summary, verifiers):
    if verifiers is None:
        raise ValueError("SWE-smith requires a verifier manifest")
    repos = {}
    with Path(verifiers).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            iid, repo = record["instance_id"], record["repo"]
            if not isinstance(iid, str) or not iid or Path(iid).name != iid or iid == "..":
                raise ValueError(f"invalid manifest instance ID: {iid!r}")
            if iid in repos or not isinstance(repo, str) or not repo.strip():
                raise ValueError(f"duplicate instance or missing repo in manifest: {iid}")
            repos[iid] = repo
    if not rows or not repos or len(rows) % len(repos):
        raise ValueError("scoring index does not cover the verifier roster")
    num_rollouts = len(rows) // len(repos)
    seen = set()
    counts = dict(expected=len(rows), passed=0, failed=0, errors=0)
    passed = []
    for row in rows:
        iid, idx, unit = row["instance_id"], row["rollout_index"], row["unit_id"]
        if iid not in repos or type(idx) is not int or not 0 <= idx < num_rollouts:
            raise ValueError(f"unit outside verifier roster: {unit}")
        if unit != f"{iid}/rollout_{idx}" and not (num_rollouts == 1 and unit == iid):
            raise ValueError(f"unit does not match instance and rollout index: {unit}")
        if (iid, idx) in seen:
            raise ValueError(f"duplicate rollout identity: {unit}")
        seen.add((iid, idx))
        status, reward = row["status"], row["reward"]
        if status == "graded" and type(reward) is int and reward in (0, 1):
            if reward:
                counts["passed"] += 1
                passed.append(dict(row, repo=repos[iid], rollout_idx=idx))
            else:
                counts["failed"] += 1
        elif status == "error" and reward is None:
            counts["errors"] += 1
        else:
            raise ValueError(f"invalid scoring status/reward for {unit}: {status}/{reward}")
    if any(type(summary.get(k)) is not int or summary[k] != v for k, v in counts.items()):
        raise ValueError(f"scoring summary differs from index: {summary} vs {counts}")
    return passed


def load_success(run, score, dataset="r2e"):
    run = Path(run).resolve()
    required_status = {"r2e": "completed", "swesmith": "graded"}[dataset]
    if score.get("status") != required_status or score.get("reward") != 1:
        raise ValueError("not a verifier-passing rollout")
    unit = score["unit_id"]
    directory = (run / "generation" / unit).resolve()
    if not directory.is_relative_to(run / "generation"):
        raise ValueError("unit path escapes generation directory")
    instance = score["instance_id"]
    if not isinstance(instance, str) or Path(instance).name != instance or not instance or instance == "..":
        raise ValueError(f"invalid trajectory instance ID: {instance!r}")
    path = directory / f"{instance}.traj.json"
    native = json.loads(path.read_text())
    exit_status = native["info"]["exit_status"]
    limit_ended = dataset == "swesmith" and exit_status == "LimitsExceeded"
    if native["instance_id"] != instance or (exit_status != "Idle" and not limit_ended):
        raise ValueError("invalid successful trajectory identity/status")
    if set(native["trajs"]) != {"main"}:
        raise ValueError("subagent trajectories require an explicit SFT policy")
    if dataset == "swesmith":
        verification_path = (run / "scoring" / unit / "score.json").resolve()
        if not verification_path.is_relative_to(run / "scoring"):
            raise ValueError("unit path escapes scoring directory")
        detail = json.loads(verification_path.read_text())
        for key in ("unit_id", "instance_id", "rollout_index", "status", "reward", "patch_sha256"):
            if detail[key] != score[key]:
                raise ValueError(f"{unit}: score.json {key} differs from index")
        attempt = detail.get("attempt_id")
        if not isinstance(attempt, str) or not attempt or attempt != native["info"]["request_trace"]["attempt_id"]:
            raise ValueError(f"{unit}: scored attempt differs from trajectory")
        repo = score["repo"]
    else:
        verification_path = run / "verification" / unit / "score.json"
        repo = instance.split("__")[1]
    patch_hash = sha256_file(directory / "model.patch")
    if (
        patch_hash != score["patch_sha256"]
        or patch_hash != native["info"]["patch_export"]["sha256"]
    ):
        raise ValueError("patch differs from scored patch")
    main = native["trajs"]["main"]
    wire_pairs = verify_wire(
        directory / "requests.jsonl", native["info"], main["messages"], main["tools"]
    )
    messages, masked = convert_messages(main["messages"], main["tools"], limit_ended=limit_ended)
    fingerprint = hashlib.sha256(
        json.dumps(
            {"input": messages, "tools": main["tools"]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return dict(
        unit_id=unit,
        instance_id=instance,
        rollout_idx=score["rollout_idx"],
        repo=repo,
        input=messages,
        tools=main["tools"],
        loss_masked_assistant_message_indices=masked,
        trajectory_file=str(path),
        trajectory_sha256=sha256_file(path),
        trajectory_fingerprint=fingerprint,
        patch_sha256=patch_hash,
        verification_file=str(verification_path),
        reward=1,
        wire_response_pairs_checked=wire_pairs,
        # A limit-ended candidate must be length-checked before it can be discarded.
        **({"exit_status": exit_status} if limit_ended else {}),
    )


def split_for(instance_id, validation_percent=5, seed=42):
    bucket = int(hashlib.sha256(f"{seed}:{instance_id}".encode()).hexdigest(), 16) % 100
    return "validation" if bucket < validation_percent else "train"
