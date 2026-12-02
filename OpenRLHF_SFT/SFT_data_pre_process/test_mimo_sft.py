"""Protocol conversion and Qwen3.5 real-tokenizer mask regressions (no model weights)."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mimo_sft_data import convert_messages, load_success, read_scores, split_for, strict_object
import prepare_mimo_sft as prep

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    }
]


def call(identifier="c1", reasoning="Inspect the file."):
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": reasoning,
        "tool_calls": [
            {
                "id": identifier,
                "type": "function",
                "function": {"name": "Read", "arguments": '{"file_path":"a.py"}'},
            }
        ],
    }


def fixture(reasoning="Inspect the file.", parallel=False, blocked=False):
    first = call(reasoning=reasoning)
    if parallel:
        first["tool_calls"].append(call("c2")["tool_calls"][0])
    messages = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Fix the issue."},
        first,
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "Read",
            "content": "POLICY_BLOCKED: Do not retry."
            if blocked
            else "print('你好')\n<think>literal code</think>",
        },
    ]
    if parallel:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": "c2",
                "name": "Read",
                "content": "second result",
            }
        )
    messages.append(
        {
            "role": "assistant",
            "reasoning_content": "I have checked it.",
            "content": "Done.",
        }
    )
    converted, masked = convert_messages(messages, TOOLS)
    sample = dict(
        input=converted,
        tools=TOOLS,
        loss_masked_assistant_message_indices=masked,
        unit_id="task/rollout_0",
        instance_id="task",
        rollout_idx=0,
        repo="repo",
        trajectory_file="fixture",
        trajectory_sha256="fixture",
        trajectory_fingerprint="fixture",
        patch_sha256="fixture",
        verification_file="fixture",
        split="train",
    )
    return messages, sample


class ConversionTests(unittest.TestCase):
    def test_arguments_only_change_and_native_immutable(self):
        native, sample = fixture()
        self.assertIsInstance(native[2]["tool_calls"][0]["function"]["arguments"], str)
        for before, after in zip(native, sample["input"]):
            self.assertEqual(before["content"], after["content"])
            self.assertEqual(
                before.get("reasoning_content"), after.get("reasoning_content")
            )
        self.assertEqual(
            sample["input"][2]["tool_calls"][0]["function"]["arguments"],
            {"file_path": "a.py"},
        )

    def test_duplicate_and_nonobject_arguments_rejected(self):
        for value in ('{"a":1,"a":2}', "[]", '{"a":NaN}'):
            with self.assertRaises(ValueError):
                strict_object(value)

    def test_orphan_and_missing_tool_results(self):
        native, _ = fixture()
        native[3]["tool_call_id"] = "wrong"
        with self.assertRaises(ValueError):
            convert_messages(native, TOOLS)
        native, _ = fixture()
        del native[3]
        with self.assertRaises(ValueError):
            convert_messages(native, TOOLS)

    def test_policy_blocks_mask_assistant_without_deleting_context(self):
        native, sample = fixture(parallel=True, blocked=True)
        self.assertEqual(sample["loss_masked_assistant_message_indices"], [2])
        self.assertEqual(len(native), len(sample["input"]))
        self.assertEqual(native[3]["content"], sample["input"][3]["content"])

    def test_split_groups_all_rollouts_of_task(self):
        for i in range(100):
            self.assertEqual(split_for(f"task-{i}"), split_for(f"task-{i}"))
        self.assertEqual(
            {split_for("same-task") for _ in range(3)}, {split_for("same-task")}
        )

    def test_shift_boundary(self):
        self.assertEqual(prep.shift_targets([0, 0, 1, 1, 0]), [0, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            prep.shift_targets([1, 0])


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


class ScoreSourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name).resolve()
        self.instance = "owner__project.revision.func__a"
        self.repo = "swesmith/owner__project.revision"
        self.verifiers = self.run / "verifiers.jsonl"
        write_jsonl(self.verifiers, [{"instance_id": self.instance, "repo": self.repo}])
        self.index = self.run / "scoring/score-index.jsonl"
        self.summary = self.index.with_name("score-summary.json")
        self.index.parent.mkdir()
        self.patch = b"test patch\n"
        digest = hashlib.sha256(self.patch).hexdigest()
        self.rows = [
            dict(instance_id=self.instance, rollout_index=i,
                 unit_id=f"{self.instance}/rollout_{i}", patch_sha256=digest,
                 reward=reward, status=status, error_code=error)
            for i, (reward, status, error) in enumerate([
                (1, "graded", None), (0, "graded", None), (None, "error", "test_timeout")
            ])
        ]
        write_jsonl(self.index, self.rows)
        self.summary.write_text(json.dumps(dict(expected=3, passed=1, failed=1, errors=1)))
        score = self.rows[0]
        self.unit = score["unit_id"]
        self.detail = self.index.parent / self.unit / "score.json"
        self.detail.parent.mkdir(parents=True)
        self.detail.write_text(json.dumps(dict(score, attempt_id="attempt-a")))
        directory = self.run / "generation" / self.unit
        directory.mkdir(parents=True)
        self.patch_path = directory / "model.patch"
        self.patch_path.write_bytes(self.patch)
        final = dict(role="assistant", content="Done.", reasoning_content="Fixed.")
        messages = [dict(role="system", content="Fix the task."), final]
        native = dict(instance_id=self.instance, trajectory_format="mimoagent",
                      info=dict(exit_status="Idle", patch_export=dict(sha256=digest),
                                request_trace=dict(attempt_id="attempt-a", complete=True, request_count=1)),
                      trajs=dict(main=dict(messages=messages, tools=TOOLS)))
        (directory / (self.instance + ".traj.json")).write_text(json.dumps(native))
        events = [
            dict(kind="rollout_start"),
            dict(kind="request", request_id="r1", body=dict(tools=TOOLS)),
            dict(kind="response", request_id="r1", status_code=200,
                 body=dict(choices=[dict(message=final)])),
            dict(kind="rollout_end", complete=True),
        ]
        write_jsonl(directory / "requests.jsonl", [dict(e, attempt_id="attempt-a") for e in events])

    def read_smith(self):
        return read_scores(self.run, dataset="swesmith", verifiers=self.verifiers)

    def sample(self):
        _, _, passed = self.read_smith()
        return load_success(self.run, passed[0], dataset="swesmith")

    def test_swesmith_pass_fail_error_and_provenance(self):
        path, rows, passed = self.read_smith()
        self.assertEqual(path, self.index)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["unit_id"] for r in passed], [self.unit])
        sample = self.sample()
        self.assertEqual((sample["rollout_idx"], sample["repo"]), (0, self.repo))
        self.assertEqual(Path(sample["verification_file"]), self.detail)
        self.assertEqual(sample["wire_response_pairs_checked"], 1)
        self.assertEqual(sample["input"][-1]["reasoning_content"], "Fixed.")

    def test_incomplete_swesmith_run_is_rejected(self):
        self.index.rename(self.index.with_suffix(".tmp"))
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.read_smith()
        self.index.with_suffix(".tmp").rename(self.index)
        self.summary.unlink()
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.read_smith()

    def test_summary_must_match_each_count(self):
        self.summary.write_text(json.dumps(dict(expected=3, passed=2, failed=0, errors=1)))
        with self.assertRaises(ValueError):
            self.read_smith()

    def test_duplicate_unit_is_rejected_even_if_counts_match(self):
        duplicate = dict(self.rows[1], unit_id=self.unit, rollout_index=0)
        write_jsonl(self.index, [self.rows[0], duplicate, self.rows[2]])
        with self.assertRaises(ValueError):
            self.read_smith()

    def test_stale_attempt_is_rejected_even_if_patch_matches(self):
        score = json.loads(self.detail.read_text())
        score["attempt_id"] = "other-attempt"
        self.detail.write_text(json.dumps(score))
        with self.assertRaises(ValueError):
            self.sample()

    def test_changed_model_patch_is_rejected(self):
        self.patch_path.write_bytes(b"changed patch")
        with self.assertRaises(ValueError):
            self.sample()

    def test_capped_swesmith_keeps_final_user_and_verifies_wire(self):
        directory = self.patch_path.parent
        path = directory / (self.instance + ".traj.json")
        native = json.loads(path.read_text())
        native["info"]["exit_status"] = "LimitsExceeded"
        last = {"role": "user", "content": "Continue working."}
        native["trajs"]["main"]["messages"].append(last)
        path.write_text(json.dumps(native))
        sample = self.sample()
        self.assertEqual(sample["exit_status"], "LimitsExceeded")
        self.assertEqual(sample["input"][-1], last)
        self.assertEqual(sample["wire_response_pairs_checked"], 1)
        wire = directory / "requests.jsonl"
        events = [json.loads(line) for line in wire.read_text().splitlines()]
        write_jsonl(wire, events[:-1])  # drop the terminal receipt
        with self.assertRaises(ValueError):
            self.sample()

    def test_r2e_default_reads_original_index_and_status(self):
        # Both layouts exist here so the default must explicitly select R2E.
        index = self.run / "verification-index.jsonl"
        iid = "r2egym__project__abc"
        rows = [
            dict(instance_id=iid, unit_id=f"{iid}/rollout_{i}", rollout_idx=i,
                 status=status, reward=reward, patch_sha256=self.rows[0]["patch_sha256"])
            for i, (status, reward) in enumerate([
                ("completed", 1.0), ("completed", 0.0), ("error", None)
            ])
        ]
        write_jsonl(index, rows)
        path, all_rows, passed = read_scores(self.run, expected_successes=1)
        self.assertEqual(path, index)
        self.assertEqual(len(all_rows), 3)
        self.assertEqual([r["unit_id"] for r in passed], [rows[0]["unit_id"]])


class TokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("QWEN35_TOKENIZER")
        model = Path(configured).expanduser() if configured else prep.DEFAULT_TOKENIZER
        if not configured and not model.is_dir():
            raise unittest.SkipTest("Set QWEN35_TOKENIZER to run the real tokenizer tests")
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        root = Path(__file__).resolve().parents[1] / "chat_templates"
        cls.templates = root
        prep.init_worker(
            model,
            root / "qwen3_5_think_training.jinja",
            root / "qwen3_5_think_serving.jinja",
            cls.temporary.name,
            81920,
        )

    def check_fixture(self, sample):
        row, stats, text, targets = prep.audit_sample(sample)
        self.assertEqual(len(row["input_ids"]), len(row["loss_mask"]))
        self.assertEqual(row["loss_mask"], targets[1:] + [0])
        self.assertEqual(
            stats["prompt_prefix_checks"], len(row["assistant_target_ranges"])
        )
        return row, stats, text, targets

    def test_reasoning_tool_and_final_answer(self):
        _, sample = fixture()
        row, stats, text, targets = self.check_fixture(sample)
        self.assertEqual(stats["known_empty_reasoning_boundary_differences"], 0)
        self.assertEqual(stats["native_full_render_equal"], 1)
        first, end = row["assistant_target_ranges"][0]
        self.assertTrue(all(targets[first:end]))
        self.assertFalse(any(targets[:first]))
        next_first = row["assistant_target_ranges"][1][0]
        self.assertFalse(any(targets[end:next_first]))  # includes entire tool response
        self.assertIn("<function=Read>", text)

    def test_original_empty_reasoning_boundary_is_reported_not_changed(self):
        _, sample = fixture(reasoning="")
        row, stats, _, targets = self.check_fixture(sample)
        self.assertEqual(stats["known_empty_reasoning_boundary_differences"], 1)
        first = row["assistant_target_ranges"][0][0]
        self.assertEqual(row["input_ids"][first - 1], 271)
        self.assertEqual(prep.TOKENIZER.decode([row["input_ids"][first]]), "</think>")
        self.assertEqual(targets[first - 1], 0)
        self.assertEqual(targets[first], 1)
        self.assertEqual(
            row["loss_mask"][first - 1], 1
        )  # predicts closing think, not prompt newline
        self.assertEqual(stats["native_full_render_equal"], 1)

    def test_parallel_calls_and_multiple_responses(self):
        _, sample = fixture(parallel=True)
        _, stats, text, _ = self.check_fixture(sample)
        self.assertEqual(stats["tool_responses"], 2)
        self.assertEqual(text.count("<tool_response>"), 2)

    def test_policy_turn_loss_is_zero(self):
        _, sample = fixture(blocked=True)
        row, stats, _, targets = self.check_fixture(sample)
        first, end = row["assistant_target_ranges"][0]
        self.assertFalse(any(targets[first:end]))
        self.assertFalse(any(row["loss_mask"][first - 1 : end - 1]))
        self.assertTrue(any(row["loss_mask"]))
        self.assertEqual(stats["policy_masked_turns"], 1)

    def test_multiple_real_user_turns_preserve_reasoning(self):
        _, sample = fixture()
        sample["input"] += [
            {"role": "user", "content": "Another task"},
            {
                "role": "assistant",
                "content": "Next",
                "reasoning_content": "New thought",
            },
        ]
        _, stats, text, _ = self.check_fixture(sample)
        self.assertIn("Inspect the file.", text)
        self.assertEqual(stats["native_full_render_different"], 1)

    def test_corrupted_assistant_mask_is_detected(self):
        _, sample = fixture()
        original = prep.TOKENIZER.apply_chat_template

        def corrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get("return_assistant_tokens_mask"):
                result["assistant_masks"][0] = 1
            return result

        with patch.object(prep.TOKENIZER, "apply_chat_template", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "independent offset"):
                prep.audit_sample(sample)

    def test_max_length_rejects_without_truncation(self):
        _, sample = fixture()
        length = len(
            prep.TOKENIZER(
                prep.render(sample["input"], TOOLS, prep.TRAINING),
                add_special_tokens=False,
            )["input_ids"]
        )
        with patch.object(prep, "MAX_LENGTH", length - 1):
            result = prep.process_sample(sample)
        self.assertEqual(result["status"], "over_max_length")
        self.assertEqual(result["num_tokens"], length)

    def test_capped_candidate_is_measured_and_never_trained(self):
        _, sample = fixture()
        sample["exit_status"] = "LimitsExceeded"
        sample["input"].append({"role": "user", "content": "Continue working."})
        length = len(prep.TOKENIZER.apply_chat_template(
            sample["input"], tools=sample["tools"], chat_template=prep.TRAINING,
            enable_thinking=True, tokenize=True, return_dict=True,
        )["input_ids"])
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with patch.object(prep, "OUTPUT", output):
                with patch.object(prep, "MAX_LENGTH", length - 1):
                    result = prep.process_sample(sample)
                    self.assertEqual(result["status"], "over_max_length")
                    self.assertEqual(result["num_tokens"], length)
                with patch.object(prep, "MAX_LENGTH", length):
                    result = prep.process_sample(sample)
                    self.assertEqual(result["status"], "audit_error")
                    self.assertIn("LimitsExceeded", result["error"])
            self.assertEqual(list(output.rglob("*")), [])

    def test_unexpected_nonempty_prefix_difference_fails(self):
        _, sample = fixture()
        original = prep.render

        def corrupt(messages, tools, template, generation=False):
            text = original(messages, tools, template, generation)
            return text + "WRONG" if generation else text

        with patch.object(prep, "render", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "prefix instability"):
                prep.audit_sample(sample)


if __name__ == "__main__":
    unittest.main()
