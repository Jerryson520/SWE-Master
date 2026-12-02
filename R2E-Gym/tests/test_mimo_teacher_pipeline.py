"""Verify orchestration without sending teacher requests or launching containers."""

from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "teacher_pipeline", ROOT / "scripts/run_mimo_r2e_teacher.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.config = self.run / "teacher-custom.yaml"
        self.config.write_text("{}")
        for name in ["tasks300.jsonl", "verifiers300.jsonl"]:
            (self.run / name).write_text('{"instance_id":"a"}\n{"instance_id":"b"}\n')
        self.key = self.run / "private-key"
        self.key.write_text("PRIVATE_FIXTURE_CREDENTIAL")
        self.calls = []

    def stage(self, name, cmd, log, env):
        self.calls.append((name, cmd, log))
        self.assertTrue(log.is_relative_to(self.run))
        if name == "auditing":
            (self.run / "generation-audit.json").write_text(
                json.dumps(
                    dict(
                        expected_units=6,
                        complete_units=6,
                        retry_or_missing_units=0,
                        units=[],
                    )
                )
            )
        if name == "verifying":
            (self.run / "verification-summary.json").write_text(
                json.dumps(
                    dict(expected_units=6, scored=6, passed=5, failed=1, errors=0)
                )
            )
        return 0

    def execute(self, stage=None, **kwargs):
        return module.pipeline(
            self.run,
            credential_file=self.key,
            config=self.config,
            stage_runner=stage or self.stage,
            **kwargs,
        )

    def test_collection_100_then_independent_verifier_20_and_failed_test_is_valid(self):
        (self.run / "run-manifest.json").write_text(
            '{"formal_collection_started":false}'
        )
        self.assertEqual(self.execute(), 0)
        manifest = json.loads((self.run / "run-manifest.json").read_text())
        self.assertTrue(manifest["formal_collection_started"])
        self.assertTrue(manifest["automatic_verification"])
        self.assertEqual(
            [x[0] for x in self.calls], ["collecting", "auditing", "verifying"]
        )
        collect = self.calls[0][1]
        self.assertEqual(collect[collect.index("--config") + 1], str(self.config))
        self.assertEqual(collect[collect.index("--workers") + 1], "100")
        self.assertEqual(collect[collect.index("--num-rollouts") + 1], "3")
        verify = self.calls[2][1]
        self.assertEqual(verify[verify.index("--workers") + 1], "20")
        self.assertIn("--audit", verify)
        text = (self.run / "pipeline-status.json").read_text()
        self.assertEqual(json.loads(text)["stage"], "completed")
        self.assertNotIn("PRIVATE_FIXTURE_CREDENTIAL", text)

    def test_partial_collection_still_grades_complete_units_and_exits_incomplete(self):
        def partial(name, cmd, log, env):
            result = self.stage(name, cmd, log, env)
            if name == "collecting":
                return 1
            if name == "auditing":
                (self.run / "generation-audit.json").write_text(
                    json.dumps(
                        dict(
                            expected_units=6,
                            complete_units=4,
                            retry_or_missing_units=2,
                            units=[],
                        )
                    )
                )
            if name == "verifying":
                (self.run / "verification-summary.json").write_text(
                    json.dumps(dict(scored=4, passed=3, failed=1, errors=0))
                )
            return result

        self.assertEqual(self.execute(partial), 2)
        self.assertEqual(
            json.loads((self.run / "pipeline-status.json").read_text())["stage"],
            "completed_with_errors",
        )
        self.assertEqual(self.calls[-1][0], "verifying")

    def test_interrupt_does_not_start_grading(self):
        def interrupt(name, *args):
            self.calls.append(name)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.execute(interrupt)
        self.assertEqual(self.calls, ["collecting"])
        self.assertEqual(
            json.loads((self.run / "pipeline-status.json").read_text())["stage"],
            "interrupted",
        )

    def test_duplicate_entry_is_locked(self):
        def locked(name, cmd, log, env):
            if name == "collecting":
                with self.assertRaisesRegex(RuntimeError, "already owns"):
                    self.execute()
            return self.stage(name, cmd, log, env)

        self.assertEqual(self.execute(locked), 0)

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            self.execute(generation="../elsewhere")
        self.assertEqual(self.calls, [])

    def test_audit_failure_stops_before_verification(self):
        def fail(name, cmd, log, env):
            self.calls.append((name, cmd, log))
            return 1 if name == "auditing" else 0

        with self.assertRaisesRegex(RuntimeError, "audit failed"):
            self.execute(fail)
        self.assertEqual([x[0] for x in self.calls], ["collecting", "auditing"])

    def test_verifier_uses_audit_to_skip_corrupt_incomplete_trajectory(self):
        import hashlib
        from unittest.mock import patch

        score_spec = importlib.util.spec_from_file_location(
            "pipeline_score", ROOT / "scripts/score_mimo_r2e_rollouts.py"
        )
        score = importlib.util.module_from_spec(score_spec)
        score_spec.loader.exec_module(score)
        root = self.run / "generation"
        for iid in ["a", "b"]:
            (root / iid).mkdir(parents=True)
        (root / "a" / "a.traj.json").write_text(
            json.dumps(
                {
                    "instance_id": "a",
                    "info": {
                        "patch_export": {
                            "success": True,
                            "sha256": hashlib.sha256(b"").hexdigest(),
                        }
                    },
                }
            )
        )
        (root / "a" / "model.patch").write_text("")
        (root / "b" / "b.traj.json").write_text("corrupt incomplete json")
        (self.run / "generation-audit.json").write_text(
            json.dumps(
                {
                    "expected_units": 2,
                    "units": [
                        {"unit_id": "a", "delivery_complete": True},
                        {"unit_id": "b", "delivery_complete": False},
                    ],
                }
            )
        )
        args = [
            "score",
            "--run",
            str(self.run),
            "--expected-units",
            "2",
            "--audit",
            str(self.run / "generation-audit.json"),
        ]
        with (
            patch("sys.argv", args),
            patch.object(
                score,
                "verify",
                return_value={"instance_id": "a", "status": "completed", "reward": 0},
            ) as verify,
        ):
            score.main()
        self.assertEqual(verify.call_count, 1)
        self.assertEqual(
            json.loads((self.run / "verification-summary.json").read_text())[
                "missing_units"
            ],
            1,
        )

    def test_output_on_different_device_rejected(self):
        if (
            not Path("/dev/shm").is_dir()
            or Path("/dev/shm").stat().st_dev == Path("/").stat().st_dev
        ):
            self.skipTest("No distinct tmpfs")
        with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
            with self.assertRaisesRegex(ValueError, "system disk"):
                module.system_path(Path(directory) / "new-output")
            self.assertFalse((Path(directory) / "new-output").exists())


if __name__ == "__main__":
    unittest.main()
