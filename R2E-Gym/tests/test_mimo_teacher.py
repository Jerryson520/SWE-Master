"""HTTP audit and teacher protocol regression checks, without external API calls."""

import importlib.util, json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import httpx2 as httpx
import yaml
from tenacity import wait_none
from mimoagent.models.openai_chat import OpenAIChatModel, _build_assistant_payload
from mimoagent.agents.cc.cc_agent import CCAgent
from mimoagent.utils.request_trace import request_trace_complete, RequestTraceError
from mimoagent.config import expand_env_vars
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def completion(reasoning="", tools=False):
    msg = dict(role="assistant", content="finished", reasoning_content=reasoning)
    if tools:
        msg.update(
            content=None,
            tool_calls=[
                dict(
                    id="r1",
                    type="function",
                    function=dict(
                        name="Read", arguments='{"file_path":"/testbed/a.py"}'
                    ),
                )
            ],
        )
    return dict(
        id="response1",
        object="chat.completion",
        created=0,
        model="deepseek-flash",
        choices=[
            dict(index=0, message=msg, finish_reason="tool_calls" if tools else "stop")
        ],
        usage=dict(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            prompt_cache_hit_tokens=40,
        ),
    )


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def model(self, serve, name="rollout_0"):
        with patch(
            "mimoagent.models.openai_chat.openai.DefaultHttpxClient",
            side_effect=lambda **kw: httpx.Client(
                transport=httpx.MockTransport(serve), **kw
            ),
        ):
            m = OpenAIChatModel(
                model_name="deepseek-flash",
                record_requests=True,
                model_kwargs=dict(
                    api_key="SENSITIVE_FIXTURE_CREDENTIAL",
                    base_url="http://fixture.invalid/v1",
                    max_retries=0,
                    max_tokens=8192,
                    reasoning_effort="low",
                    top_p=0.95,
                    extra_body={"thinking": {"type": "enabled"}},
                ),
            )
        d = self.root / name
        d.mkdir()
        m.set_request_trace(
            d / "requests.jsonl",
            instance_id="case",
            unit_id="case/" + name,
            rollout_idx=int(name[-1]),
        )
        self.addCleanup(m.client.close)
        return m, d

    def events(self, d):
        return [json.loads(l) for l in (d / "requests.jsonl").read_text().splitlines()]

    def test_real_teacher_protocol_empty_reasoning_and_complete_http_record(self):
        seen = []

        def serve(req):
            seen.append(json.loads(req.content))
            return httpx.Response(200, json=completion(tools=len(seen) == 1))

        m, d = self.model(serve)
        with patch.dict(os.environ, {"LEAF_TEACHER_API_KEY": "EMPTY"}):
            cfg = expand_env_vars(
                yaml.safe_load(
                    (ROOT / "configs/teacher/mimo_deepseek_flash_r2e.yaml").read_text()
                )
            )

        class Env:
            def get_template_vars(self):
                return {"cwd": "/testbed"}

        a = dict(cfg["agent"])
        a.pop("type")
        agent = CCAgent(m, Env(), **a)
        with patch.object(
            agent,
            "_execute_tool",
            return_value={"output": "fixture file", "success": True},
        ):
            status, _ = agent.run("fixture issue")
        self.assertEqual(status, "Idle")
        self.assertEqual(len(seen), 2)
        for body in seen:
            for key in [
                "seed",
                "temperature",
                "presence_penalty",
                "top_k",
                "chat_template_kwargs",
            ]:
                self.assertNotIn(key, body)
            self.assertEqual(body["thinking"], {"type": "enabled"})
            self.assertEqual(body["reasoning_effort"], "low")
            self.assertNotIn("Compact", [d["function"]["name"] for d in body["tools"]])
        self.assertEqual(
            next(x for x in seen[1]["messages"] if x["role"] == "assistant")[
                "reasoning_content"
            ],
            "",
        )
        info = {"request_trace": m.request_trace.finish(status)}
        self.assertTrue(request_trace_complete(d, info))
        events = self.events(d)
        responses = [e for e in events if e["kind"] == "response"]
        self.assertEqual(len(responses), 2)
        self.assertEqual(responses[0]["body"]["usage"]["prompt_cache_hit_tokens"], 40)
        self.assertNotIn(
            "SENSITIVE_FIXTURE_CREDENTIAL", (d / "requests.jsonl").read_text()
        )
        (d / "requests.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events if e["kind"] != "response") + "\n"
        )
        self.assertFalse(request_trace_complete(d, info))

    def test_http_error_retry_and_connection_error_are_correlated(self):
        seen = []

        def serve(req):
            seen.append(req)
            if len(seen) == 1:
                raise httpx.ConnectError("connection failed")
            if len(seen) == 2:
                return httpx.Response(
                    429,
                    json={"error": {"message": "rate limited", "type": "rate_limit"}},
                )
            return httpx.Response(200, json=completion("reason"))

        m, d = self.model(serve)
        with patch.object(m._query.retry, "wait", wait_none()):
            m.query([{"role": "user", "content": "fixture"}])
        info = {"request_trace": m.request_trace.finish("Idle")}
        self.assertTrue(request_trace_complete(d, info))
        events = self.events(d)
        req = [e for e in events if e["kind"] == "request"]
        self.assertEqual([e["http_attempt"] for e in req], [1, 2, 3])
        self.assertEqual({e["logical_call"] for e in req}, {1})
        self.assertEqual(len([e for e in events if e["kind"] == "error"]), 2)

    def test_rollouts_have_distinct_attempts_and_missing_reasoning_is_not_invented(
        self,
    ):
        serve = lambda req: httpx.Response(200, json=completion("r"))
        a, da = self.model(serve, "rollout_0")
        b, db = self.model(serve, "rollout_1")
        self.assertNotEqual(a.request_trace.attempt_id, b.request_trace.attempt_id)
        self.assertNotIn(
            "reasoning_content",
            _build_assistant_payload(SimpleNamespace(content="done", tool_calls=None)),
        )

    def test_audit_write_failure_prevents_http_send(self):
        sent = []
        m, d = self.model(
            lambda req: sent.append(req) or httpx.Response(200, json=completion())
        )
        with patch.object(
            m.request_trace, "write", side_effect=RequestTraceError("disk failure")
        ):
            with self.assertRaises(RequestTraceError):
                m.query([{"role": "user", "content": "fixture"}])
        self.assertEqual(sent, [])

    def test_bad_request_is_not_retried(self):
        n = []

        def serve(req):
            n.append(req)
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "maximum context length exceeded",
                        "code": "context_length_exceeded",
                        "type": "invalid_request_error",
                    }
                },
            )

        m, d = self.model(serve)
        with self.assertRaises(Exception):
            m.query([{"role": "user", "content": "fixture"}])
        self.assertEqual(len(n), 1)
        self.assertTrue(
            request_trace_complete(
                d, {"request_trace": m.request_trace.finish("ModelQueryError")}
            )
        )

    def test_context_limit_delivery_resumes_without_recollecting(self):
        from mimoagent.run.extra import batch

        def serve(req):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "maximum context length exceeded",
                        "code": "context_length_exceeded",
                        "type": "invalid_request_error",
                    }
                },
            )

        m, _ = self.model(serve)

        class Env:
            config = {}

            def get_template_vars(self):
                return {"cwd": "/testbed"}

        class Dataset:
            env = Env()

            def setup_environment(self):
                pass

            def _capture_model_diff(self):
                return "", None

            def cleanup(self):
                pass

        class Progress:
            def on_instance_start(self, *a):
                pass

            def update_instance_status(self, *a):
                pass

            def on_instance_end(self, *a):
                pass

        cfg = {
            "agent": {"type": "cc-agent", "tools": [{"tool": "Read"}]},
            "model": {"model_name": "deepseek-flash", "record_requests": True},
        }
        with (
            patch.object(batch, "get_model", return_value=m),
            patch.object(batch, "make_dataset_env", return_value=Dataset()),
        ):
            batch.process_instance(
                {"instance_id": "case", "problem_statement": "fixture"},
                self.root,
                "results.jsonl",
                cfg,
                Progress(),
                skip_reward=True,
                export_patch=True,
                unit_id="case/rollout_0",
                rollout_idx=0,
            )
        rec = {"instance_id": "case", "exit_status": "ModelQueryError"}
        self.assertTrue(
            batch._completed_unit(
                self.root,
                "case/rollout_0",
                rec,
                record_requests=True,
                export_patch=True,
            )
        )
        d = self.root / "case/rollout_0"
        r = json.loads((d / "case.traj.json").read_text())
        self.assertEqual(r["info"]["terminal_reason"], "context_limit")
        r["info"]["terminal_reason"] = "infrastructure_error"
        (d / "case.traj.json").write_text(json.dumps(r))
        self.assertFalse(
            batch._completed_unit(
                self.root,
                "case/rollout_0",
                rec,
                record_requests=True,
                export_patch=True,
            )
        )

    def test_interrupted_audit_tail_does_not_mix_attempts(self):
        d = self.root / "tail"
        d.mkdir()
        (d / "requests.jsonl").write_text('{"attempt_id":"interrupted')
        from mimoagent.utils.request_trace import RequestTrace

        trace = RequestTrace(
            d / "requests.jsonl", instance_id="case", unit_id="case/rollout_0"
        )
        self.assertTrue(
            request_trace_complete(d, {"request_trace": trace.finish("Idle")})
        )

    def test_verifier_error_categories_and_empty_patch(self):
        import subprocess

        spec = importlib.util.spec_from_file_location(
            "score_mimo_fixtures", ROOT / "scripts/score_mimo_r2e_rollouts.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        row = dict(
            instance_id="case",
            repo_name="aiohttp",
            expected_output_json=json.dumps({"test_one": "PASSED"}),
            verifier_image_id="sha256:fixture",
            prepared_base_sha="a" * 40,
        )

        class Env:
            def __init__(self, **kw):
                self.cleaned = False
                self.copied = False

            def start(self):
                pass

            def cleanup(self):
                self.cleaned = True

            def copy_to(self, *a):
                self.copied = True

            def execute(self, cmd, **kw):
                if "rev-parse HEAD" in cmd:
                    return {"returncode": 0, "output": "a" * 40}
                if cmd == "bash /root/run_tests.sh":
                    return {
                        "returncode": 0,
                        "output": "short test summary info\nPASSED a.py::test_one\n",
                    }
                return {"returncode": 0, "output": ""}

        env = Env()
        with (
            patch.object(module, "local_image_id", return_value="sha256:fixture"),
            patch.object(module, "DockerEnvironment", return_value=env),
        ):
            result = module.verify(row, "", self.root / "empty")
            self.assertEqual(result["reward"], 1)
            self.assertFalse(result["patch_applied"])
            self.assertTrue(env.cleaned)
            original = env.execute

            def timeout(cmd, **kw):
                if cmd == "bash /root/run_tests.sh":
                    raise subprocess.TimeoutExpired(
                        cmd, 1800, output=b"partial test output"
                    )
                return original(cmd, **kw)

            with patch.object(env, "execute", side_effect=timeout):
                result = module.verify(row, "", self.root / "timeout")
                self.assertEqual(result["error_code"], "test_timeout")
                self.assertIsNone(result["reward"])
                self.assertEqual(
                    (self.root / "timeout/test_output.txt").read_text(),
                    "partial test output",
                )

            def fail_apply(cmd, **kw):
                if " apply " in cmd:
                    return {"returncode": 1, "output": "invalid patch context"}
                return original(cmd, **kw)

            with patch.object(env, "execute", side_effect=fail_apply):
                result = module.verify(
                    row, "diff --git a/a.py b/a.py\n", self.root / "apply"
                )
                self.assertEqual(result["error_code"], "patch_apply_failed")
                self.assertIsNone(result["reward"])

    def test_r2e_grade_uses_original_normalization_and_rejects_private_patch(self):
        spec = importlib.util.spec_from_file_location(
            "score_mimo", ROOT / "scripts/score_mimo_r2e_rollouts.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        raw = "short test summary info\nPASSED a.py::test_one\nFAILED a.py::test_two - detail\n"
        reward, parsed, expected = module.grade(
            "aiohttp", json.dumps({"test_one": "PASSED", "test_two": "FAILED"}), raw
        )
        self.assertEqual(reward, 1)
        self.assertEqual(parsed, expected)
        self.assertEqual(
            module.grade(
                "aiohttp", json.dumps({"test_one": "PASSED", "test_two": "PASSED"}), raw
            )[0],
            0,
        )
        with self.assertRaises(ValueError):
            module.grade("aiohttp", "{}", "no tests")
        with self.assertRaises(ValueError):
            module.patch_paths("diff --git a/run_tests.sh b/run_tests.sh\n")
        with self.assertRaises(ValueError):
            module.patch_paths("diff --git a/../bad b/../bad\n")


if __name__ == "__main__":
    unittest.main()
