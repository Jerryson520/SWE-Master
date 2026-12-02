"""Opt-in, append-only audit of serialized non-streaming model HTTP calls."""

import json
import os
import time
import uuid
from pathlib import Path


class RequestTraceError(RuntimeError):
    """Fail closed when an enabled audit cannot be persisted."""


class RequestTrace:
    def __init__(self, path, *, instance_id, unit_id, rollout_idx=None, secrets=()):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.attempt_id = uuid.uuid4().hex
        self.context = dict(
            instance_id=instance_id, unit_id=unit_id, rollout_idx=rollout_idx
        )
        self.secrets = [s for s in secrets if isinstance(s, str) and len(s) > 8]
        self.logical_call = 0
        self.http_attempt = 0
        self.last_request_id = None
        self.requests = set()
        self.answered = set()
        self.failed = False
        if self.path.exists() and self.path.stat().st_size:
            with self.path.open("rb") as stream:
                stream.seek(-1, 2)
                incomplete_tail = stream.read(1) != b"\n"
            if incomplete_tail:
                with self.path.open("ab") as stream:
                    stream.write(b"\n")
        self.write("rollout_start")

    def write(self, kind, **data):
        event = dict(
            kind=kind,
            attempt_id=self.attempt_id,
            time=time.time(),
            logical_call=self.logical_call,
            **self.context,
            **data,
        )
        text = json.dumps(event, ensure_ascii=False)
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(text + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as exc:
            self.failed = True
            raise RequestTraceError(
                f"Cannot persist request audit: {self.path}"
            ) from exc

    def request(self, request):
        self.http_attempt += 1
        self.last_request_id = uuid.uuid4().hex
        body = json.loads(request.content)
        self.write(
            "request",
            request_id=self.last_request_id,
            http_attempt=self.http_attempt,
            method=request.method,
            url=str(request.url).split("?")[0],
            body=body,
        )
        self.requests.add(self.last_request_id)

    def response(self, response):
        response.read()
        try:
            body = response.json()
        except ValueError:
            body = response.text
        self.write(
            "response",
            request_id=self.last_request_id,
            http_attempt=self.http_attempt,
            status_code=response.status_code,
            body=body,
            provider_request_id=response.headers.get("x-request-id"),
        )
        self.answered.add(self.last_request_id)

    def error(self, exc):
        self.write(
            "error",
            request_id=self.last_request_id,
            http_attempt=self.http_attempt,
            error_type=type(exc).__name__,
            status_code=getattr(exc, "status_code", None),
        )
        if self.last_request_id is not None:
            self.answered.add(self.last_request_id)

    def finish(self, exit_status):
        complete = not self.failed and self.requests == self.answered
        try:
            self.write(
                "rollout_end",
                exit_status=exit_status,
                complete=complete,
                request_count=len(self.requests),
            )
        except RequestTraceError:
            complete = False
        return dict(
            **self.context,
            attempt_id=self.attempt_id,
            path=str(self.path),
            complete=complete,
            request_count=len(self.requests),
        )


def request_trace_complete(directory, info):
    status = info.get("request_trace") or {}
    if not status.get("complete"):
        return False
    try:
        requests, answered = set(), set()
        first_kind = last_kind = None
        complete = False
        with (Path(directory) / "requests.jsonl").open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    if first_kind is not None:
                        return False
                    continue
                if event.get("attempt_id") != status["attempt_id"]:
                    continue
                kind = event["kind"]
                if first_kind is None:
                    first_kind = kind
                last_kind = kind
                if kind == "request":
                    requests.add(event["request_id"])
                elif kind in {"response", "error"} and event.get("request_id"):
                    answered.add(event["request_id"])
                elif kind == "rollout_end":
                    complete = event["complete"]
        return bool(
            first_kind == "rollout_start"
            and last_kind == "rollout_end"
            and complete
            and len(requests) == status["request_count"]
            and requests == answered
        )
    except (OSError, KeyError, TypeError):
        return False
