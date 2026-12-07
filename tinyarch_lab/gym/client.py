"""Stdlib-only HTTP client for TinyArch Lab Gym & Agent Arena servers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from typing import Any
from urllib import request as urllib_request
from urllib.error import HTTPError


class GymClient:
    """Thread-safe loopback HTTP client speaking the ``/v1/call`` JSON contract."""

    def __init__(self, endpoint: str, *, auth_token: str | None = None, timeout_s: float = 120.0):
        self.endpoint = endpoint.rstrip("/")
        self.auth_token = auth_token
        self.timeout_s = float(timeout_s)

    def call(self, name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        payload = {"name": name, "arguments": dict(arguments or {})}
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        req = urllib_request.Request(f"{self.endpoint}/v1/call", data=body, headers=headers, method="POST")
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gym HTTP {exc.code} calling {name}: {err_body}") from exc
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Gym HTTP server returned a non-object JSON payload")
        return data

    def describe_space(self) -> dict[str, Any]:
        return self.call("describe_space")

    def get_resources(self) -> dict[str, Any]:
        return self.call("get_resources")

    def list_methods(self) -> dict[str, Any]:
        return self.call("list_methods")

    def read_reference(self, topic: str) -> dict[str, Any]:
        return self.call("read_reference", {"topic": topic})

    def quote_experiment(self, **kwargs: Any) -> dict[str, Any]:
        return self.call("quote_experiment", kwargs)

    def run_experiment(self, *, idempotency_key: str | None = None, **kwargs: Any) -> dict[str, Any]:
        key = idempotency_key or f"req-{uuid.uuid4().hex[:16]}"
        return self.call("run_experiment", {"idempotency_key": key, **kwargs})

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.call("get_job", {"job_id": job_id})

    def get_result(self, job_id: str) -> dict[str, Any]:
        return self.call("get_result", {"job_id": job_id})

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self.call("cancel_job", {"job_id": job_id})

    def get_budget(self) -> dict[str, Any]:
        return self.call("get_budget")

    def list_runs(self, *, status: str | None = None, limit: int | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if status is not None:
            args["status"] = status
        if limit is not None:
            args["limit"] = limit
        return self.call("list_runs", args)

    def compare_against_noise_floor(self, **kwargs: Any) -> dict[str, Any]:
        return self.call("compare_against_noise_floor", kwargs)

    def finalize(self, *, winner_job_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.call("finalize", {"winner_job_id": winner_job_id, **kwargs})

    def get_submission(self, submission_id: str | None = None) -> dict[str, Any]:
        args = {"submission_id": submission_id} if submission_id is not None else {}
        return self.call("get_submission", args)
