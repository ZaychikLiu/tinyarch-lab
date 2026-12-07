#!/usr/bin/env python3
"""Minimal stdlib-only OpenAI-compatible tool-calling agent for TinyArch Lab Arena."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from urllib import request as urllib_request

from tinyarch_lab.gym.client import GymClient


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = {"model": model, "messages": messages, "tools": tools, "tool_choice": "auto"}
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=120.0) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def main() -> int:
    cred_path = os.environ.get("TINYARCH_GYM_CREDENTIAL_FILE")
    if cred_path and Path(cred_path).is_file():
        cred = json.loads(Path(cred_path).read_text(encoding="utf-8"))
        client = GymClient(cred["endpoint"], auth_token=cred["token"])
    else:
        client = GymClient(os.environ["TINYARCH_GYM_ENDPOINT"], auth_token=os.environ.get("TINYARCH_GYM_TOKEN"))

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (and optional OPENAI_BASE_URL / OPENAI_MODEL) to run OpenAI agent")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    instruction = client.read_reference("instruction")["content"]
    space = client.describe_space()
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": f"TinyArch Lab Arena tool: {tool_name}",
                "parameters": {"type": "object", "additionalProperties": True},
            },
        }
        for tool_name in space["workflow"]
    ]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": "Execute the Arena research workflow, compare candidates, and call finalize."},
    ]
    for _ in range(int(os.environ.get("ARENA_MAX_TURNS", "24"))):
        resp = _chat_completion(base_url, api_key, model, messages, openai_tools)
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break
        for tc in tool_calls:
            fn = tc["function"]["name"]
            args = json.loads(tc["function"].get("arguments") or "{}")
            result = client.call(fn, args)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, allow_nan=False)})
            if fn == "finalize":
                print(json.dumps({"submission_id": result["submission_id"], "winner_job_id": result["winner_job_id"]}))
                return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
