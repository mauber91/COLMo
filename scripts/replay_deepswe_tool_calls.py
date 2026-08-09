"""Replay DeepSWE format-failure contexts against an OpenAI-compatible model."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any, cast

JsonObject = dict[str, Any]

BASH_TOOL: JsonObject = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute",
                }
            },
            "required": ["command"],
        },
    },
}


def _load_trajectory(path: Path) -> list[JsonObject]:
    payload = cast(JsonObject, json.loads(path.read_text(encoding="utf-8")))
    return cast(list[JsonObject], payload["messages"])


def _failure_contexts(messages: list[JsonObject]) -> list[list[JsonObject]]:
    contexts: list[list[JsonObject]] = []
    for index, message in enumerate(messages):
        extra = cast(JsonObject, message.get("extra", {}))
        if extra.get("interrupt_type") != "FormatError":
            continue
        response = cast(JsonObject, extra.get("response", {}))
        choices = cast(list[JsonObject], response.get("choices", []))
        if not choices:
            continue
        response_message = cast(JsonObject, choices[0].get("message", {}))
        content = response_message.get("content")
        if isinstance(content, str) and "<|tool_call_start|>" in content:
            contexts.append(messages[:index])
    return contexts


def _api_messages(messages: list[JsonObject]) -> list[JsonObject]:
    allowed = {"role", "content", "tool_calls", "tool_call_id", "name"}
    return [{key: value for key, value in message.items() if key in allowed} for message in messages]


def _request(endpoint: str, body: JsonObject) -> JsonObject:
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": "Bearer local",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return cast(JsonObject, json.load(response))


def _valid_bash_call(response: JsonObject) -> bool:
    choices = cast(list[JsonObject], response.get("choices", []))
    if not choices:
        return False
    message = cast(JsonObject, choices[0].get("message", {}))
    calls = cast(list[JsonObject], message.get("tool_calls") or [])
    if len(calls) != 1:
        return False
    function = cast(JsonObject, calls[0].get("function", {}))
    if function.get("name") != "bash":
        return False
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        return False
    try:
        parsed = cast(JsonObject, json.loads(arguments))
    except json.JSONDecodeError:
        return False
    return isinstance(parsed.get("command"), str) and bool(parsed["command"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--endpoint", default="http://100.82.97.34:8001")
    parser.add_argument("--model", default="lfm2.5-2.6b")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()

    contexts = _failure_contexts(_load_trajectory(args.trajectory))
    if not contexts:
        raise RuntimeError("trajectory contains no raw tool-marker format failures")

    arms: dict[str, str | JsonObject] = {
        "auto": "auto",
        "named_bash": {"type": "function", "function": {"name": "bash"}},
    }
    results: list[JsonObject] = []
    for arm, tool_choice in arms.items():
        for context_index, context in enumerate(contexts):
            for repetition in range(args.repetitions):
                response = _request(
                    args.endpoint,
                    {
                        "model": args.model,
                        "messages": _api_messages(context),
                        "tools": [BASH_TOOL],
                        "tool_choice": tool_choice,
                        "parallel_tool_calls": False,
                        "temperature": 0,
                        "seed": repetition,
                        "max_tokens": 1024,
                    },
                )
                results.append(
                    {
                        "arm": arm,
                        "context": context_index,
                        "repetition": repetition,
                        "valid_bash_call": _valid_bash_call(response),
                    }
                )

    summary = {
        arm: {
            "valid": sum(
                bool(result["valid_bash_call"])
                for result in results
                if result["arm"] == arm
            ),
            "total": sum(result["arm"] == arm for result in results),
        }
        for arm in arms
    }
    print(json.dumps({"contexts": len(contexts), "summary": summary, "runs": results}, indent=2))
    if summary["named_bash"]["valid"] != summary["named_bash"]["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
