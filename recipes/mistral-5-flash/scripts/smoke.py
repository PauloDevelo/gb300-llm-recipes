#!/usr/bin/env python3
"""Run eight smoke checks against a Mistral 5 Flash OpenAI-compatible lane."""

import argparse
import base64
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.openai_client import request_json


def make_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid RGB PNG without embedding a base64 fixture."""

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _capture(
    name: str,
    check: Callable[[], tuple[bool, Any]],
    results: list[dict[str, Any]],
) -> None:
    try:
        ok, detail = check()
    except Exception as exc:  # Each check must not prevent the remaining checks.
        ok = False
        detail = {"error_type": type(exc).__name__}
    results.append({"name": name, "ok": bool(ok), "detail": detail})


def run_smoke(
    root: str,
    base: str,
    model: str,
    *,
    timeout: float = 600,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    def chat(
        content: Any,
        extra: dict[str, Any] | None = None,
        *,
        max_tokens: int = 256,
        stream: bool = False,
    ):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if extra:
            payload.update(extra)
        return request_json(
            base,
            "/chat/completions",
            payload,
            timeout=timeout,
            stream=stream,
        )

    def health():
        response = request_json(root, "/health", timeout=min(timeout, 10))
        return response.status == 200, {"status": response.status}

    def models():
        response = request_json(base, "/models", timeout=min(timeout, 20))
        data = response.body.get("data", [])
        ids = [item.get("id") for item in data]
        selected = next((item for item in data if item.get("id") == model), {})
        return model in ids and selected.get("max_model_len") == 1048576, {
            "ids": ids,
            "max_model_len": selected.get("max_model_len"),
            "context_length": selected.get("context_length"),
        }

    def nonstream():
        response = chat(
            "Reply with exactly: PONG",
            {"reasoning_effort": "low"},
            max_tokens=512,
        )
        message = response.body["choices"][0]["message"]
        text = (message.get("content") or "").strip()
        return response.status == 200 and text == "PONG", {
            "text": text[:120],
            "elapsed_s": response.elapsed_s,
            "usage": response.body.get("usage"),
            "reasoning": bool(message.get("reasoning")),
        }

    def streaming():
        response = chat(
            "Count from 1 to 5, one per line.",
            {"reasoning_effort": "low"},
            max_tokens=256,
            stream=True,
        )
        contents = []
        for chunk in response.chunks:
            data = strict_json_loads(chunk.data)
            for choice in data.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    contents.append(delta["content"])
        text = "".join(contents)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return (
            response.status == 200
            and response.done
            and lines == ["1", "2", "3", "4", "5"]
        ), {
            "chunks": len(response.chunks),
            "done": response.done,
            "content": lines,
            "elapsed_s": response.elapsed_s,
            "first": response.chunks[0].data[:120] if response.chunks else None,
        }

    def reasoning(effort: str):
        def check():
            response = chat(
                "What is 17*23? Show the reasoning then answer.",
                {"reasoning_effort": effort},
                max_tokens=2048,
            )
            message = response.body["choices"][0]["message"]
            text = (message.get("content") or "").strip()
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            return (
                response.status == 200
                and bool(lines)
                and lines[-1] == "391"
                and bool(message.get("reasoning"))
            ), {
                "elapsed_s": response.elapsed_s,
                "text": text[-160:],
                "reasoning_len": len(message.get("reasoning") or ""),
                "usage": response.body.get("usage"),
            }

        return check

    def tool_call():
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        response = chat(
            "What is the weather in Paris? Use the get_weather tool.",
            {"tools": tools, "tool_choice": "auto", "reasoning_effort": "low"},
            max_tokens=1024,
        )
        message = response.body["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        name = calls[0]["function"]["name"] if calls else None
        arguments = calls[0]["function"]["arguments"] if calls else None
        try:
            parsed_arguments = strict_json_loads(arguments or "{}")
        except (json.JSONDecodeError, StrictJsonError):
            parsed_arguments = {}
        return name == "get_weather" and parsed_arguments == {"city": "Paris"}, {
            "finish": response.body["choices"][0].get("finish_reason"),
            "name": name,
            "arguments": arguments,
            "elapsed_s": response.elapsed_s,
        }

    def vision():
        encoded = base64.b64encode(make_png(256, 256, (0, 0, 255))).decode("ascii")
        content = [
            {
                "type": "text",
                "text": "What single color fills this image? Answer with one word.",
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + encoded},
            },
        ]
        response = chat(content, {"reasoning_effort": "low"}, max_tokens=256)
        message = response.body["choices"][0]["message"]
        text = (message.get("content") or "").strip().lower()
        return response.status == 200 and text == "blue", {
            "text": text[:120],
            "elapsed_s": response.elapsed_s,
        }

    _capture("health", health, results)
    _capture("models", models, results)
    _capture("chat-nonstream", nonstream, results)
    _capture("chat-stream", streaming, results)
    _capture("reasoning-high", reasoning("high"), results)
    _capture("reasoning-max", reasoning("max"), results)
    _capture("tool-call", tool_call, results)
    _capture("vision", vision, results)

    passed = sum(1 for result in results if result["ok"])
    return {
        "ok": passed == len(results),
        "passed": passed,
        "total": len(results),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="http://127.0.0.1:30006")
    parser.add_argument("--base")
    parser.add_argument("--model", default="mistral-5-flash")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    report = run_smoke(
        args.root,
        args.base or args.root.rstrip("/") + "/v1",
        args.model,
        timeout=args.timeout,
    )
    report["model"] = args.model
    for result in report["results"]:
        print(f"{'PASS' if result['ok'] else 'FAIL'} {result['name']}")
    print(f"RESULT passed={report['passed']} total={report['total']}")
    if args.out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
