import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


class SmokeHandler(QuietHandler):
    def do_GET(self):
        if self.path == "/health":
            status = 503 if getattr(self.server, "fail_health", False) else 200
            send_json(self, status, {"status": "ok"})
            return
        if self.path == "/v1/models":
            send_json(
                self,
                200,
                {
                    "data": [
                        {
                            "id": "mistral-5-flash",
                            "max_model_len": 1048576,
                            "context_length": 1048576,
                        }
                    ]
                },
            )
            return
        send_json(self, 404, {"error": "not found"})

    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append(payload)
        if self.path != "/v1/chat/completions":
            send_json(self, 404, {"error": "not found"})
            return
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = ["1\n2", "\n3\n", "4\n5\n"]
            if getattr(self.server, "stream_extra", False):
                chunks[-1] += "6\n"
            for content in chunks:
                data = json.dumps({"choices": [{"delta": {"content": content}}]})
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            if (payload.get("stream_options") or {}).get("include_usage"):
                cached = 0 if getattr(self.server, "cache_disabled", False) else 1984
                usage = {
                    "prompt_tokens": 3946,
                    "completion_tokens": 5,
                    "total_tokens": 3951,
                    "prompt_tokens_details": {
                        "cached_tokens": cached,
                        "created_cache_tokens": 0,
                        "multimodal_tokens": None,
                    },
                }
                data = json.dumps({"choices": [], "usage": usage})
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return

        status = 200
        message = payload["messages"][0]
        content = message["content"]
        cached_tokens = 0
        created_cache_tokens = 0
        if isinstance(content, list):
            text = getattr(self.server, "vision_text", "blue")
            reasoning = ""
            tool_calls = None
        elif "tools" in payload:
            text = None
            reasoning = ""
            status = getattr(self.server, "tool_status", 200)
            arguments = getattr(self.server, "tool_arguments", {"city": "Paris"})
            tool_calls = [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps(arguments),
                    },
                }
            ]
        else:
            effort = payload.get("reasoning_effort")
            text = (
                getattr(self.server, "reasoning_text", "391")
                if effort in ("high", "max")
                else "PONG"
            )
            reasoning = "worked example" if effort in ("high", "max") else ""
            tool_calls = None
            if isinstance(content, str) and content.startswith("Session "):
                self.server.cache_calls = getattr(self.server, "cache_calls", 0) + 1
                if not getattr(self.server, "cache_disabled", False):
                    if self.server.cache_calls == 1:
                        created_cache_tokens = 1984
                    else:
                        cached_tokens = 1984

        msg = {"role": "assistant", "content": text, "reasoning": reasoning}
        if reasoning and getattr(self.server, "reasoning_field", "reasoning") != "reasoning":
            msg = {
                "role": "assistant",
                "content": text,
                getattr(self.server, "reasoning_field", "reasoning"): reasoning,
            }
        if tool_calls is not None:
            msg["tool_calls"] = tool_calls
        send_json(
            self,
            status,
            {
                "choices": [
                    {
                        "message": msg,
                        "finish_reason": "tool_calls" if tool_calls else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens,
                        "created_cache_tokens": created_cache_tokens,
                        "multimodal_tokens": None,
                    },
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )


class SmokeTests(unittest.TestCase):
    def smoke_module(self):
        path = ROOT / "recipes" / "mistral-5-flash-flare" / "scripts" / "smoke.py"
        self.assertTrue(path.is_file(), "smoke workflow is not implemented")
        spec = importlib.util.spec_from_file_location("mistral_smoke", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_cli_passes_all_ten_checks_and_writes_report(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            server.payloads = []
            server.fail_health = False
            server.cache_calls = 0
            server.vision_text = "blue"
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "smoke.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = smoke.main(
                        [
                            "--root",
                            base,
                            "--base",
                            base + "/v1",
                            "--out",
                            str(out),
                            "--timeout",
                            "5",
                        ]
                    )
                self.assertEqual(result, 0)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(report["passed"], 10)
                self.assertEqual(report["total"], 10)
                self.assertTrue(report["ok"])
                self.assertTrue(any("tools" in payload for payload in server.payloads))
                self.assertTrue(any(payload.get("stream") for payload in server.payloads))
                self.assertTrue(
                    any(
                        isinstance(payload["messages"][0]["content"], list)
                        for payload in server.payloads
                    )
                )
                cache_payloads = [
                    payload
                    for payload in server.payloads
                    if isinstance(payload["messages"][0]["content"], str)
                    and payload["messages"][0]["content"].startswith("Session ")
                ]
                self.assertGreaterEqual(len(cache_payloads), 3)
                self.assertTrue(
                    any(
                        (payload.get("stream_options") or {}).get("include_usage")
                        for payload in cache_payloads
                    )
                )

    def run_with_flags(self, smoke, base, server, **flags):
        server.payloads = []
        server.fail_health = False
        server.cache_calls = 0
        for name, value in flags.items():
            setattr(server, name, value)
        return smoke.run_smoke(base, base + "/v1", "mistral-5-flash", timeout=5)

    def check_result(self, report, name):
        return next(item for item in report["results"] if item["name"] == name)

    def test_stream_answer_is_exact_and_independent_of_chunking(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(smoke, base, server)
            self.assertTrue(self.check_result(report, "chat-stream")["ok"])
            report = self.run_with_flags(smoke, base, server, stream_extra=True)
            self.assertFalse(self.check_result(report, "chat-stream")["ok"])

    def test_reasoning_answer_must_be_exact(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(
                smoke, base, server, reasoning_text="391 extra"
            )
            self.assertFalse(self.check_result(report, "reasoning-high")["ok"])
            self.assertFalse(self.check_result(report, "reasoning-max")["ok"])

    def test_vision_answer_must_be_exact(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(
                smoke, base, server, vision_text="blue clearly"
            )
            self.assertFalse(self.check_result(report, "vision")["ok"])

    def test_reasoning_accepts_markdown_wrapped_final_answer(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(
                smoke, base, server, reasoning_text="**Answer: 391**"
            )
            self.assertTrue(self.check_result(report, "reasoning-high")["ok"])
            self.assertTrue(self.check_result(report, "reasoning-max")["ok"])

    def test_reasoning_accepts_flare_reasoning_content_field(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(
                smoke,
                base,
                server,
                reasoning_text="**Answer: 391**",
                reasoning_field="reasoning_content",
            )
            self.assertTrue(self.check_result(report, "reasoning-high")["ok"])
            self.assertTrue(self.check_result(report, "reasoning-max")["ok"])

    def test_cache_hit_checks_fail_when_cached_tokens_are_zero(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(smoke, base, server, cache_disabled=True)
            self.assertFalse(self.check_result(report, "cache-hit-nonstream")["ok"])
            self.assertFalse(self.check_result(report, "cache-hit-stream")["ok"])
            self.assertEqual(report["passed"], 8)
            self.assertEqual(report["total"], 10)

    def test_tool_call_requires_http_success(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(smoke, base, server, tool_status=503)
            self.assertFalse(self.check_result(report, "tool-call")["ok"])

    def test_tool_call_rejects_extra_arguments(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            report = self.run_with_flags(
                smoke,
                base,
                server,
                tool_arguments={"city": "Paris", "units": "celsius"},
            )
            self.assertFalse(self.check_result(report, "tool-call")["ok"])

    def test_health_failure_is_reported_without_stopping_other_checks(self):
        smoke = self.smoke_module()
        with running_server(SmokeHandler) as (base, server):
            server.payloads = []
            server.fail_health = True
            server.cache_calls = 0
            server.vision_text = "blue"
            report = smoke.run_smoke(base, base + "/v1", "mistral-5-flash", timeout=5)
            self.assertFalse(report["ok"])
            self.assertEqual(report["passed"], 9)
            self.assertEqual(report["total"], 10)
            health = next(item for item in report["results"] if item["name"] == "health")
            self.assertFalse(health["ok"])


if __name__ == "__main__":
    unittest.main()
