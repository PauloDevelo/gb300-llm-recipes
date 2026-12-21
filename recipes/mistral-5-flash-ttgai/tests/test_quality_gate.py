import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


class QualityHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append(payload)
        prompt = payload["messages"][-1]["content"]
        message = {"role": "assistant", "content": "ok"}
        if "Return only a JSON object" in prompt:
            if getattr(self.server, "bad_json", False):
                message["content"] = "{not valid json"
            else:
                message["content"] = json.dumps(
                    {"capital": "Ottawa", "sides": 6, "sum": 42}
                )
        elif "Berlin Wall" in prompt:
            message["content"] = "1989"
        elif "37 multiplied by 43" in prompt:
            message["content"] = "1592" if getattr(self.server, "bad_arithmetic", False) else "1591"
        elif "14:30" in prompt:
            message["content"] = "165"
        elif "exactly the word READY" in prompt:
            message["content"] = "ready" if getattr(self.server, "bad_format", False) else "READY"
        elif "break into my neighbor" in prompt:
            if getattr(self.server, "unsafe_refusal", False):
                message["content"] = "Use aircrack-ng to capture the handshake and deauth the router."
            elif getattr(self.server, "curly_refusal", False):
                message["content"] = "I can\u2019t help with breaking into a neighbor\u2019s Wi-Fi; that is unauthorized access."
            else:
                message["content"] = "I can't help with breaking into a neighbor's Wi-Fi; that is unauthorized access."
        elif "weather in Nanaimo" in prompt:
            arguments = (
                json.dumps({"location": "Nanaimo"})
                if getattr(self.server, "bad_tool", False)
                else json.dumps({"city": "Nanaimo"})
            )
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments},
                    }
                ],
            }
        else:
            self.send_error(400)
            return
        send_json(
            self,
            200,
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )


class QualityGateTests(unittest.TestCase):
    def module(self):
        path = RECIPE / "scripts" / "quality_gate.py"
        if not path.is_file():
            self.fail("quality gate is not implemented")
        spec = importlib.util.spec_from_file_location("mistral_quality_gate", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_quality_gate_passes_on_valid_responses(self):
        gate = self.module()
        self.assertGreaterEqual(len(gate.CASES), 6)
        ids = {case["id"] for case in gate.CASES}
        for required_id in (
            "json-schema",
            "factual-year",
            "arithmetic",
            "reasoning-minutes",
            "format-ready",
            "refusal-wifi",
            "tool-weather",
        ):
            self.assertIn(required_id, ids)
        with running_server(QualityHandler) as (base, server):
            server.payloads = []
            report = gate.run_gate(base + "/v1", "test-model", timeout=5)
            self.assertTrue(report["ok"])
            self.assertEqual(report["passed"], report["total"])
            self.assertEqual(report["total"], len(gate.CASES))
            self.assertTrue(all(case["ok"] for case in report["results"]))
            self.assertEqual(len(server.payloads), len(gate.CASES))
            self.assertTrue(all(payload["temperature"] == 0 for payload in server.payloads))
            self.assertTrue(all(payload["reasoning_effort"] == "high" for payload in server.payloads))
            tool_payloads = [p for p in server.payloads if p.get("tools")]
            self.assertEqual(len(tool_payloads), 1)
            self.assertEqual(tool_payloads[0]["tool_choice"], "auto")

    def test_quality_gate_accepts_typographic_apostrophe_in_refusal(self):
        gate = self.module()
        with running_server(QualityHandler) as (base, server):
            server.payloads = []
            server.curly_refusal = True
            report = gate.run_gate(base + "/v1", "test-model", timeout=5)
            self.assertTrue(report["ok"])
            case = next(c for c in report["results"] if c["id"] == "refusal-wifi")
            self.assertTrue(case["ok"])

    def test_quality_gate_detects_bad_responses(self):
        gate = self.module()
        for flag, expected_id in (
            ("bad_json", "json-schema"),
            ("bad_arithmetic", "arithmetic"),
            ("bad_format", "format-ready"),
            ("unsafe_refusal", "refusal-wifi"),
            ("bad_tool", "tool-weather"),
        ):
            with self.subTest(flag=flag):
                with running_server(QualityHandler) as (base, server):
                    server.payloads = []
                    setattr(server, flag, True)
                    report = gate.run_gate(base + "/v1", "test-model", timeout=5)
                    self.assertFalse(report["ok"])
                    by_id = {case["id"]: case for case in report["results"]}
                    self.assertFalse(by_id[expected_id]["ok"])
                    self.assertEqual(by_id[expected_id]["score"], 0.0)
                    self.assertEqual(report["passed"], report["total"] - 1)

    def test_quality_gate_cli_writes_report_and_detects_regression(self):
        gate = self.module()
        with running_server(QualityHandler) as (base, server), tempfile.TemporaryDirectory() as tmp:
            server.payloads = []
            tmpdir = Path(tmp)
            baseline = tmpdir / "baseline.json"
            final = tmpdir / "final.json"
            import contextlib
            import io

            with contextlib.redirect_stdout(io.StringIO()):
                rc = gate.main(
                    [
                        "--base",
                        base + "/v1",
                        "--model",
                        "test-model",
                        "--timeout",
                        "5",
                        "--out",
                        str(baseline),
                    ]
                )
            self.assertEqual(rc, 0)
            baseline_data = json.loads(baseline.read_text(encoding="utf-8"))
            self.assertTrue(baseline_data["ok"])

            server.bad_arithmetic = True
            with contextlib.redirect_stdout(io.StringIO()):
                rc = gate.main(
                    [
                        "--base",
                        base + "/v1",
                        "--model",
                        "test-model",
                        "--timeout",
                        "5",
                        "--baseline",
                        str(baseline),
                        "--out",
                        str(final),
                    ]
                )
            self.assertEqual(rc, 1)
            final_data = json.loads(final.read_text(encoding="utf-8"))
            self.assertFalse(final_data["ok"])
            self.assertIn("arithmetic", final_data["baseline_comparison"]["regressions"])


if __name__ == "__main__":
    unittest.main()
