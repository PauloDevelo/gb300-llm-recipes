import contextlib
import hashlib
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


def token_count(prompt: str) -> int:
    return 2 * (prompt.count("\n") + 1)


class NeedleHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append((self.path, payload))
        if self.path == "/tokenize":
            send_json(self, 200, {"count": token_count(payload["prompt"])})
            return
        if self.path != "/v1/chat/completions":
            send_json(self, 404, {"error": "not found"})
            return
        prompt = payload["messages"][0]["content"]
        question = prompt.rsplit("Question:", 1)[-1]
        depth = re.search(r"depth ([0-9.]+)", question).group(1)
        if self.server.wrong:
            content = "WRONG"
        elif getattr(self.server, "extra_text", False):
            content = self.server.codes[depth] + " extra"
        else:
            content = self.server.codes[depth]
        send_json(
            self,
            200,
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "reasoning": "",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": token_count(prompt),
                    "completion_tokens": 5,
                    "total_tokens": token_count(prompt) + 5,
                },
            },
        )


class NeedleCliTests(unittest.TestCase):
    def needle_module(self):
        path = ROOT / "recipes" / "mistral-5-flash-flare" / "scripts" / "needle.py"
        self.assertTrue(path.is_file(), "needle CLI is missing")
        spec = importlib.util.spec_from_file_location("mistral_needle", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def server(self):
        return running_server(NeedleHandler)

    def initialize(self, server, wrong=False):
        server.payloads = []
        server.wrong = wrong
        server.codes = {
            "0.1": "A1B2C3D4",
            "0.5": "ZQ7XK4M2",
            "0.9": "Z9Y8X7W6",
        }

    def test_multi_depth_needle_passes_with_unique_prompts(self):
        needle = self.needle_module()
        with self.server() as (base, server):
            self.initialize(server)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "needle.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = needle.main(
                        [
                            "--root",
                            base,
                            "--base",
                            base + "/v1",
                            "--target-tokens",
                            "1000",
                            "--depths",
                            "0.1,0.5,0.9",
                            "--timeout",
                            "5",
                            "--out",
                            str(out),
                        ]
                    )
                self.assertEqual(result, 0)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertTrue(report["ok"])
                self.assertEqual(len(report["results"]), 3)
                self.assertEqual(
                    len({item["prompt_sha256"] for item in report["results"]}),
                    3,
                )
                self.assertEqual(
                    [item["depth"] for item in report["results"]],
                    [0.1, 0.5, 0.9],
                )
                self.assertTrue(all(item["ok"] for item in report["results"]))
                self.assertEqual(report["results"][1]["code"], "ZQ7XK4M2")
                positions = [item["position"] for item in report["results"]]
                self.assertEqual(positions, sorted(positions))
                for item in report["results"]:
                    self.assertLessEqual(abs(item["token_depth"] - item["depth"]), 0.05)
                    self.assertGreater(item["prefix_tokens"], 0)
                chat_requests = [
                    payload
                    for path, payload in server.payloads
                    if path == "/v1/chat/completions"
                ]
                self.assertEqual(len(chat_requests), 3)
                for item, payload in zip(report["results"], chat_requests):
                    submitted = payload["messages"][0]["content"]
                    self.assertIsNotNone(item.get("question"))
                    self.assertTrue(submitted.endswith(item["question"]))
                    self.assertEqual(
                        item["prompt_sha256"],
                        hashlib.sha256(submitted.encode("utf-8")).hexdigest(),
                    )
                self.assertNotIn(base, out.read_text(encoding="utf-8"))

    def test_code_with_extra_text_fails_exact_match(self):
        needle = self.needle_module()
        with self.server() as (base, server):
            self.initialize(server)
            server.extra_text = True
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "needle.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = needle.main(
                        [
                            "--root", base,
                            "--base", base + "/v1",
                            "--target-tokens", "1000",
                            "--depths", "0.1,0.5,0.9",
                            "--timeout", "5",
                            "--out", str(out),
                        ]
                    )
                self.assertEqual(result, 1)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertFalse(report["ok"])
                self.assertTrue(all(not item["ok"] for item in report["results"]))

    def test_token_depth_mismatch_is_rejected(self):
        needle = self.needle_module()
        with self.server() as (base, server):
            self.initialize(server)
            def fake_count(root, model, text, timeout):
                lines = text.splitlines()
                if len(lines) <= 100:
                    return 900
                return 2 * len(lines)

            stderr = io.StringIO()
            with mock.patch.object(needle, "count_tokens", side_effect=fake_count):
                with contextlib.redirect_stderr(stderr):
                    result = needle.main(
                        [
                            "--root", base,
                            "--base", base + "/v1",
                            "--target-tokens", "1000",
                            "--depths", "0.1,0.5,0.9",
                            "--timeout", "5",
                        ]
                    )
            self.assertEqual(result, 2)
            self.assertIn("token depth", stderr.getvalue())

    def test_invalid_numeric_inputs_fail_before_requests(self):
        needle = self.needle_module()
        for name, value in (
            ("target_tokens", float("nan")),
            ("timeout", float("inf")),
            ("max_tokens", 0),
            ("depths", (float("nan"), 0.5, 0.9)),
            ("depth_tolerance", float("inf")),
        ):
            with self.subTest(name=name), mock.patch.object(
                needle,
                "count_tokens",
                side_effect=AssertionError("request must not start"),
            ) as count:
                arguments = {
                    "target_tokens": 1000,
                    "depths": (0.1, 0.5, 0.9),
                    "codes": needle.DEFAULT_CODES,
                    "max_tokens": 64,
                    "effort": "low",
                    "timeout": 5,
                    "nonce": "nonce",
                    "depth_tolerance": 0.05,
                }
                arguments[name] = value
                try:
                    needle.run_needle(
                        "http://127.0.0.1",
                        "http://127.0.0.1/v1",
                        "mistral-5-flash",
                        **arguments,
                    )
                except Exception as exc:
                    caught = exc
                else:
                    caught = None
                self.assertIsInstance(caught, needle.NeedleError)
                count.assert_not_called()

    def test_wrong_answer_fails(self):
        needle = self.needle_module()
        with self.server() as (base, server):
            self.initialize(server, wrong=True)
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "needle.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = needle.main(
                        [
                            "--root",
                            base,
                            "--base",
                            base + "/v1",
                            "--target-tokens",
                            "1000",
                            "--depths",
                            "0.1,0.5,0.9",
                            "--timeout",
                            "5",
                            "--out",
                            str(out),
                        ]
                    )
                self.assertEqual(result, 1)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertFalse(report["ok"])
                self.assertTrue(all(not item["ok"] for item in report["results"]))


if __name__ == "__main__":
    unittest.main()
