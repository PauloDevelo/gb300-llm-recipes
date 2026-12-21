import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


def count_for(text: str, overhead: int = 0) -> int:
    return overhead + 5 * text.count("\n") + 7


class TokenizeHandler(QuietHandler):
    def do_POST(self):
        if self.path != "/tokenize":
            self.send_error(404)
            return
        payload = read_json(self)
        self.server.payloads.append(payload)
        if getattr(self.server, "count_value", None) is not None:
            count = self.server.count_value
        else:
            count = count_for(payload.get("prompt", ""), getattr(self.server, "overhead", 0))
        send_json(self, 200, {"count": count})


class WorkloadTests(unittest.TestCase):
    def workloads_module(self):
        try:
            from shared.python import workloads
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"workload module is not implemented: {exc}")
        return workloads

    def test_prompt_is_deterministic_and_nonce_sensitive(self):
        workloads = self.workloads_module()
        self.assertEqual(
            workloads.FAMILIES,
            ("code-json", "summarize-qa", "reasoning-prose"),
        )
        for family in workloads.FAMILIES:
            with self.subTest(family=family):
                first = workloads.build_prompt(family, 4, nonce="alpha")
                again = workloads.build_prompt(family, 4, nonce="alpha")
                other = workloads.build_prompt(family, 4, nonce="beta")
                self.assertIsInstance(first, str)
                self.assertTrue(first)
                self.assertEqual(first, again)
                self.assertNotEqual(first, other)
                self.assertEqual(len(first.splitlines()), 5)
        prompts = {
            workloads.build_prompt(family, 4, nonce="alpha")
            for family in workloads.FAMILIES
        }
        self.assertEqual(len(prompts), len(workloads.FAMILIES))

    def test_unknown_family_rejected(self):
        workloads = self.workloads_module()
        for arguments in (
            ("unknown", 1, "n"),
            ("reasoning-prose", 0, "n"),
            ("reasoning-prose", -1, "n"),
            ("reasoning-prose", True, "n"),
            ("reasoning-prose", 1, ""),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(workloads.WorkloadError):
                    workloads.build_prompt(*arguments[:2], nonce=arguments[2])

    def test_calibration_converges_and_rejects_out_of_band(self):
        workloads = self.workloads_module()
        with running_server(TokenizeHandler) as (base, server):
            server.payloads = []
            line_count = workloads.calibrate_line_count(
                base,
                "test-model",
                "reasoning-prose",
                target_tokens=300,
                nonce="calibration",
                timeout=5,
            )
            prompt = workloads.build_prompt(
                "reasoning-prose", line_count, nonce="calibration"
            )
            count = workloads.count_tokens(base, "test-model", prompt, 5)
            self.assertLessEqual(abs(count - 300), max(1, 300 * 0.02))
            self.assertTrue(server.payloads)
            self.assertEqual(server.payloads[0]["model"], "test-model")
            self.assertIn("prompt", server.payloads[0])

            server.overhead = 100000
            with self.assertRaises(workloads.WorkloadError):
                workloads.calibrate_line_count(
                    base,
                    "test-model",
                    "code-json",
                    target_tokens=300,
                    nonce="calibration",
                    timeout=5,
                )

            server.overhead = 0
            server.count_value = 0
            with self.assertRaises(workloads.WorkloadError):
                workloads.count_tokens(base, "test-model", prompt, 5)

    def test_calibration_validates_inputs_without_requests(self):
        workloads = self.workloads_module()
        with running_server(TokenizeHandler) as (base, server):
            server.payloads = []
            for arguments in (
                {"family": "unknown", "target_tokens": 100},
                {"family": "code-json", "target_tokens": 0},
                {"family": "code-json", "target_tokens": True},
                {"family": "code-json", "target_tokens": 100, "timeout": float("nan")},
                {"family": "code-json", "target_tokens": 100, "timeout": 0},
            ):
                with self.subTest(arguments=arguments):
                    with self.assertRaises(workloads.WorkloadError):
                        workloads.calibrate_line_count(
                            base,
                            "test-model",
                            nonce="n",
                            **{**{"timeout": 5}, **arguments},
                        )
            self.assertEqual(server.payloads, [])


if __name__ == "__main__":
    unittest.main()
