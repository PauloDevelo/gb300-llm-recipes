import hashlib
import importlib.util
import json
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server, send_json


def token_count(text: str) -> int:
    return 5 * text.count("\n") + 7


class SuiteHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        if self.path == "/tokenize":
            prompt = payload.get("prompt", "")
            send_json(self, 200, {"count": token_count(prompt)})
            return
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        prompt = payload["messages"][0]["content"]
        with self.server.lock:
            self.server.payloads.append(prompt)
            seen = self.server.seen.get(prompt, 0) + 1
            self.server.seen[prompt] = seen
        count = token_count(prompt)
        if getattr(self.server, "force_cached", None) is not None:
            cached = self.server.force_cached
        elif getattr(self.server, "no_cache_hits", False):
            cached = 0
        else:
            cached = 100 if seen > 1 and count >= getattr(self.server, "block_size", 1984) else 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        first = {"choices": [{"delta": {"content": "A"}}]}
        self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
        self.wfile.flush()
        time.sleep(0.002)
        second = {
            "choices": [{"delta": {"content": "B"}}],
            "usage": {
                "prompt_tokens": count,
                "completion_tokens": 2,
                "total_tokens": count + 2,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        }
        self.wfile.write(f"data: {json.dumps(second)}\n\n".encode())
        self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TokenizeSequenceHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append(payload)
        if self.server.counts:
            count = self.server.counts.pop(0)
        else:
            count = self.server.fallback
        send_json(self, 200, {"count": count})


class BenchmarkSuiteTests(unittest.TestCase):
    def suite_module(self):
        path = RECIPE / "scripts" / "benchmark_suite.py"
        if not path.is_file():
            self.fail("benchmark suite is not implemented")
        spec = importlib.util.spec_from_file_location("mistral_benchmark_suite", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def write_manifest(self, directory, cells, *, profiles=None, block_size=1984):
        manifest = {
            "schema_version": 1,
            "model": "test-model",
            "attention_block_size_tokens": block_size,
            "sampling": {
                "max_tokens": [16],
                "temperature": 0.7,
                "top_p": 1.0,
                "reasoning_effort": "low",
            },
            "families": ["code-json", "summarize-qa", "reasoning-prose"],
            "input_lengths": [100, 3000],
            "concurrency": [1, 2],
            "cache_modes": ["cold", "warm"],
            "profiles": profiles
            or {"test": {"repetitions": 2, "warmup": 1, "cells": cells}},
        }
        path = Path(directory) / "suite.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return path, manifest

    def cell(self, **overrides):
        cell = {
            "family": "reasoning-prose",
            "input_length": 100,
            "concurrency": [1],
            "cache_mode": "cold",
            "max_tokens": 16,
        }
        cell.update(overrides)
        return cell

    def test_manifest_is_valid_and_profiles_expand(self):
        suite = self.suite_module()
        manifest = suite.load_manifest(RECIPE / "workloads" / "suite.json")
        self.assertEqual(manifest["attention_block_size_tokens"], 1984)
        self.assertEqual(manifest["sampling"]["max_tokens"], [128, 400])
        expected = {
            "screen": (3, 7),
            "core": (16, 42),
            "full": (30, 84),
        }
        for profile, (cell_count, combinations) in expected.items():
            with self.subTest(profile=profile):
                expanded = suite.expand_profile(manifest, profile)
                self.assertEqual(len(expanded["cells"]), cell_count)
                self.assertEqual(
                    sum(len(cell["concurrency"]) for cell in expanded["cells"]),
                    combinations,
                )

    def test_expand_profile_matrix_and_validation(self):
        suite = self.suite_module()
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest = self.write_manifest(
                tmp,
                [],
                profiles={
                    "matrix": {
                        "repetitions": 1,
                        "warmup": 0,
                        "matrix": {
                            "families": ["code-json", "reasoning-prose"],
                            "input_lengths": [100, 3000],
                            "concurrency_by_length": {
                                "100": [1, 2],
                                "3000": [1],
                            },
                            "cache_modes": ["cold", "warm"],
                            "max_tokens": 16,
                        },
                        "cells": [self.cell(family="summarize-qa", input_length=3000)],
                    }
                },
            )
            loaded = suite.load_manifest(path)
            expanded = suite.expand_profile(loaded, "matrix")
            self.assertEqual(len(expanded["cells"]), 2 * 2 * 2 + 1)
            self.assertEqual(
                sum(len(cell["concurrency"]) for cell in expanded["cells"]),
                2 * 2 * (2 + 1) + 1,
            )
            self.assertEqual(
                manifest["profiles"]["matrix"]["matrix"]["families"],
                ["code-json", "reasoning-prose"],
            )
            duplicate = {
                **loaded,
                "profiles": {
                    "bad": {
                        "repetitions": 1,
                        "warmup": 0,
                        "cells": [self.cell(), self.cell()],
                    }
                },
            }
            with self.assertRaises(suite.SuiteError):
                suite.expand_profile(duplicate, "bad")
            with self.assertRaises(suite.SuiteError):
                suite.expand_profile(duplicate, "missing")

    def test_probe_median_accepts_single_outlier_and_rejects_out_of_band(self):
        suite = self.suite_module()
        with running_server(TokenizeSequenceHandler) as (base, server):
            server.payloads = []
            server.counts = [1000, 1100, 1024]
            server.fallback = 1024
            metrics = suite.probe_prompt_tokens(
                base,
                "test-model",
                "code-json",
                5,
                1024,
                nonce="n",
                timeout=5,
            )
            self.assertEqual(metrics["prompt_tokens"], 1024)
            self.assertEqual(metrics["samples"], [1000, 1100, 1024])
            self.assertEqual(metrics["min"], 1000)
            self.assertEqual(metrics["max"], 1100)
            self.assertEqual(len(server.payloads), 3)

            server.counts = [1100, 1120, 1150]
            with self.assertRaises(suite.SuiteError):
                suite.probe_prompt_tokens(
                    base,
                    "test-model",
                    "code-json",
                    5,
                    1024,
                    nonce="n",
                    timeout=5,
                )

    def test_block_size_override_controls_cache_eligibility(self):
        suite = self.suite_module()
        import tempfile
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(tmp, [self.cell()])
                report = suite.run_suite(
                    base + "/v1",
                    base,
                    "test-model",
                    manifest,
                    "test",
                    manifest_path=path,
                    timeout=5,
                    nonce="seed",
                    block_size_tokens=200,
                )
            self.assertEqual(report["config"]["attention_block_size_tokens"], 200)
            self.assertEqual(report["cells"][0]["block_size_tokens"], 200)
            self.assertFalse(report["cells"][0]["cache_eligible"])

    def test_cache_cold_uses_unique_nonces(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(
                    tmp, [self.cell(concurrency=[1, 2], cache_mode="cold")]
                )
                report = suite.run_suite(
                    base + "/v1",
                    base,
                    "test-model",
                    manifest,
                    "test",
                    manifest_path=path,
                    timeout=5,
                    nonce="seed",
                )
            self.assertEqual(len(server.payloads), 9)
            self.assertEqual(len(set(server.payloads)), 9)
            self.assertEqual(len(report["cells"]), 2)
            for cell in report["cells"]:
                self.assertEqual(cell["cache_observed"]["max"], 0)
                self.assertEqual(cell["summary"]["cached_tokens_p50"], 0)

    def test_cache_warm_marks_under_block_prompt_ineligible(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(
                    tmp,
                    [
                        self.cell(input_length=100, cache_mode="warm"),
                        self.cell(input_length=3000, cache_mode="warm"),
                    ],
                )
                report = suite.run_suite(
                    base + "/v1",
                    base,
                    "test-model",
                    manifest,
                    "test",
                    manifest_path=path,
                    timeout=5,
                    nonce="seed",
                )
            under, eligible = report["cells"]
            self.assertFalse(under["cache_eligible"])
            self.assertEqual(under["summary"]["cached_tokens_p50"], 0)
            self.assertTrue(eligible["cache_eligible"])
            self.assertGreater(eligible["summary"]["cached_tokens_p50"], 0)
            self.assertGreater(eligible["cache_observed"]["measured_min"], 0)

    def test_warm_eligible_fails_without_cache_hits(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            server.no_cache_hits = True
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(
                    tmp, [self.cell(input_length=3000, cache_mode="warm")]
                )
                with self.assertRaises(suite.SuiteError):
                    suite.run_suite(
                        base + "/v1",
                        base,
                        "test-model",
                        manifest,
                        "test",
                        manifest_path=path,
                        timeout=5,
                        nonce="seed",
                    )

    def test_cold_fails_if_cache_hits_reported(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            server.force_cached = 50
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(tmp, [self.cell()])
                with self.assertRaises(suite.SuiteError):
                    suite.run_suite(
                        base + "/v1",
                        base,
                        "test-model",
                        manifest,
                        "test",
                        manifest_path=path,
                        timeout=5,
                        nonce="seed",
                    )

    def test_suite_report_records_manifest_and_script_hashes(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(tmp, [self.cell()])
                report = suite.run_suite(
                    base + "/v1",
                    base,
                    "test-model",
                    manifest,
                    "test",
                    manifest_path=path,
                    timeout=5,
                    nonce="seed",
                )
                manifest_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            script_sha = hashlib.sha256(
                (RECIPE / "scripts" / "benchmark_suite.py").read_bytes()
            ).hexdigest()
            self.assertEqual(report["manifest"]["sha256"], manifest_sha)
            self.assertEqual(report["manifest"]["path"], "suite.json")
            self.assertEqual(report["script"]["sha256"], script_sha)
            self.assertEqual(
                report["config_sha256"],
                hashlib.sha256(
                    suite.strict_json_dumps(report["config"], sort_keys=True).encode()
                ).hexdigest(),
            )
            self.assertTrue(report["calibration"])
            cell = report["cells"][0]
            self.assertEqual(cell["family"], "reasoning-prose")
            self.assertEqual(cell["cache_mode"], "cold")
            self.assertIn("warmup_trials", cell)
            self.assertEqual(len(cell["trials"]), 2)

    def test_suite_reports_medians_ttft_itl_tpot(self):
        suite = self.suite_module()
        with running_server(SuiteHandler) as (base, server):
            server.lock = threading.Lock()
            server.payloads = []
            server.seen = {}
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                path, manifest = self.write_manifest(tmp, [self.cell()])
                report = suite.run_suite(
                    base + "/v1",
                    base,
                    "test-model",
                    manifest,
                    "test",
                    manifest_path=path,
                    timeout=5,
                    nonce="seed",
                )
            summary = report["cells"][0]["summary"]
            self.assertGreater(summary["median_ttft_s"], 0)
            self.assertGreater(summary["median_itl_s"], 0)
            self.assertGreater(summary["median_tpot_s"], 0)
            self.assertGreater(summary["median_aggregate_completion_tok_per_s"], 0)
            self.assertEqual(len(report["cells"][0]["warmup_trials"]), 1)
            self.assertEqual(len(report["cells"][0]["trials"]), 2)


if __name__ == "__main__":
    unittest.main()
