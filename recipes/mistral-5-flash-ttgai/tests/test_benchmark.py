import contextlib
import importlib.util
import inspect
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.http_fixtures import QuietHandler, read_json, running_server


def gpu_metrics(name="NVIDIA GB300", utilization=50.0):
    return {
        "index": 0,
        "name": name,
        "memory.used": 1000.0,
        "memory.total": 256703.0,
        "utilization.gpu": utilization,
        "utilization.memory": 50.0,
        "clocks.sm": 1500.0,
        "clocks.mem": 1400.0,
        "power.draw": 500.0,
        "power.limit": 1000.0,
        "temperature.gpu": 55.0,
        "temperature.memory": 45.0,
        "clocks_event_reasons.active": "None",
    }


class BenchmarkHandler(QuietHandler):
    def do_POST(self):
        payload = read_json(self)
        self.server.payloads.append(payload)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if getattr(self.server, "reasoning_only", False):
            reasoning = {"choices": [{"delta": {"reasoning": "thinking"}}]}
            self.wfile.write(f"data: {json.dumps(reasoning)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
            usage_only = {
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 7,
                    "total_tokens": 107,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            }
            self.wfile.write(f"data: {json.dumps(usage_only)}\n\n".encode())
            self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        if getattr(self.server, "empty_first", False):
            self.wfile.write(b'data: {"choices":[{"delta":{}}]}\n\n')
            self.wfile.flush()
            time.sleep(0.02)
        if getattr(self.server, "reasoning_first", False):
            reasoning = {"choices": [{"delta": {"reasoning": "thinking"}}]}
            self.wfile.write(f"data: {json.dumps(reasoning)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
        first = {"choices": [{"delta": {"content": "A"}}]}
        self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
        self.wfile.flush()
        time.sleep(0.003)

        include_mtp = getattr(self.server, "include_mtp", True)
        accepted = (
            "5"
            if getattr(self.server, "malformed_mtp", False)
            else 13
            if getattr(self.server, "accepted_over_draft", False)
            else 5
        )
        steps = 0 if getattr(self.server, "zero_steps", False) else 4
        details = (
            {"draft_tokens": 12, "accepted_prediction_tokens": accepted}
            if include_mtp
            else {}
        )
        second = {
            "choices": [{"delta": {"content": "B"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 7,
                "total_tokens": 107,
                "prompt_tokens_details": {
                    "cached_tokens": getattr(self.server, "cached_tokens", 0)
                },
                "completion_tokens_details": details,
            },
        }
        if getattr(self.server, "nonfinite_usage", False):
            second["usage"]["nested"] = float("nan")
        if include_mtp:
            histogram = getattr(self.server, "bad_histogram", None)
            if histogram is None:
                histogram = [0, 3, 1, 0]
            second["metrics"] = {
                "speculative_decoding": {
                    "mean_acceptance_length": 2.25,
                    "draft_acceptance_rate": 5 / 12,
                    "acceptance_histogram": histogram,
                    "num_spec_steps": steps,
                    "num_accepted_draft_tokens": accepted,
                    "num_draft_tokens": 12,
                    "num_spec_tokens": 3,
                    "num_verified_draft_tokens": 10,
                }
            }
        self.wfile.write(f"data: {json.dumps(second)}\n\n".encode())
        self.wfile.flush()
        if getattr(self.server, "repeat_usage", None):
            repeated = second if self.server.repeat_usage == "identical" else {
                "choices": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 999},
            }
            self.wfile.write(f"data: {json.dumps(repeated)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class BenchmarkCliTests(unittest.TestCase):
    def benchmark_module(self):
        path = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "benchmark.py"
        self.assertTrue(path.is_file(), "benchmark workflow is not implemented")
        spec = importlib.util.spec_from_file_location("mistral_benchmark", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def measurements(self, report):
        return [
            measurement
            for cell in report["cells"]
            for group in ("warmup_trials", "trials")
            for trial in cell[group]
            for measurement in trial["measurements"]
        ]

    def run_one(self, benchmark, base, **overrides):
        arguments = {
            "concurrency": (1,),
            "repetitions": 1,
            "warmup": 0,
            "cache_mode": "cold",
            "max_tokens": 20,
            "prompt": "Write a test",
            "timeout": 5,
        }
        arguments.update(overrides)
        return benchmark.run_benchmark(base + "/v1", "mistral-5-flash", **arguments)

    def test_cold_cache_uses_unique_nonces_and_preserves_usage(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            report = benchmark.run_benchmark(
                base + "/v1",
                "mistral-5-flash",
                concurrency=(1, 2),
                repetitions=2,
                warmup=1,
                cache_mode="cold",
                max_tokens=20,
                prompt="Write a test",
                timeout=5,
            )
            measurements = self.measurements(report)
            self.assertEqual(len(measurements), 9)
            self.assertEqual(len({item["nonce"] for item in measurements}), 9)
            self.assertEqual(len(server.payloads), 9)
            for payload in server.payloads:
                self.assertTrue(payload["messages"][0]["content"].startswith("Benchmark nonce:"))
            self.assertEqual(report["cells"][1]["summary"]["request_count"], 4)
            self.assertGreater(report["cells"][0]["summary"]["median_ttft_s"], 0)
            first = measurements[0]
            self.assertEqual(first["completion_tokens"], 7)
            self.assertEqual(first["accepted_draft_tokens"], 5)
            self.assertEqual(first["draft_tokens"], 12)
            self.assertEqual(first["verified_tokens"], 10)
            self.assertEqual(first["spec_steps"], 4)
            self.assertEqual(first["acceptance_histogram"], (0, 3, 1, 0))
            self.assertEqual(first["usage"]["completion_tokens_details"]["draft_tokens"], 12)
            self.assertEqual(len(first["chunk_timestamps"]), 2)
            self.assertEqual(report["cells"][0]["summary"]["draft_acceptance_rate"], round(5 / 12, 6))
            self.assertEqual(report["cells"][0]["summary"]["mean_acceptance_length"], 2.25)
            self.assertEqual(report["cells"][0]["summary"]["cached_tokens_p50"], 0)
            self.assertEqual(report["cells"][0]["summary"]["cached_tokens_total"], 0)

    def test_warm_cache_reuses_prompt_within_cell(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            report = self.run_one(benchmark, base, concurrency=(2,), repetitions=2, warmup=1, cache_mode="warm")
            contents = {payload["messages"][0]["content"] for payload in server.payloads}
            self.assertEqual(len(contents), 1)
            self.assertEqual(report["cells"][0]["cache_mode"], "warm")

    def test_missing_mtp_metrics_remain_null(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.include_mtp = False
            report = self.run_one(benchmark, base)
            first = self.measurements(report)[0]
            self.assertIsNone(first["accepted_draft_tokens"])
            self.assertIsNone(first["draft_tokens"])
            self.assertIsNone(first["verified_tokens"])
            self.assertIsNone(first["spec_steps"])
            self.assertIsNone(report["cells"][0]["summary"]["total_accepted_draft_tokens"])
            self.assertIsNone(report["cells"][0]["summary"]["draft_acceptance_rate"])
            self.assertEqual(first["completion_tokens"], 7)

    def test_malformed_mtp_metrics_fail(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.malformed_mtp = True
            with self.assertRaises(ValueError):
                self.run_one(benchmark, base)

    def test_accepted_drafts_cannot_exceed_drafted_tokens(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.accepted_over_draft = True
            with self.assertRaisesRegex(ValueError, "exceed"):
                self.run_one(benchmark, base)

    def test_nonzero_drafts_cannot_have_zero_steps(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.zero_steps = True
            with self.assertRaisesRegex(ValueError, "steps"):
                self.run_one(benchmark, base)

    def test_usage_repeats_must_be_identical(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.repeat_usage = "conflict"
            with self.assertRaisesRegex(ValueError, "usage"):
                self.run_one(benchmark, base)
            server.repeat_usage = "identical"
            report = self.run_one(benchmark, base)
            self.assertEqual(self.measurements(report)[0]["completion_tokens"], 7)

    def test_nonfinite_stream_usage_is_rejected(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.nonfinite_usage = True
            with self.assertRaises(ValueError):
                self.run_one(benchmark, base)

    def test_ttft_uses_first_content_chunk_and_preserves_intervals(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.empty_first = True
            report = self.run_one(benchmark, base)
            first = self.measurements(report)[0]
            self.assertEqual(len(first["chunk_timestamps"]), 2)
            self.assertEqual(first["ttft_s"], first["chunk_timestamps"][0])
            self.assertGreaterEqual(first["ttft_s"], 0.02)
            self.assertIsNotNone(report["cells"][0]["summary"]["median_itl_s"])
            self.assertIsNotNone(report["cells"][0]["summary"]["median_tpot_s"])

    def test_ttft_ignores_reasoning_only_chunks(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.reasoning_first = True
            report = self.run_one(benchmark, base)
            first = self.measurements(report)[0]
            self.assertEqual(len(first["chunk_timestamps"]), 2)
            self.assertEqual(first["ttft_s"], first["chunk_timestamps"][0])
            self.assertGreaterEqual(first["ttft_s"], 0.02)

    def test_invalid_sampling_inputs_fail_before_requests(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            for name, value in (
                ("temperature", float("nan")),
                ("temperature", -0.1),
                ("top_p", float("inf")),
                ("top_p", 0),
                ("max_tokens", 0),
                ("timeout", float("nan")),
            ):
                with self.subTest(name=name, value=value):
                    server.payloads = []
                    try:
                        self.run_one(benchmark, base, **{name: value})
                    except Exception as exc:
                        caught = exc
                    else:
                        caught = None
                    self.assertIsInstance(caught, ValueError)
                    self.assertEqual(server.payloads, [])

    def test_cli_validation_errors_do_not_traceback(self):
        benchmark = self.benchmark_module()
        stderr = io.StringIO()
        result = None
        try:
            with mock.patch.object(
                benchmark,
                "run_benchmark",
                side_effect=ValueError("temperature must be finite"),
            ):
                with contextlib.redirect_stderr(stderr):
                    result = benchmark.main(["--temperature", "nan"])
        except Exception as exc:
            caught = exc
        else:
            caught = None
        self.assertIsNone(caught)
        self.assertEqual(result, 2)
        self.assertIn("finite", stderr.getvalue())

    def test_telemetry_samples_and_warnings_are_embedded(self):
        benchmark = self.benchmark_module()
        self.assertIn("sampler", inspect.signature(benchmark.run_benchmark).parameters)
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            report = self.run_one(
                benchmark,
                base,
                sampler=lambda: {"gpus": [gpu_metrics("NVIDIA RTX PRO 2000", 50.0)]},
                telemetry_interval=0.001,
            )
            self.assertTrue(report["telemetry"]["samples"])
            self.assertTrue(report["telemetry"]["warnings"])
            self.assertEqual(report["telemetry"]["errors"], [])

    def test_incomplete_telemetry_fails_benchmark(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            for sample in (
                {"gpus": []},
                {"gpus": [{"name": "NVIDIA GB300", "utilization.gpu": 50.0}]},
            ):
                with self.subTest(sample=sample):
                    server.payloads = []
                    with self.assertRaises(benchmark.TelemetryError):
                        self.run_one(
                            benchmark,
                            base,
                            sampler=lambda: sample,
                            telemetry_interval=0.001,
                        )

    def test_telemetry_failure_fails_benchmark(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            def broken_sampler():
                raise RuntimeError("sampler failed")
            with self.assertRaises(benchmark.TelemetryError):
                self.run_one(benchmark, base, sampler=broken_sampler, telemetry_interval=0.001)

    def test_cli_telemetry_requires_out_and_merges_samples(self):
        benchmark = self.benchmark_module()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            benchmark.main(["--telemetry"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--telemetry requires --out", stderr.getvalue())

        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "telemetry.json"
                with mock.patch.object(
                    benchmark,
                    "NvidiaSmiSampler",
                    return_value=lambda: {"gpus": [gpu_metrics("NVIDIA RTX PRO 2000", 25.0)]},
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = benchmark.main(
                            [
                                "--base", base + "/v1",
                                "--concurrency", "1",
                                "--repetitions", "1",
                                "--warmup", "0",
                                "--telemetry",
                                "--telemetry-interval", "0.001",
                                "--out", str(out),
                                "--timeout", "5",
                            ]
                        )
                self.assertEqual(result, 0)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertTrue(report["telemetry"]["samples"])
                self.assertTrue(report["telemetry"]["warnings"])

    def test_cli_writes_report(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "benchmark.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    result = benchmark.main(
                        [
                            "--base", base + "/v1",
                            "--concurrency", "1",
                            "--repetitions", "1",
                            "--warmup", "0",
                            "--cache-mode", "cold",
                            "--max-tokens", "20",
                            "--timeout", "5",
                            "--out", str(out),
                        ]
                    )
                self.assertEqual(result, 0)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(len(report["cells"]), 1)
                self.assertEqual(report["config"]["max_tokens"], 20)


    def test_reasoning_only_response_is_recorded_as_missing_content(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            server.reasoning_only = True
            report = self.run_one(benchmark, base)
            first = self.measurements(report)[0]
            self.assertTrue(first["content_missing"])
            self.assertEqual(first["completion_tokens"], 7)
            self.assertGreater(first["ttft_s"], 0)
            self.assertEqual(
                report["cells"][0]["summary"]["missing_content_requests"], 1
            )

    def test_stream_requests_include_usage_option(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            self.run_one(benchmark, base)
            self.assertEqual(len(server.payloads), 1)
            self.assertTrue(server.payloads[0]["stream"])
            self.assertEqual(
                server.payloads[0].get("stream_options"),
                {"include_usage": True},
            )

    def test_benchmark_accepts_prompt_builder(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            report = self.run_one(
                benchmark,
                base,
                prompt="ignored",
                prompt_builder=lambda nonce: f"Custom prompt {nonce}",
            )
            first = self.measurements(report)[0]
            self.assertEqual(len(server.payloads), 1)
            self.assertEqual(
                server.payloads[0]["messages"][0]["content"],
                f"Custom prompt {first['nonce']}",
            )

    def test_prompt_builder_must_be_callable(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            with self.assertRaises(ValueError):
                self.run_one(benchmark, base, prompt_builder="not callable")
            self.assertEqual(server.payloads, [])

    def test_mtp_per_position_and_per_step_metrics(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            server.payloads = []
            report = self.run_one(
                benchmark,
                base,
                concurrency=(1,),
                repetitions=2,
                warmup=0,
            )
            summary = report["cells"][0]["summary"]
            self.assertEqual(summary["accepted_draft_tokens_per_spec_step"], 1.25)
            self.assertEqual(summary["accepted_output_tokens_per_step"], 2.25)
            self.assertEqual(summary["per_position_acceptance"], [1.0, 0.25, 0.0])
            self.assertEqual(summary["cached_tokens_p50"], 0)
            self.assertEqual(summary["cached_tokens_total"], 0)

    def test_malformed_acceptance_histogram_rejected(self):
        benchmark = self.benchmark_module()
        with running_server(BenchmarkHandler) as (base, server):
            for bad in (
                ["bad", 3, 1, 0],
                [-1, 3, 1, 0],
                [0, 3],
                [],
                [0, 3.0, 1, 0],
            ):
                with self.subTest(bad=bad):
                    server.payloads = []
                    server.bad_histogram = bad
                    with self.assertRaises(ValueError):
                        self.run_one(benchmark, base)
            server.bad_histogram = None
            self.run_one(benchmark, base)


if __name__ == "__main__":
    unittest.main()
