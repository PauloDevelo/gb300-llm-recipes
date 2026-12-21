import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_measurement(module, **kwargs):
    try:
        return module.Measurement(**kwargs)
    except TypeError as exc:
        raise AssertionError(f"measurement API is incomplete: {exc}") from exc


class BenchmarkTests(unittest.TestCase):
    def benchmark_module(self):
        try:
            from shared.python import benchmark
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"benchmark core is not implemented: {exc}")
        return benchmark

    def measurement(self, module, index: int, trial: int = 0):
        timestamps = (0.1, 0.2, 0.4) if index == 0 else (0.2, 0.4, 0.7)
        return make_measurement(module,
            trial=trial,
            index=index,
            ttft_s=timestamps[0],
            total_s=0.5 if index == 0 else 0.7,
            prompt_tokens=100,
            completion_tokens=20 + index * 10,
            accepted_draft_tokens=18 + index * 9,
            draft_tokens=40,
            verified_tokens=35,
            spec_steps=10,
            acceptance_histogram=[2, 3, 5],
            nonce=f"nonce-{index}",
            usage={"completion_tokens": 20 + index * 10},
            chunk_timestamps=timestamps,
        )

    def test_summary_separates_throughput_and_acceptance_metrics(self):
        benchmark = self.benchmark_module()
        measurements = [self.measurement(benchmark, 0), self.measurement(benchmark, 1)]
        report = benchmark.summarize_trial(0, 2.0, measurements)
        self.assertEqual(report["total_completion_tokens"], 50)
        self.assertEqual(report["aggregate_completion_tok_per_s"], 25.0)
        self.assertEqual(report["total_accepted_draft_tokens"], 45)
        self.assertEqual(report["total_draft_tokens"], 80)
        self.assertEqual(report["total_verified_tokens"], 70)
        self.assertEqual(report["total_spec_steps"], 20)
        self.assertEqual(report["draft_acceptance_rate"], 0.5625)
        self.assertEqual(report["mean_acceptance_length"], 3.25)
        self.assertEqual(report["acceptance_histogram"], [4, 6, 10])
        self.assertNotIn("aggregate_accepted_tok_per_s", report)
        self.assertEqual(report["median_ttft_s"], 0.15)
        self.assertEqual(report["median_total_s"], 0.6)
        self.assertEqual(report["median_itl_s"], 0.2)
        self.assertEqual(report["median_tpot_s"], 0.2)
        self.assertEqual(report["median_decode_tok_per_s"], 5.0)

    def test_missing_acceptance_metrics_remain_null(self):
        benchmark = self.benchmark_module()
        measurement = make_measurement(benchmark,
            trial=0,
            index=0,
            ttft_s=0.1,
            total_s=0.5,
            prompt_tokens=100,
            completion_tokens=7,
            accepted_draft_tokens=None,
            draft_tokens=None,
            verified_tokens=None,
            spec_steps=None,
            acceptance_histogram=None,
        )
        report = benchmark.summarize_trial(0, 1.0, [measurement])
        self.assertIsNone(report["total_accepted_draft_tokens"])
        self.assertIsNone(report["total_draft_tokens"])
        self.assertIsNone(report["total_verified_tokens"])
        self.assertIsNone(report["total_spec_steps"])
        self.assertIsNone(report["draft_acceptance_rate"])
        self.assertIsNone(report["mean_acceptance_length"])
        self.assertIsNone(report["acceptance_histogram"])
        self.assertEqual(report["total_completion_tokens"], 7)

    def test_invalid_token_metrics_fail(self):
        benchmark = self.benchmark_module()
        for name, value in (
            ("prompt_tokens", float("nan")),
            ("completion_tokens", float("inf")),
            ("accepted_draft_tokens", float("nan")),
            ("draft_tokens", True),
        ):
            with self.subTest(name=name):
                measurement = self.measurement(benchmark, 0)
                object.__setattr__(measurement, name, value)
                with self.assertRaises(ValueError):
                    benchmark.summarize_trial(0, 1.0, [measurement])

    def test_summary_includes_cached_token_and_mtp_derived_fields(self):
        benchmark = self.benchmark_module()
        measurement = make_measurement(
            benchmark,
            trial=0,
            index=0,
            ttft_s=0.1,
            total_s=0.5,
            prompt_tokens=100,
            completion_tokens=7,
            accepted_draft_tokens=5,
            draft_tokens=12,
            verified_tokens=10,
            spec_steps=4,
            acceptance_histogram=[0, 3, 1, 0],
            usage={"prompt_tokens_details": {"cached_tokens": 1984}},
            chunk_timestamps=(0.1, 0.2),
        )
        report = benchmark.summarize_trial(0, 1.0, [measurement])
        self.assertEqual(report["cached_tokens_p50"], 1984)
        self.assertEqual(report["cached_tokens_total"], 1984)
        self.assertEqual(report["per_position_acceptance"], [1.0, 0.25, 0.0])
        self.assertEqual(report["accepted_draft_tokens_per_spec_step"], 1.25)
        self.assertEqual(report["accepted_output_tokens_per_step"], 2.25)

    def test_missing_or_malformed_cached_tokens(self):
        benchmark = self.benchmark_module()
        measurement = make_measurement(
            benchmark,
            trial=0,
            index=0,
            ttft_s=0.1,
            total_s=0.5,
            prompt_tokens=100,
            completion_tokens=7,
            usage={},
            chunk_timestamps=(0.1, 0.2),
        )
        report = benchmark.summarize_trial(0, 1.0, [measurement])
        self.assertIsNone(report["cached_tokens_p50"])
        self.assertIsNone(report["cached_tokens_total"])
        for bad in (
            {"prompt_tokens_details": []},
            {"prompt_tokens_details": {"cached_tokens": "1984"}},
            {"prompt_tokens_details": {"cached_tokens": -1}},
        ):
            with self.subTest(bad=bad):
                object.__setattr__(measurement, "usage", bad)
                with self.assertRaises(ValueError):
                    benchmark.summarize_trial(0, 1.0, [measurement])

    def test_run_cell_rejects_invalid_controls(self):
        benchmark = self.benchmark_module()
        for name, value in (
            ("concurrency", float("nan")),
            ("repetitions", 0),
            ("warmup", -1),
            ("concurrency", True),
        ):
            with self.subTest(name=name, value=value):
                arguments = {"concurrency": 1, "repetitions": 1, "warmup": 0}
                arguments[name] = value
                try:
                    benchmark.run_cell(
                        lambda trial, index, warmup: self.measurement(
                            benchmark, index, trial
                        ),
                        **arguments,
                    )
                except Exception as exc:
                    caught = exc
                else:
                    caught = None
                self.assertIsInstance(caught, ValueError)

    def test_run_cell_excludes_warmup_and_preserves_raw_trials(self):
        benchmark = self.benchmark_module()
        calls = []

        def request_one(trial, index, warmup):
            calls.append((trial, index, warmup))
            time.sleep(0.002)
            return self.measurement(benchmark, index, trial)

        report = benchmark.run_cell(request_one, 2, repetitions=2, warmup=1)

        self.assertEqual(len(report["warmup_trials"]), 1)
        self.assertEqual(len(report["trials"]), 2)
        self.assertEqual(report["summary"]["request_count"], 4)
        self.assertEqual(report["summary"]["total_completion_tokens"], 100)
        self.assertEqual(report["summary"]["total_accepted_draft_tokens"], 90)
        self.assertEqual(report["summary"]["total_draft_tokens"], 160)
        self.assertEqual(report["summary"]["total_verified_tokens"], 140)
        self.assertEqual(report["summary"]["total_spec_steps"], 40)
        self.assertEqual(report["summary"]["median_itl_s"], 0.2)
        self.assertEqual(report["summary"]["median_tpot_s"], 0.2)
        self.assertTrue(report["warmup_trials"][0]["warmup"])
        self.assertTrue(all(not trial["warmup"] for trial in report["trials"]))
        self.assertEqual(len(calls), 6)
        self.assertGreater(report["summary"]["median_aggregate_completion_tok_per_s"], 0)


if __name__ == "__main__":
    unittest.main()
