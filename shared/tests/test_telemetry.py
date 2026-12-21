import subprocess
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class TelemetryTests(unittest.TestCase):
    def telemetry_module(self):
        try:
            from shared.python import telemetry
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"telemetry support is not implemented: {exc}")
        return telemetry

    def test_recorder_collects_ordered_samples(self):
        telemetry = self.telemetry_module()
        count = 0

        def sampler():
            nonlocal count
            count += 1
            return {"value": count}

        recorder = telemetry.TelemetryRecorder(sampler, interval=0.005)
        recorder.start()
        time.sleep(0.035)
        samples = recorder.stop()
        self.assertGreaterEqual(len(samples), 2)
        self.assertEqual(
            [sample["elapsed_s"] for sample in samples],
            sorted(sample["elapsed_s"] for sample in samples),
        )
        self.assertEqual([sample["value"] for sample in samples], list(range(1, len(samples) + 1)))

    def test_nvidia_smi_parser_preserves_gpu_metrics(self):
        telemetry = self.telemetry_module()

        def runner(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=args[0],
                returncode=0,
                stdout=(
                    "0, NVIDIA GB300, 1000, 256703, 75, 50, 1500, 1400, 500, 1000, 55, 45, None\n"
                    "1, NVIDIA RTX PRO 2000, 100, 16311, 25, 10, 1200, 1000, 50, 100, 40, 35, None\n"
                ),
                stderr="",
            )

        sample = telemetry.NvidiaSmiSampler(runner=runner)()
        self.assertEqual(len(sample["gpus"]), 2)
        self.assertEqual(sample["gpus"][0]["name"], "NVIDIA GB300")
        self.assertEqual(sample["gpus"][0]["power.draw"], 500.0)
        self.assertEqual(sample["gpus"][1]["utilization.gpu"], 25.0)
        self.assertNotIn("uuid", sample["gpus"][0])

    def test_nvidia_smi_preserves_na_optional_memory_temperature(self):
        telemetry = self.telemetry_module()

        def runner(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=args[0],
                returncode=0,
                stdout=(
                    "0, NVIDIA GB300, 1000, 256703, 75, 50, 1500, 1400, 500, 1000, 55, 45, None\n"
                    "1, NVIDIA RTX PRO 2000, 100, 16311, 25, 10, 1200, 1000, 50, 100, 40, N/A, None\n"
                ),
                stderr="",
            )

        sample = telemetry.NvidiaSmiSampler(runner=runner)()
        self.assertEqual(len(sample["gpus"]), 2)
        self.assertIsNone(sample["gpus"][1]["temperature.memory"])
        self.assertEqual(sample["gpus"][1]["temperature.gpu"], 40.0)

    def test_recorder_rejects_invalid_intervals(self):
        telemetry = self.telemetry_module()
        for value in (float("nan"), float("inf"), float("-inf"), 0, -1, True):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    telemetry.TelemetryRecorder(lambda: {}, interval=value)

    def test_nvidia_smi_rejects_nonfinite_metrics(self):
        telemetry = self.telemetry_module()

        def runner(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=args[0],
                returncode=0,
                stdout="0, NVIDIA GB300, nan, 256703, 75, 50, 1500, 1400, 500, 1000, 55, 45, None\n",
                stderr="",
            )

        with self.assertRaisesRegex(telemetry.TelemetryError, "finite"):
            telemetry.NvidiaSmiSampler(runner=runner)()

    def test_nvidia_smi_subprocess_errors_are_safe(self):
        telemetry = self.telemetry_module()

        def runner(command, **kwargs):
            raise subprocess.TimeoutExpired(cmd=command, timeout=10)

        try:
            telemetry.NvidiaSmiSampler(runner=runner)()
        except Exception as exc:
            caught = exc
        else:
            self.fail("nvidia-smi failure was not propagated")
        self.assertIsInstance(caught, telemetry.TelemetryError)
        self.assertNotIn("TimeoutExpired", str(caught))
        self.assertNotIn("cmd=", str(caught))

    def test_empty_inventory_and_unavailable_metrics_are_rejected(self):
        telemetry = self.telemetry_module()
        for stdout in (
            "",
            "0, NVIDIA GB300, N/A, 256703, 75, 50, 1500, 1400, 500, 1000, 55, 45, None\n",
        ):
            with self.subTest(stdout=stdout):
                def runner(*args, **kwargs):
                    return subprocess.CompletedProcess(
                        args=args[0], returncode=0, stdout=stdout, stderr=""
                    )

                with self.assertRaises(telemetry.TelemetryError):
                    telemetry.NvidiaSmiSampler(runner=runner)()

    def test_duplicate_gpu_indices_are_rejected(self):
        telemetry = self.telemetry_module()
        row = "0, NVIDIA GB300, 1000, 256703, 75, 50, 1500, 1400, 500, 1000, 55, 45, None\n"
        def runner(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=args[0], returncode=0, stdout=row + row, stderr=""
            )

        with self.assertRaisesRegex(telemetry.TelemetryError, "duplicate"):
            telemetry.NvidiaSmiSampler(runner=runner)()

    def test_recorder_shutdown_timeout_is_sanitized(self):
        telemetry = self.telemetry_module()
        recorder = telemetry.TelemetryRecorder(lambda: {}, interval=0.01)

        class AliveThread:
            def join(self, timeout):
                self.timeout = timeout

            def is_alive(self):
                return True

        thread = AliveThread()
        recorder._thread = thread
        try:
            recorder.stop()
        except Exception as exc:
            caught = exc
        else:
            caught = None
        self.assertIsInstance(caught, telemetry.TelemetryError)
        self.assertGreaterEqual(thread.timeout, 10)

    def test_warns_about_non_gb300_activity(self):
        telemetry = self.telemetry_module()
        samples = [
            {
                "gpus": [
                    {"name": "NVIDIA GB300", "utilization.gpu": 100.0},
                    {"name": "NVIDIA RTX PRO 2000", "utilization.gpu": 50.0},
                ]
            }
        ]
        self.assertTrue(telemetry.telemetry_warnings(samples))
        self.assertEqual(
            telemetry.telemetry_warnings(
                [{"gpus": [{"name": "NVIDIA GB300", "utilization.gpu": 100.0}]}]
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
