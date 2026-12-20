import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BootMonitorTests(unittest.TestCase):
    def module(self):
        path = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "boot_monitor.py"
        self.assertTrue(path.is_file(), "boot monitor is missing")
        spec = importlib.util.spec_from_file_location("boot_monitor", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def runner(self, status="running", oom="False", kv=2722884):
        def run(command, **kwargs):
            if command[:2] == ["docker", "inspect"]:
                return subprocess.CompletedProcess(
                    command, 0, stdout=f"{status} {oom}\n", stderr=""
                )
            if command[:2] == ["docker", "logs"]:
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout=(
                        "(EngineCore pid=156) INFO 12-18 10:11:40 "
                        "[kv_cache_utils.py:1200] "
                        f"GPU KV cache size: {kv:,} tokens, "
                        "Maximum concurrency for 1,048,576 tokens per request: 2.60x\n"
                    ),
                    stderr="",
                )
            raise AssertionError(command)

        return run

    def evaluate(self, module, **overrides):
        arguments = {
            "container_name": "mistral5-vllm",
            "port": 30006,
            "baseline_swap_mib": 100,
            "target": 2500000,
            "rollback_below": 1500000,
            "max_swap_growth_mib": 1024,
            "runner": self.runner(),
            "health_check": lambda: True,
            "swap_reader": lambda: 100,
        }
        arguments.update(overrides)
        return module.evaluate_once(**arguments)

    def test_healthy_boot_returns_kv_evidence(self):
        module = self.module()
        report = self.evaluate(module)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["status"], "healthy")
        self.assertEqual(report["kv_tokens"], 2722884)

    def test_not_ready_returns_none(self):
        module = self.module()
        self.assertIsNone(self.evaluate(module, health_check=lambda: False))

    def test_oom_fails_without_calling_health(self):
        module = self.module()
        report = self.evaluate(
            module,
            runner=self.runner(oom="True"),
            health_check=lambda: self.fail("health must not be called after OOM"),
        )
        self.assertFalse(report["ok"])
        self.assertTrue(any("OOM" in error for error in report["errors"]))

    def test_swap_growth_fails(self):
        module = self.module()
        report = self.evaluate(module, swap_reader=lambda: 2200)
        self.assertFalse(report["ok"])
        self.assertTrue(any("swap" in error for error in report["errors"]))

    def test_below_floor_fails(self):
        module = self.module()
        report = self.evaluate(module, runner=self.runner(kv=1389884))
        self.assertFalse(report["ok"])
        self.assertTrue(any("floor" in error for error in report["errors"]))

    def test_nonfinite_samples_fail_before_health_checks(self):
        module = self.module()
        with self.assertRaisesRegex(module.LifecycleError, "finite"):
            self.evaluate(
                module,
                health_check=lambda: False,
                swap_reader=lambda: float("inf"),
            )
        with self.assertRaisesRegex(module.LifecycleError, "finite"):
            self.evaluate(
                module,
                baseline_swap_mib=float("nan"),
                health_check=lambda: False,
            )

    def test_monitor_rejects_invalid_configuration_before_polling(self):
        module = self.module()
        for name, value in (
            ("baseline_swap_mib", float("nan")),
            ("timeout_s", float("inf")),
            ("interval_s", float("nan")),
            ("interval_s", 0),
        ):
            with self.subTest(name=name, value=value):
                arguments = {
                    "container_name": "mistral5-vllm",
                    "port": 30006,
                    "baseline_swap_mib": 100,
                    "timeout_s": 2,
                    "interval_s": 1,
                    "target": 2500000,
                    "rollback_below": 1500000,
                    "max_swap_growth_mib": 1024,
                    "runner": self.runner(),
                    "health_check": lambda: False,
                    "swap_reader": lambda: 100,
                    "clock": lambda: (_ for _ in ()).throw(ValueError("clock called")),
                    "sleeper": lambda seconds: None,
                }
                arguments[name] = value
                try:
                    module.run_monitor(**arguments)
                except Exception as exc:
                    caught = exc
                else:
                    caught = None
                self.assertIsInstance(caught, module.LifecycleError)
                self.assertIn("finite", str(caught))

    def test_subprocess_timeouts_are_sanitized(self):
        module = self.module()

        def runner(command, **kwargs):
            raise subprocess.TimeoutExpired(cmd=command, timeout=20)

        try:
            self.evaluate(module, runner=runner)
        except Exception as exc:
            caught = exc
        else:
            caught = None
        self.assertIsInstance(caught, module.LifecycleError)
        self.assertNotIn("mistral5-vllm", str(caught))
        self.assertNotIn("cmd=", str(caught))

    def test_monitor_times_out_with_evidence(self):
        module = self.module()
        now = [0.0]
        report = module.run_monitor(
            container_name="mistral5-vllm",
            port=30006,
            baseline_swap_mib=100,
            timeout_s=2,
            interval_s=1,
            target=2500000,
            rollback_below=1500000,
            max_swap_growth_mib=1024,
            runner=self.runner(),
            health_check=lambda: False,
            swap_reader=lambda: 100,
            clock=lambda: now[0],
            sleeper=lambda seconds: now.__setitem__(0, now[0] + seconds),
        )
        self.assertFalse(report["ok"])
        self.assertTrue(any("timeout" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
