import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "recipes" / "mistral-5-flash-flare" / "scripts" / "boot_monitor.py"


def load_module():
    spec = importlib.util.spec_from_file_location("flare_boot_monitor", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class BootMonitorTests(unittest.TestCase):
    def test_script_is_lf(self):
        self.assertTrue(SCRIPT.is_file())
        self.assertNotIn(b"\r", SCRIPT.read_bytes())

    def test_wait_for_boot_succeeds(self):
        module = load_module()
        states = iter([("running", False), ("running", False)])
        report = module.wait_for_boot(
            container_name="lane",
            port=30006,
            timeout_s=5,
            interval_s=0.01,
            baseline_swap_mib=10,
            state_reader=lambda: next(states),
            health_probe=lambda: None if False else "ok",
            swap_reader=lambda: 12,
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["health_status"], "ok")
        self.assertEqual(report["swap_growth_mib"], 2.0)

    def test_wait_for_boot_rejects_oom_stopped_and_excess_swap(self):
        module = load_module()
        with self.assertRaises(RuntimeError):
            module.wait_for_boot(
                container_name="lane",
                port=30006,
                timeout_s=5,
                interval_s=0.01,
                baseline_swap_mib=10,
                state_reader=lambda: ("running", True),
                health_probe=lambda: "ok",
                swap_reader=lambda: 12,
            )
        with self.assertRaises(RuntimeError):
            module.wait_for_boot(
                container_name="lane",
                port=30006,
                timeout_s=5,
                interval_s=0.01,
                baseline_swap_mib=10,
                state_reader=lambda: ("running", False),
                health_probe=lambda: "ok",
                swap_reader=lambda: 2000,
            )
        with self.assertRaises(RuntimeError):
            module.wait_for_boot(
                container_name="lane",
                port=30006,
                timeout_s=5,
                interval_s=0.01,
                baseline_swap_mib=10,
                state_reader=lambda: ("exited", False),
                health_probe=lambda: "ok",
                swap_reader=lambda: 12,
            )

    def test_wait_for_boot_rejects_bad_values(self):
        module = load_module()
        for kwargs in (
            {"timeout_s": 0},
            {"interval_s": 0},
            {"baseline_swap_mib": float("nan")},
        ):
            with self.subTest(kwargs=kwargs):
                values = dict(
                    container_name="lane",
                    port=30006,
                    timeout_s=5,
                    interval_s=0.01,
                    baseline_swap_mib=10,
                    state_reader=lambda: ("running", False),
                    health_probe=lambda: "ok",
                    swap_reader=lambda: 12,
                )
                values.update(kwargs)
                with self.assertRaises(ValueError):
                    module.wait_for_boot(**values)


if __name__ == "__main__":
    unittest.main()
