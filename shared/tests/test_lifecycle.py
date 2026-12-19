import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class LifecycleTests(unittest.TestCase):
    def lifecycle_module(self):
        try:
            from shared.python import lifecycle
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"lifecycle helpers are not implemented: {exc}")
        return lifecycle

    def test_wait_for_free_memory_success_and_timeout(self):
        lifecycle = self.lifecycle_module()
        now = [0.0]
        clock = lambda: now[0]

        def sleeper(seconds):
            now[0] += seconds

        values = iter([100, 200, 300])
        self.assertTrue(
            lifecycle.wait_for_free_memory(
                lambda: next(values),
                250,
                timeout_s=10,
                interval_s=1,
                clock=clock,
                sleeper=sleeper,
            )
        )

        now[0] = 0.0
        self.assertFalse(
            lifecycle.wait_for_free_memory(
                lambda: 100,
                250,
                timeout_s=3,
                interval_s=1,
                clock=clock,
                sleeper=sleeper,
            )
        )

    def test_nonfinite_configuration_and_samples_fail(self):
        lifecycle = self.lifecycle_module()
        with self.assertRaises(lifecycle.LifecycleError):
            lifecycle.wait_for_free_memory(lambda: 100, float("nan"))
        with self.assertRaises(lifecycle.LifecycleError):
            lifecycle.wait_for_free_memory(lambda: float("inf"), 100)
        with self.assertRaises(lifecycle.LifecycleError):
            lifecycle.wait_for_free_memory(lambda: float("nan"), 100)


if __name__ == "__main__":
    unittest.main()
