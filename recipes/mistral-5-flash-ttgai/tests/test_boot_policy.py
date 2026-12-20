import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def valid_log(kv=2722884):
    return (
        "(EngineCore pid=156) INFO 12-18 10:11:40 [kv_cache_utils.py:1200] "
        f"GPU KV cache size: {kv:,} tokens, "
        "Maximum concurrency for 1,048,576 tokens per request: 2.60x\n"
    )


class BootPolicyTests(unittest.TestCase):
    def module(self):
        path = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "boot_policy.py"
        self.assertTrue(path.is_file(), "boot policy is missing")
        spec = importlib.util.spec_from_file_location("boot_policy", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_parse_exact_metric(self):
        module = self.module()
        metric = module.parse_kv_metric(valid_log())
        self.assertEqual(metric["kv_tokens"], 2722884)
        self.assertEqual(metric["context_tokens"], 1048576)
        self.assertEqual(metric["concurrency"], 2.60)

    def test_lookalike_and_ambiguous_metrics_are_rejected(self):
        module = self.module()
        with self.assertRaises(module.LifecycleError):
            module.parse_kv_tokens("prefix " + valid_log())
        with self.assertRaises(module.LifecycleError):
            module.parse_kv_tokens(valid_log().rstrip("\n") + " suffix\n")
        with self.assertRaises(module.LifecycleError):
            module.parse_kv_tokens(valid_log() + valid_log(1000))

    def test_metric_lookalikes_and_malformed_numbers_are_rejected(self):
        module = self.module()
        lookalike = valid_log() + "GPU KV cache size: 9,99 tokens\n"
        with self.assertRaises(module.LifecycleError):
            module.parse_kv_tokens(lookalike)
        malformed_count = valid_log().replace("2,722,884", "2,72,884")
        with self.assertRaises(module.LifecycleError):
            module.parse_kv_tokens(malformed_count)
        malformed_decimal = valid_log().replace("2.60x", "2..60x")
        try:
            module.parse_kv_tokens(malformed_decimal)
        except Exception as exc:
            caught = exc
        else:
            caught = None
        self.assertIsInstance(caught, module.LifecycleError)

    def test_boot_assessment_enforces_floor_target_oom_and_swap(self):
        module = self.module()
        healthy = module.assess_boot("running", False, 0, 2722884)
        self.assertTrue(healthy["ok"])
        self.assertEqual(healthy["status"], "healthy")

        below_target = module.assess_boot("running", False, 0, 2000000)
        self.assertTrue(below_target["ok"])
        self.assertEqual(below_target["status"], "below_target")
        self.assertTrue(below_target["warnings"])

        below_floor = module.assess_boot("running", False, 0, 1389884)
        self.assertFalse(below_floor["ok"])
        self.assertTrue(any("floor" in error for error in below_floor["errors"]))

        oom = module.assess_boot("running", True, 0, 2722884)
        self.assertFalse(oom["ok"])
        self.assertTrue(any("OOM" in error for error in oom["errors"]))

        swap = module.assess_boot("running", False, 2048, 2722884)
        self.assertFalse(swap["ok"])
        self.assertTrue(any("swap" in error for error in swap["errors"]))

        exited = module.assess_boot("exited", False, 0, 2722884)
        self.assertFalse(exited["ok"])

    def test_nonfinite_inputs_are_rejected(self):
        module = self.module()
        with self.assertRaises(module.LifecycleError):
            module.assess_boot("running", False, float("nan"), 2722884)
        with self.assertRaises(module.LifecycleError):
            module.assess_boot("running", False, 0, 2722884, target=float("inf"))


if __name__ == "__main__":
    unittest.main()
