import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def valid_snapshot():
    return {
        "system": "Linux",
        "machine": "aarch64",
        "page_size": 65536,
        "driver_version": "595.99.02",
        "coherency_parameter": "",
        "gpus": [
            {
                "name": "NVIDIA GB300",
                "uuid": "GPU-" + "abcdef12-0000-4000-8000-000000000000",
                "memory.total": 256703,
                "addressing_mode": "ATS",
            },
            {
                "name": "NVIDIA RTX PRO 2000",
                "uuid": "GPU-" + "12345678-0000-4000-8000-000000000001",
                "memory.total": 16311,
                "addressing_mode": "HMM",
            },
        ],
        "meminfo": {
            "MemTotal": 780079552,
            "MemAvailable": 419430400,
            "SwapTotal": 134217664,
            "SwapFree": 130314944,
        },
        "disk_free_bytes": 500 * 2**30,
        "port_in_use": False,
        "container_exists": False,
    }


def recipe():
    return {
        "hardware": {
            "coherency_profiles": [
                {
                    "id": "pre-r610-full-coherent",
                    "driver": "595.99.02",
                    "parameter": "",
                    "status": "tested",
                },
                {
                    "id": "cdmm",
                    "driver": ">=610",
                    "parameter": "driver",
                    "status": "unvalidated",
                },
            ]
        }
    }


class PreflightTests(unittest.TestCase):
    def preflight_module(self):
        try:
            from shared.python import preflight
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"preflight is not implemented: {exc}")
        return preflight

    def evaluate(self, module, snapshot, **kwargs):
        kwargs.setdefault(
            "gpu_selector",
            lambda gpus, required_uuid: next(
                gpu for gpu in gpus if gpu["uuid"] == required_uuid
            ),
        )
        kwargs.setdefault("required_uuid", snapshot["gpus"][0]["uuid"])
        kwargs.setdefault("min_available_gib", 320)
        kwargs.setdefault("min_free_disk_gib", 450)
        kwargs.setdefault("checkpoint_bytes", 240 * 2**30)
        return module.evaluate_preflight(
            snapshot,
            recipe(),
            **kwargs,
        )

    def test_valid_baseline_snapshot_passes_without_leaking_uuid(self):
        preflight = self.preflight_module()
        report = self.evaluate(preflight, valid_snapshot())
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["profile"], "pre-r610-full-coherent")
        self.assertNotIn("abcdef12-0000", json.dumps(report))

    def test_cdmm_requires_explicit_unvalidated_approval(self):
        preflight = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["driver_version"] = "610.0.0"
        snapshot["coherency_parameter"] = "driver"
        blocked = self.evaluate(preflight, snapshot)
        self.assertFalse(blocked["ok"])
        self.assertTrue(any("unvalidated" in error for error in blocked["errors"]))
        allowed = self.evaluate(preflight, snapshot, allow_unvalidated=True)
        self.assertTrue(allowed["ok"], allowed)
        self.assertTrue(allowed["warnings"])

    def test_unknown_coherency_combination_fails(self):
        preflight = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["driver_version"] = "610.0.0"
        snapshot["coherency_parameter"] = ""
        report = self.evaluate(preflight, snapshot)
        self.assertFalse(report["ok"])
        self.assertTrue(any("coherency" in error for error in report["errors"]))

    def test_evaluator_requires_a_recipe_gpu_selector(self):
        preflight = self.preflight_module()
        report = self.evaluate(preflight, valid_snapshot(), gpu_selector=None)
        self.assertFalse(report["ok"])
        self.assertTrue(any("selector" in error for error in report["errors"]))

    def test_resource_port_and_container_checks_fail_closed(self):
        preflight = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["meminfo"]["MemAvailable"] = 100 * 1048576
        snapshot["disk_free_bytes"] = 100 * 2**30
        snapshot["port_in_use"] = True
        snapshot["container_exists"] = True
        report = self.evaluate(preflight, snapshot)
        self.assertFalse(report["ok"])
        for marker in ("memory", "disk", "port", "container"):
            self.assertTrue(any(marker in error for error in report["errors"]), marker)
        allowed = self.evaluate(preflight, snapshot, allow_existing=True)
        self.assertFalse(any("container" in error for error in allowed["errors"]))

    def test_nonfinite_resources_fail_closed(self):
        preflight = self.preflight_module()
        for name, value in (
            ("min_available_gib", float("nan")),
            ("min_free_disk_gib", float("inf")),
            ("checkpoint_bytes", float("nan")),
        ):
            with self.subTest(name=name):
                report = self.evaluate(preflight, valid_snapshot(), **{name: value})
                self.assertFalse(report["ok"])
                self.assertTrue(
                    any("finite" in error for error in report["errors"]),
                    report["errors"],
                )

        for name, value in (
            ("MemAvailable", float("nan")),
            ("SwapTotal", float("inf")),
        ):
            with self.subTest(snapshot=name):
                snapshot = valid_snapshot()
                snapshot["meminfo"][name] = value
                report = self.evaluate(preflight, snapshot)
                self.assertFalse(report["ok"])
                self.assertTrue(
                    any("finite" in error for error in report["errors"]),
                    report["errors"],
                )

        snapshot = valid_snapshot()
        snapshot["disk_free_bytes"] = float("inf")
        report = self.evaluate(preflight, snapshot)
        self.assertFalse(report["ok"])
        self.assertTrue(any("finite" in error for error in report["errors"]))

    def test_meminfo_parser_and_swap_calculation(self):
        preflight = self.preflight_module()
        meminfo = preflight.parse_meminfo(
            "MemTotal: 780079552 kB\n"
            "MemAvailable: 387296128 kB\n"
            "SwapTotal: 134217664 kB\n"
            "SwapFree: 130314944 kB\n"
        )
        self.assertEqual(meminfo["MemAvailable"], 387296128)
        self.assertEqual(preflight.swap_used_mib(meminfo), 3811.25)


if __name__ == "__main__":
    unittest.main()
