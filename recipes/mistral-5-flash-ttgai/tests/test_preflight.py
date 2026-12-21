import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.test_preflight import valid_snapshot


class PreflightCliTests(unittest.TestCase):
    def preflight_module(self):
        path = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "preflight.py"
        self.assertTrue(path.is_file(), "preflight CLI is missing")
        spec = importlib.util.spec_from_file_location("mistral_preflight", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def run_main(self, module, snapshot, *args, include_uuid=True):
        stdout = io.StringIO()
        stderr = io.StringIO()
        uuid_args = (
            ["--gpu-uuid", snapshot["gpus"][0]["uuid"]]
            if include_uuid
            else []
        )
        with (
            mock.patch.object(module, "collect_snapshot", return_value=snapshot),
            mock.patch.object(module, "checkpoint_size", return_value=240 * 2**30),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            result = module.main(["--checkpoint-root", "/unused", *uuid_args, *args])
        return result, stdout.getvalue(), stderr.getvalue()

    def test_baseline_passes_and_report_excludes_uuid(self):
        module = self.preflight_module()
        snapshot = valid_snapshot()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preflight.json"
            result, _, stderr = self.run_main(module, snapshot, "--json-out", str(out))
            self.assertEqual(result, 0, stderr)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertNotIn(snapshot["gpus"][0]["uuid"], out.read_text(encoding="utf-8"))

    def test_unvalidated_cdmm_requires_explicit_approval(self):
        module = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["driver_version"] = "610.0.0"
        snapshot["coherency_parameter"] = "driver"
        result, _, stderr = self.run_main(module, snapshot)
        self.assertEqual(result, 1)
        self.assertIn("unvalidated", stderr)
        result, _, stderr = self.run_main(module, snapshot, "--allow-unvalidated")
        self.assertEqual(result, 0, stderr)

    def test_existing_container_requires_explicit_approval(self):
        module = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["container_exists"] = True
        result, _, stderr = self.run_main(module, snapshot)
        self.assertEqual(result, 1)
        self.assertIn("container", stderr)
        result, _, stderr = self.run_main(module, snapshot, "--allow-existing")
        self.assertEqual(result, 0, stderr)
    def test_uuid_is_required_even_with_one_candidate(self):
        module = self.preflight_module()
        result, _, stderr = self.run_main(
            module,
            valid_snapshot(),
            include_uuid=False,
        )
        self.assertEqual(result, 2)
        self.assertIn("GPU UUID", stderr)

    def test_subprocess_timeouts_are_sanitized(self):
        module = self.preflight_module()

        def runner(command, **kwargs):
            raise module.subprocess.TimeoutExpired(cmd=command, timeout=20)

        try:
            module.collect_snapshot(
                Path("/unused"),
                30006,
                "private-container",
                runner=runner,
            )
        except Exception as exc:
            caught = exc
        else:
            caught = None
        self.assertIsInstance(caught, module.PreflightError)
        self.assertNotIn("private-container", str(caught))
        self.assertNotIn("cmd=", str(caught))

    def test_page_size_uses_sysconf_with_fallback(self):
        module = self.preflight_module()
        with mock.patch.object(module.os, "sysconf", create=True, return_value=65536):
            self.assertEqual(module._page_size(), 65536)
        with mock.patch.object(module.os, "sysconf", create=True, side_effect=OSError):
            self.assertGreater(module._page_size(), 0)

    def test_selector_rejects_nonfinite_gpu_memory(self):
        module = self.preflight_module()
        snapshot = valid_snapshot()
        snapshot["gpus"][0]["memory.total"] = float("inf")
        with self.assertRaises(module.PreflightError):
            module.select_mistral_gpu(
                snapshot["gpus"], snapshot["gpus"][0]["uuid"]
            )

    def test_selector_validates_uuid_and_ats(self):
        module = self.preflight_module()
        snapshot = valid_snapshot()
        with self.assertRaises(module.PreflightError):
            module.select_mistral_gpu(snapshot["gpus"], None)
        with self.assertRaises(module.PreflightError):
            module.select_mistral_gpu(snapshot["gpus"], "not-a-uuid")
        second = dict(snapshot["gpus"][0])
        second["uuid"] = "GPU-" + "87654321-0000-4000-8000-000000000002"
        snapshot["gpus"].append(second)
        selected = module.select_mistral_gpu(snapshot["gpus"], second["uuid"])
        self.assertEqual(selected["uuid"], second["uuid"])
        snapshot["gpus"] = [dict(snapshot["gpus"][0], addressing_mode="HMM")]
        with self.assertRaises(module.PreflightError):
            module.select_mistral_gpu(snapshot["gpus"], snapshot["gpus"][0]["uuid"])


if __name__ == "__main__":
    unittest.main()
