import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "recipes" / "mistral-5-flash-flare" / "scripts" / "preflight.py"


def load_module():
    spec = importlib.util.spec_from_file_location("flare_preflight", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_gpu_uuid() -> str:
    return "GPU-" + "12345678" + "-1234-" + "5678-" + "1234-" + "1234567890ab"


class PreflightTests(unittest.TestCase):
    def test_script_is_lf_and_help_works(self):
        self.assertTrue(SCRIPT.is_file())
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        content = SCRIPT.read_text(encoding="utf-8")
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-d1a4725b"):
            self.assertNotIn(marker, content)

    def test_select_flare_gpu_requires_ats_gb300_memory_and_uuid(self):
        module = load_module()
        uuid_value = fake_gpu_uuid()
        gpu = {
            "name": "NVIDIA GB300",
            "uuid": uuid_value,
            "memory.total": 256703.0,
            "addressing_mode": "ATS",
        }
        self.assertIs(module.select_flare_gpu([gpu], uuid_value), gpu)
        for field, value in (
            ("name", "NVIDIA RTX PRO 2000"),
            ("uuid", "GPU-" + "00000000" + "-0000-" + "0000-" + "0000-" + "000000000000"),
            ("memory.total", 16000.0),
            ("addressing_mode", "PCIe"),
        ):
            with self.subTest(field=field):
                bad = dict(gpu)
                bad[field] = value
                with self.assertRaises(module.PreflightError):
                    module.select_flare_gpu([bad], uuid_value)
        with self.assertRaises(module.PreflightError):
            module.select_flare_gpu([gpu], "not-a-uuid")

    def test_manifest_size_schema_is_checked(self):
        module = load_module()
        manifest = {
            "schema_version": 1,
            "file_count": 2,
            "package_bytes": 8,
            "files": [
                {"path": "a", "size": 3, "sha256": "a" * 64},
                {"path": "b", "size": 5, "sha256": "b" * 64},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            loaded = module.manifest_package_bytes(path, 2)
            self.assertEqual(loaded["package_bytes"], 8)
            for mutate in (
                lambda data: data.update(file_count=1),
                lambda data: data.update(package_bytes=9),
                lambda data: data["files"][0].update(size=0),
            ):
                bad = json.loads(json.dumps(manifest))
                mutate(bad)
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(module.PreflightError):
                    module.manifest_package_bytes(path, 2)
            with self.assertRaises(module.PreflightError):
                module.manifest_package_bytes(path, 3)

    def test_page_size_is_positive(self):
        module = load_module()
        self.assertGreater(module._page_size(), 0)


if __name__ == "__main__":
    unittest.main()
