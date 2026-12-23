import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.script_fixtures import run_bash

RECIPE = ROOT / "recipes" / "mistral-5-flash-flare"
SCRIPT = RECIPE / "scripts" / "download_checkpoint.py"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class DownloadCheckpointTests(unittest.TestCase):
    def test_script_is_lf_and_help_works(self):
        self.assertTrue(SCRIPT.is_file(), "download script is missing")
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        source = SCRIPT.read_text(encoding="utf-8")
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-"):
            self.assertNotIn(marker, source)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def load_module(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("flare_download_checkpoint", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def manifest(self):
        return {
            "schema_version": 1,
            "files": [
                {"path": "a.json", "size": 3, "sha256": "a" * 64},
                {"path": "weights/b.safetensors", "size": 5, "sha256": "b" * 64},
            ],
        }

    def api_payload(self):
        return {
            "sha": "c" * 40,
            "siblings": [
                {"rfilename": "a.json", "size": 3},
                {"rfilename": "weights/b.safetensors", "size": 5, "lfs": {"sha256": "b" * 64}},
            ],
        }

    def test_valid_plan_matches_downloaded_revision(self):
        module = self.load_module()
        plan = module.build_plan(
            self.manifest(),
            repository="org/model",
            revision="c" * 40,
            opener=lambda url, timeout: FakeResponse(self.api_payload()),
        )
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["planned_files"], 2)
        self.assertEqual(plan["package_bytes"], 8)

    def test_plan_rejects_count_size_sha_and_revision_mismatch(self):
        module = self.load_module()
        cases = []
        payload = self.api_payload()
        payload["siblings"].append({"rfilename": "extra", "size": 1})
        cases.append(("count", payload))
        payload = self.api_payload()
        payload["siblings"][1]["size"] = 6
        cases.append(("size", payload))
        payload = self.api_payload()
        payload["siblings"][1]["lfs"]["sha256"] = "d" * 64
        cases.append(("sha", payload))
        payload = self.api_payload()
        payload["sha"] = "d" * 40
        cases.append(("revision", payload))
        for label, payload in cases:
            with self.subTest(label=label):
                with self.assertRaises(module.DownloadError):
                    module.build_plan(
                        self.manifest(),
                        repository="org/model",
                        revision="c" * 40,
                        opener=lambda url, timeout, payload=payload: FakeResponse(payload),
                    )

    def test_plan_only_cli_has_help(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--plan-only", result.stdout)


if __name__ == "__main__":
    unittest.main()
