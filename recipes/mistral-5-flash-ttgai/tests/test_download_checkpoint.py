import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
REVISION = "ad015955e04c32b54ed38f74f515667fb73bdd0e"


class DownloadCheckpointTests(unittest.TestCase):
    def module(self):
        path = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "download_checkpoint.py"
        self.assertTrue(path.is_file(), "checkpoint downloader is missing")
        spec = importlib.util.spec_from_file_location("download_checkpoint", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def manifest(self):
        return {
            "model": MODEL,
            "revision": REVISION,
            "file_count": 1,
            "entries": [
                {
                    "path": "a.txt",
                    "size": 3,
                    "sha256": hashlib.sha256(b"abc").hexdigest(),
                    "verification": "sha256",
                }
            ],
        }

    def runner(self, calls, planned=1, actual=None):
        def run(command, **kwargs):
            calls.append(command)
            if "--dry-run" in command:
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout=f"Fetching {planned} files\n",
                    stderr="",
                )
            if actual:
                actual(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        return run

    def test_dry_run_checks_planned_count_without_creating_directory(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "model"
            calls = []
            report = module.download_checkpoint(
                model=MODEL,
                revision=REVISION,
                local_dir=local,
                manifest=self.manifest(), expected_file_count=1,
                dry_run=True,
                runner=self.runner(calls),
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["planned_files"], 1)
            self.assertFalse(report["downloaded"])
            self.assertFalse(local.exists())
            self.assertEqual(len(calls), 1)
            self.assertIn("--dry-run", calls[0])
            self.assertIn(REVISION, calls[0])

    def test_count_mismatch_stops_before_download(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            with self.assertRaises(module.CheckpointError):
                module.download_checkpoint(
                    model=MODEL,
                    revision=REVISION,
                    local_dir=Path(tmp) / "model",
                    manifest=self.manifest(), expected_file_count=1,
                    runner=self.runner(calls, planned=2),
                )
            self.assertEqual(len(calls), 1)

    def test_empty_manifest_stops_before_runner(self):
        module = self.module()
        manifest = self.manifest()
        manifest["file_count"] = 0
        manifest["entries"] = []
        calls = []
        with self.assertRaises(module.CheckpointError):
            module.download_checkpoint(
                model=MODEL,
                revision=REVISION,
                local_dir=Path("unused"),
                manifest=manifest,
                expected_file_count=1,
                dry_run=True,
                runner=self.runner(calls),
            )
        self.assertEqual(calls, [])

    def test_recipe_count_mismatch_stops_before_runner(self):
        module = self.module()
        calls = []
        with self.assertRaisesRegex(module.CheckpointError, "recipe"):
            module.download_checkpoint(
                model=MODEL,
                revision=REVISION,
                local_dir=Path("unused"),
                manifest=self.manifest(),
                expected_file_count=2,
                dry_run=True,
                runner=self.runner(calls),
            )
        self.assertEqual(calls, [])

    def test_conflicting_dry_run_counts_are_rejected(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(
                    command,
                    0,
                    stdout="Fetching 1 files\nFetching 2 files\n",
                    stderr="",
                )

            with self.assertRaisesRegex(module.CheckpointError, "count"):
                module.download_checkpoint(
                    model=MODEL,
                    revision=REVISION,
                    local_dir=Path(tmp) / "model",
                    manifest=self.manifest(),
                    expected_file_count=1,
                    dry_run=True,
                    runner=runner,
                )
            self.assertEqual(len(calls), 1)

    def test_symlink_destination_stops_before_runner(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            local = root / "link"
            try:
                local.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            calls = []
            with self.assertRaisesRegex(module.CheckpointError, "symlink"):
                module.download_checkpoint(
                    model=MODEL,
                    revision=REVISION,
                    local_dir=local,
                    manifest=self.manifest(),
                    expected_file_count=1,
                    dry_run=True,
                    runner=self.runner(calls),
                )
            self.assertEqual(calls, [])

    def test_download_then_verifies_checkpoint(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "model"
            calls = []

            def actual(command):
                local.mkdir(parents=True, exist_ok=True)
                (local / "a.txt").write_bytes(b"abc")

            report = module.download_checkpoint(
                model=MODEL,
                revision=REVISION,
                local_dir=local,
                manifest=self.manifest(), expected_file_count=1,
                runner=self.runner(calls, actual=actual),
            )
            self.assertTrue(report["ok"], report)
            self.assertTrue(report["downloaded"])
            self.assertTrue(report["verification"]["ok"])
            self.assertEqual(len(calls), 2)
            self.assertNotIn("--dry-run", calls[1])

    def test_hf_metadata_is_kept_outside_checkpoint_root(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "model"
            calls = []
            environments = []

            def runner(command, **kwargs):
                calls.append(command)
                environments.append(kwargs.get("env", {}))
                if "--dry-run" in command:
                    return subprocess.CompletedProcess(
                        command, 0, stdout="Fetching 1 files\n", stderr=""
                    )
                local.mkdir(parents=True, exist_ok=True)
                (local / "a.txt").write_bytes(b"abc")
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            report = module.download_checkpoint(
                model=MODEL,
                revision=REVISION,
                local_dir=local,
                manifest=self.manifest(), expected_file_count=1,
                runner=runner,
            )
            self.assertTrue(report["ok"], report)
            hf_home = Path(environments[0]["HF_HOME"])
            self.assertFalse(hf_home.is_relative_to(local))
            self.assertEqual(hf_home.parent, local.parent)
            self.assertEqual(environments[1]["HF_HOME"], str(hf_home))

    def test_subprocess_timeouts_are_sanitized(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "private-model"

            def runner(command, **kwargs):
                raise subprocess.TimeoutExpired(cmd=command, timeout=20)

            try:
                module.download_checkpoint(
                    model=MODEL,
                    revision=REVISION,
                    local_dir=local,
                    manifest=self.manifest(), expected_file_count=1,
                    dry_run=True,
                    runner=runner,
                )
            except Exception as exc:
                caught = exc
            else:
                caught = None
            self.assertIsInstance(caught, module.CheckpointError)
            self.assertNotIn("private-model", str(caught))
            self.assertNotIn("cmd=", str(caught))

    def test_revision_mismatch_stops_before_runner(self):
        module = self.module()
        calls = []
        with self.assertRaises(module.CheckpointError):
            module.download_checkpoint(
                model=MODEL,
                revision="0" * 40,
                local_dir=Path("unused"),
                manifest=self.manifest(), expected_file_count=1,
                runner=self.runner(calls),
            )
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
