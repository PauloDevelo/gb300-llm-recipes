import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "verify_checkpoint.py"
MODEL = "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
REVISION = "ad015955e04c32b54ed38f74f515667fb73bdd0e"


class VerifyCheckpointCliTests(unittest.TestCase):
    def make_case(
        self,
        root: Path,
        content: bytes = b"abc",
        revision: str = REVISION,
        file_count: int = 61,
    ):
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        entries = []
        for index in range(file_count):
            name = "a.txt" if index == 0 else f"file-{index:02d}.txt"
            (checkpoint / name).write_bytes(content)
            entries.append(
                {
                    "path": name,
                    "size": 3,
                    "sha256": hashlib.sha256(b"abc").hexdigest(),
                    "verification": "sha256",
                }
            )
        manifest = root / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "revision": revision,
                    "file_count": file_count,
                    "entries": entries,
                }
            ),
            encoding="utf-8",
        )
        return checkpoint, manifest

    def run_cli(self, checkpoint: Path, manifest: Path, out: Path):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--checkpoint-root",
                str(checkpoint),
                "--manifest",
                str(manifest),
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_verifies_checkpoint_and_writes_sanitized_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, manifest = self.make_case(root)
            out = root / "report.json"
            result = self.run_cli(checkpoint, manifest, out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("RESULT ok=True files=61 extras=0", result.stdout)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["ok"])
            self.assertNotIn("root", report)
            self.assertNotIn(str(checkpoint), out.read_text(encoding="utf-8"))

    def test_returns_failure_for_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, manifest = self.make_case(root, content=b"xyz")
            result = self.run_cli(checkpoint, manifest, root / "report.json")
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["status"], "SHA_MISMATCH")

    def test_recipe_file_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, manifest = self.make_case(root, file_count=1)
            result = self.run_cli(checkpoint, manifest, root / "report.json")
            self.assertEqual(result.returncode, 2)
            self.assertIn("recipe", result.stderr)

    def test_sensitive_extra_paths_are_redacted_from_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, manifest = self.make_case(root)
            token = "gh" + "p_" + "secretPath123"
            (checkpoint / f"{token}.txt").write_bytes(b"extra")
            out = root / "report.json"
            result = self.run_cli(checkpoint, manifest, out)
            self.assertEqual(result.returncode, 1)
            self.assertNotIn(token, result.stdout)
            self.assertNotIn(token, result.stderr)
            self.assertNotIn(token, out.read_text(encoding="utf-8"))

    def test_rejects_manifest_revision_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, manifest = self.make_case(root, revision="0" * 40)
            result = self.run_cli(checkpoint, manifest, root / "report.json")
            self.assertEqual(result.returncode, 2)
            self.assertIn("revision mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
