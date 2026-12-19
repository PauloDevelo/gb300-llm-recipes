import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes, *, verification: str = "sha256"):
    result = {
        "path": path,
        "size": len(data),
        "verification": verification,
    }
    if verification == "sha256":
        result["sha256"] = sha256(data)
    return result


class CheckpointTests(unittest.TestCase):
    def checkpoint_module(self):
        try:
            from shared.python import checkpoint
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"checkpoint verification is not implemented: {exc}")
        return checkpoint

    def test_accepts_verified_sha256_entries(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            (root / "b.bin").write_bytes(b"defg")
            manifest = {
                "entries": [entry("a.txt", b"abc"), entry("b.bin", b"defg")]
            }
            report = checkpoint.verify_checkpoint(root, manifest)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["file_count"], 2)
            self.assertEqual(report["extras"], [])
            self.assertEqual(
                [item["status"] for item in report["results"]],
                ["OK_SHA256", "OK_SHA256"],
            )

    def test_same_size_substitution_and_missing_files_and_extras_fail(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"xyz")
            (root / "extra.txt").write_bytes(b"extra")
            manifest = {
                "entries": [entry("a.txt", b"abc"), entry("missing.bin", b"x")]
            }
            report = checkpoint.verify_checkpoint(root, manifest)
            self.assertFalse(report["ok"])
            statuses = {item["path"]: item["status"] for item in report["results"]}
            self.assertEqual(statuses["a.txt"], "SHA_MISMATCH")
            self.assertEqual(statuses["missing.bin"], "MISSING")
            self.assertEqual(report["extras"], ["extra.txt"])

    def test_size_mismatch_fails_before_hashing(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abcd")
            manifest = {"entries": [entry("a.txt", b"abc")]}
            report = checkpoint.verify_checkpoint(root, manifest)
            self.assertFalse(report["ok"])
            self.assertEqual(report["results"][0]["status"], "SIZE_MISMATCH")

    def test_size_only_entry_is_rejected(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            manifest = {
                "entries": [entry("a.txt", b"abc", verification="size")]
            }
            with self.assertRaisesRegex(checkpoint.CheckpointError, "SHA256"):
                checkpoint.verify_checkpoint(root, manifest)

    def test_rejects_duplicate_manifest_paths(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            item = entry("a.txt", b"abc")
            with self.assertRaisesRegex(checkpoint.CheckpointError, "duplicate"):
                checkpoint.verify_checkpoint(root, {"entries": [item, item]})

    def test_rejects_parent_traversal_without_reading_the_file(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "checkpoint"
            root.mkdir()
            manifest = {"entries": [entry("../outside.txt", b"x")]}
            report = checkpoint.verify_checkpoint(root, manifest)
            self.assertFalse(report["ok"])
            self.assertEqual(report["results"][0]["status"], "UNSAFE_PATH")

    def test_cache_files_are_reported_as_extras(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            (root / ".cache").mkdir()
            (root / ".cache" / "hidden").write_bytes(b"hidden")
            report = checkpoint.verify_checkpoint(
                root,
                {"entries": [entry("a.txt", b"abc")]},
            )
            self.assertFalse(report["ok"])
            self.assertEqual(report["extras"], [".cache/hidden"])

    def test_empty_manifest_is_rejected(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(checkpoint.CheckpointError, "empty"):
                checkpoint.verify_checkpoint(
                    Path(tmp),
                    {"file_count": 0, "entries": []},
                )

    def test_file_count_must_match_entries(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            with self.assertRaisesRegex(checkpoint.CheckpointError, "file_count"):
                checkpoint.verify_checkpoint(
                    root,
                    {
                        "file_count": 2,
                        "entries": [entry("a.txt", b"abc")],
                    },
                )

    def test_destination_validation_rejects_symlink_components(self):
        checkpoint = self.checkpoint_module()
        self.assertTrue(
            hasattr(checkpoint, "validate_checkpoint_destination"),
            "pre-transfer destination validation is missing",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            link = root / "link"
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            with self.assertRaisesRegex(checkpoint.CheckpointError, "symlink"):
                checkpoint.validate_checkpoint_destination(
                    link,
                    {"file_count": 1, "entries": [entry("a.txt", b"abc")]},
                )

    def test_symlinks_are_rejected(self):
        checkpoint = self.checkpoint_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"abc")
            try:
                (root / "link").symlink_to("a.txt")
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            report = checkpoint.verify_checkpoint(
                root,
                {"entries": [entry("a.txt", b"abc")]},
            )
            self.assertFalse(report["ok"])
            self.assertIn("link", report["symlinks"])


if __name__ == "__main__":
    unittest.main()
