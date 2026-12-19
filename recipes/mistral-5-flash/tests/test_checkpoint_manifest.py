import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = (
    ROOT / "recipes" / "mistral-5-flash" / "evidence" / "checkpoint-manifest.json"
)


class CheckpointManifestTests(unittest.TestCase):
    def manifest(self):
        self.assertTrue(MANIFEST_PATH.is_file(), "checkpoint manifest is missing")
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_manifest_is_complete_and_pinned(self):
        data = self.manifest()
        self.assertEqual(data["model"], "mistralai/NemoChonk-Flash-422B-A24B-Preview")
        self.assertEqual(data["revision"], "418b84aa0a1f4c912fe220f544f515a44b259389")
        self.assertEqual(data["file_count"], 19)
        self.assertEqual(len(data["entries"]), 19)
        self.assertEqual(len({entry["path"] for entry in data["entries"]}), 19)
        self.assertTrue(data["ok"])
        self.assertEqual(data["extras"], [])
        self.assertIn("418b84aa0a1f4c912fe220f544f515a44b259389", data["source"])

    def test_manifest_preserves_verified_sizes_and_hashes(self):
        data = self.manifest()
        entries = {entry["path"]: entry for entry in data["entries"]}
        first = entries["consolidated-00001-of-00013.safetensors"]
        self.assertEqual(first["size"], 19994874132)
        self.assertEqual(
            first["sha256"],
            "fa8c9c0a6b449f620124dd01286dab9bac6fa60cfb39b351e529c3bb2686db84",
        )
        self.assertEqual(first["verification"], "sha256")
        last = entries["consolidated-00013-of-00013.safetensors"]
        self.assertEqual(last["size"], 18300255634)
        self.assertEqual(
            last["sha256"],
            "97b9152b6ad1a3af80d43fbc2bc3923c4afa15f07c0d80a2ba64942b3b213f37",
        )
        self.assertEqual(
            entries["tekken.json"]["sha256"],
            "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
        )
        self.assertEqual(entries["README.md"]["size"], 14439)
        self.assertEqual(entries["README.md"]["verification"], "sha256")
        self.assertEqual(
            entries["README.md"]["sha256"],
            "5745a152f931c893a3dda35965735bc5e6607e0cfa89f5dc273c4dff045c6025",
        )

    def test_every_entry_requires_sha256(self):
        data = self.manifest()
        for entry in data["entries"]:
            self.assertEqual(entry["verification"], "sha256", entry["path"])
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")

    def test_manifest_has_no_local_or_private_paths(self):
        data = self.manifest()
        serialized = json.dumps(data)
        self.assertNotIn("root", data)
        for marker in ("/mnt/", "/home/", "10.0.", "GPU-", "C:\\"):
            self.assertNotIn(marker, serialized)
        for entry in data["entries"]:
            self.assertFalse(entry["path"].startswith("/"))
            self.assertNotIn("..", Path(entry["path"]).parts)


if __name__ == "__main__":
    unittest.main()
