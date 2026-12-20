import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = (
    ROOT / "recipes" / "mistral-5-flash-ttgai" / "evidence" / "checkpoint-manifest.json"
)


class CheckpointManifestTests(unittest.TestCase):
    def manifest(self):
        self.assertTrue(MANIFEST_PATH.is_file(), "checkpoint manifest is missing")
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_manifest_is_complete_and_pinned(self):
        data = self.manifest()
        self.assertEqual(
            data["model"], "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300"
        )
        self.assertEqual(data["revision"], "ad015955e04c32b54ed38f74f515667fb73bdd0e")
        self.assertEqual(data["file_count"], 61)
        self.assertEqual(len(data["entries"]), 61)
        self.assertEqual(len({entry["path"] for entry in data["entries"]}), 61)
        self.assertTrue(data["ok"])
        self.assertEqual(data["extras"], [])
        self.assertEqual(data["total_bytes"], 209970263740)
        self.assertEqual(data["upstream_manifest_total_bytes"], 209970253417)
        self.assertIn("ad015955e04c32b54ed38f74f515667fb73bdd0e", data["source"])

    def test_manifest_preserves_verified_sizes_and_hashes(self):
        data = self.manifest()
        entries = {entry["path"]: entry for entry in data["entries"]}
        pruned = entries["moe-L05.safetensors"]
        self.assertEqual(pruned["size"], 2139315240)
        self.assertEqual(
            pruned["sha256"],
            "f78dd37fc4bdaba85252862c23514605f23964b6c107846be7b5be48a6450421",
        )
        self.assertEqual(pruned["verification"], "sha256")
        untouched = entries["moe-L42.safetensors"]
        self.assertEqual(untouched["size"], 5989690232)
        self.assertEqual(
            untouched["sha256"],
            "9ac49e7bcddb4028f1013a7ecd08ccea48258c2d123c31b06121db71d82386f2",
        )
        params = entries["params.json"]
        self.assertEqual(params["size"], 5091)
        self.assertEqual(
            params["sha256"],
            "a9f8f33cae06158eb5fcc409463fca3b9c6345dfe3f9a4275f1501faa73a4295",
        )
        self.assertEqual(
            entries["manifest-sha256.json"]["sha256"],
            "6453f279f0c06471b5ffa478de1f8b6fee643ef836e18e950173bd7a4bb1da47",
        )
        self.assertEqual(
            entries[".gitattributes"]["sha256"],
            "a1533fad1fb49e1230aff61a60028ea63bc924b4cc4501447351b50b9c840683",
        )
        self.assertEqual(
            entries["README.md"]["sha256"],
            "7ae00dd5b21658af84af89fa7f44a03cd097a58d4cfbd30e953d0c9a968a56c2",
        )
        self.assertEqual(entries["README.md"]["size"], 16528)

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
