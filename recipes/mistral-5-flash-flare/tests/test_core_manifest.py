import json
import re
import sys
import unittest
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe

RECIPE = ROOT / "recipes" / "mistral-5-flash-flare"
MANIFEST = RECIPE / "evidence" / "core-manifest.json"


class CoreManifestTests(unittest.TestCase):
    def manifest(self):
        self.assertTrue(MANIFEST.is_file(), "core manifest is missing")
        return json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_manifest_identity_and_counts_match_recipe(self):
        data = self.manifest()
        recipe = load_recipe(RECIPE / "recipe.yaml").data
        self.assertEqual(data["schema_version"], 1)
        self.assertEqual(data["kind"], "flare-core")
        self.assertEqual(data["repository"], recipe["model"]["id"])
        self.assertEqual(data["revision"], recipe["model"]["revision"])
        self.assertEqual(data["file_count"], recipe["model"]["files"])
        self.assertEqual(len(data["files"]), recipe["model"]["files"])
        self.assertEqual(
            data["core_id"],
            "74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d",
        )
        self.assertEqual(data["publisher_namespace"], "local-inference-lab")
        self.assertEqual(
            data["publisher_fingerprint"],
            "937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1",
        )
        self.assertEqual(
            data["core_rel"],
            "models/NemoChonk-Flash-422B-A24B-Preview/gb300-tp1-202612220757/model.safetensors",
        )

    def test_file_entries_are_unique_hashed_and_sum_to_package_bytes(self):
        data = self.manifest()
        files = data["files"]
        names = [entry["path"] for entry in files]
        self.assertEqual(len(names), len(set(names)))
        total = 0
        for entry in files:
            self.assertIsInstance(entry["size"], int)
            self.assertGreater(entry["size"], 0)
            self.assertIsInstance(entry["sha256"], str)
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            path = PurePosixPath(entry["path"])
            self.assertFalse(path.is_absolute())
            self.assertNotIn("..", path.parts)
            total += entry["size"]
        self.assertEqual(total, data["package_bytes"])
        self.assertEqual(data["package_bytes"], 236443388711)
        self.assertIn("model.safetensors", names)
        self.assertIn("publisher.json", names)
        self.assertIn("weights/misc.safetensors", names)
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) for entry in files))


if __name__ == "__main__":
    unittest.main()
