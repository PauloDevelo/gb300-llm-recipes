import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe
from shared.python.schema import load_schema, validate_recipe

RECIPE_PATH = ROOT / "recipes" / "mistral-5-flash-flare" / "recipe.yaml"


class FlareRecipeMetadataTests(unittest.TestCase):
    def recipe(self):
        self.assertTrue(RECIPE_PATH.is_file(), "Flare recipe metadata is missing")
        return load_recipe(RECIPE_PATH).data

    def test_recipe_is_schema_valid(self):
        data = self.recipe()
        schema = load_schema(ROOT / "recipe.schema.json")
        self.assertEqual(validate_recipe(data, schema), [])

    def test_model_and_engine_are_pinned(self):
        data = self.recipe()
        self.assertEqual(data["id"], "mistral-5-flash-flare")
        self.assertEqual(data["status"], "experimental")
        self.assertEqual(
            data["model"],
            {
                "id": "local-inference-lab/NemoChonk-Flash-422B-A24B-Preview",
                "revision": "041c8f11be97f3af4bd101c12e0ed23779aa766f",
                "license": "mistral-5-ecosystem-open-weight-license",
                "files": 66,
            },
        )
        engine = data["engine"]
        self.assertEqual(engine["type"], "flare")
        self.assertEqual(engine["repository"], "NVIDIA/hyperflare-inference")
        self.assertEqual(
            engine["commit"],
            "22853e7540442a10958619f8ce3394e18d464ea2",
        )
        self.assertEqual(engine["image"], "localhost/flare-runtime:git22853e75-arm64")
        self.assertEqual(
            engine["base_image_digest"],
            "sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5",
        )
        self.assertEqual(
            engine.get("local_image_digest"),
            "sha256:be9b4aad8220927574624da5e8a564ac4105cffcae31b349e914999fa4393a0f",
        )

    def test_launch_and_coherency_are_explicit(self):
        data = self.recipe()
        defaults = data["launch"]["defaults"]
        self.assertEqual(defaults["gpus"], 0)
        self.assertEqual(defaults["host"], "0.0.0.0")
        self.assertEqual(defaults["port"], 30006)
        self.assertEqual(defaults["served_model_name"], "mistral-5-flash")
        self.assertEqual(defaults["max_concurrency"], 64)
        self.assertEqual(defaults["mtp_draft_tokens"], 7)
        self.assertEqual(defaults["memory_limit"], "-2G")
        self.assertTrue(defaults["verify_weights"])
        self.assertIn("memory_limit", data["launch"]["required_flags"])
        profiles = {p["id"]: p for p in data["hardware"]["coherency_profiles"]}
        self.assertEqual(profiles["pre-r610-full-coherent"]["status"], "tested")
        self.assertEqual(profiles["pre-r610-full-coherent"]["driver"], "595.99.02")
        self.assertEqual(profiles["pre-r610-full-coherent"]["parameter"], "")
        self.assertEqual(profiles["cdmm"]["status"], "unvalidated")
        self.assertEqual(profiles["cdmm"]["parameter"], "driver")

    def test_engine_defaults_and_validation_targets(self):
        data = self.recipe()
        defaults = data["launch"]["engine_defaults"]
        self.assertEqual(defaults["context_length"], 1048576)
        self.assertEqual(defaults["kv_page_tokens"], 64)
        self.assertEqual(defaults["cache_budget_gib"], 28.13)
        self.assertEqual(defaults["device_kv_tokens"], 3070208)
        self.assertEqual(defaults["device_kv_pages"], 47972)
        self.assertEqual(defaults["shared_snapshot_slots"], 352)
        self.assertEqual(defaults["max_concurrency"], 64)
        self.assertEqual(defaults["mtp_draft_tokens"], 7)
        self.assertEqual(defaults["sampling"]["temperature"], 1.0)
        self.assertEqual(defaults["sampling"]["min_p"], 0.005)
        self.assertEqual(
            data["validation"]["kv_tokens"],
            {"target": 2500000, "rollback_below": 1500000},
        )
        self.assertEqual(
            data["validation"]["required_tests"],
            ["smoke", "needle", "benchmark"],
        )

    def test_referenced_files_exist(self):
        data = self.recipe()
        recipe_dir = RECIPE_PATH.parent
        for key, relative in data["files"].items():
            self.assertTrue((recipe_dir / relative).is_file(), f"missing {key}: {relative}")

    def test_agent_guide_and_readme_preserve_pins(self):
        recipe_dir = RECIPE_PATH.parent
        agents = (recipe_dir / "AGENTS.md").read_text(encoding="utf-8")
        readme = (recipe_dir / "README.md").read_text(encoding="utf-8")
        for marker in (
            "041c8f11be97f3af4bd101c12e0ed23779aa766f",
            "22853e7540442a10958619f8ce3394e18d464ea2",
            "74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d",
            "937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1",
            "278bf9468d834b2e1e40c4534d56559966231bf1",
            "d525620a0e1431da32127a5234654ffce2279a620d763d7a57545e59f0d9d3d9",
            "41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad",
            "local-development",
            "PR #540",
        ):
            self.assertIn(marker, agents)
            self.assertIn(marker, readme)
        self.assertIn("1,048,576", readme)
        self.assertIn("experimental", readme)
        self.assertIn("not an official", readme.lower())
        self.assertIn("not an official", agents.lower())


if __name__ == "__main__":
    unittest.main()
