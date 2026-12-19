import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def valid_recipe():
    return {
        "schema_version": 1,
        "id": "alpha",
        "title": "Alpha recipe",
        "status": "experimental",
        "model": {
            "id": "example/alpha",
            "revision": "a" * 40,
            "license": "Apache-2.0",
            "files": 1,
        },
        "engine": {
            "type": "vllm",
            "repository": "example/engine",
            "commit": "b" * 40,
            "image": "alpha:latest",
            "base_image_digest": "sha256:" + "0" * 64,
        },
        "hardware": {
            "platform": "dgx-station-gb300",
            "coherency_profiles": [
                {
                    "id": "pre-r610-full-coherent",
                    "driver": "595.99.02",
                    "parameter": "",
                    "status": "tested",
                }
            ],
        },
        "launch": {
            "defaults": {"max_model_len": 1048576},
            "required_flags": ["max_model_len"],
        },
        "files": {
            "dockerfile": "Dockerfile",
            "start": "scripts/start.sh",
            "stop": "scripts/stop.sh",
            "rollback": "scripts/rollback.sh",
            "checkpoint_manifest": "evidence/checkpoint.json",
            "verify_checkpoint": "scripts/verify_checkpoint.py",
            "download_checkpoint": "scripts/download_checkpoint.py",
            "build": "scripts/build.sh",
            "preflight": "scripts/preflight.py",
            "smoke": "scripts/smoke.py",
            "needle": "scripts/needle.py",
            "benchmark": "scripts/benchmark.py",
            "monitor": "scripts/boot_monitor.py",
        },
        "validation": {
            "kv_tokens": {"target": 2500000, "rollback_below": 1500000}
        },
    }


class RecipeSchemaTests(unittest.TestCase):
    def schema_module(self):
        try:
            from shared.python import schema
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"recipe schema support is not implemented: {exc}")
        return schema

    def schema(self):
        module = self.schema_module()
        return module.load_schema(ROOT / "recipe.schema.json")

    def test_accepts_valid_recipe(self):
        module = self.schema_module()
        errors = module.validate_recipe(valid_recipe(), self.schema())
        self.assertEqual(errors, [])

    def test_rejects_unknown_coherency_profile(self):
        module = self.schema_module()
        recipe = valid_recipe()
        recipe["hardware"]["coherency_profiles"][0]["id"] = "mystery"
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("coherency_profiles" in error for error in errors), errors)

    def test_rejects_missing_model_revision(self):
        module = self.schema_module()
        recipe = valid_recipe()
        del recipe["model"]["revision"]
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("revision" in error for error in errors), errors)

    def test_rejects_kv_target_not_above_rollback_floor(self):
        module = self.schema_module()
        recipe = valid_recipe()
        recipe["validation"]["kv_tokens"]["target"] = 1500000
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("greater than" in error for error in errors), errors)

    def test_requires_model_count_image_and_checkpoint_scripts(self):
        module = self.schema_module()
        for path in (
            ("model", "files"),
            ("engine", "base_image_digest"),
            ("engine", "image"),
            ("files", "download_checkpoint"),
            ("files", "verify_checkpoint"),
        ):
            with self.subTest(path=path):
                recipe = valid_recipe()
                del recipe[path[0]][path[1]]
                errors = module.validate_recipe(recipe, self.schema())
                self.assertTrue(errors, path)

    def test_rejects_duplicate_coherency_profile_ids(self):
        module = self.schema_module()
        recipe = valid_recipe()
        profiles = recipe["hardware"]["coherency_profiles"]
        profiles.append(dict(profiles[0]))
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("duplicate" in error for error in errors), errors)

    def test_rejects_inconsistent_known_coherency_profiles(self):
        module = self.schema_module()
        recipe = valid_recipe()
        recipe["hardware"]["coherency_profiles"].append(
            {
                "id": "cdmm",
                "driver": ">=610",
                "parameter": "",
                "status": "unvalidated",
            }
        )
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("cdmm" in error for error in errors), errors)

    def test_rejects_parent_traversal_in_recipe_files(self):
        module = self.schema_module()
        recipe = valid_recipe()
        recipe["files"]["start"] = "../outside.sh"
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("relative" in error for error in errors), errors)

    def test_rejects_parent_traversal_in_evidence_paths(self):
        module = self.schema_module()
        recipe = valid_recipe()
        recipe["evidence"] = [
            {
                "path": "../outside.log",
                "sha256": "a" * 64,
                "description": "unsafe evidence path",
            }
        ]
        errors = module.validate_recipe(recipe, self.schema())
        self.assertTrue(any("relative" in error for error in errors), errors)


if __name__ == "__main__":
    unittest.main()
