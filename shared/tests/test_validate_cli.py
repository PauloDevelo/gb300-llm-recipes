import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.test_recipe_schema import valid_recipe

SCRIPT = ROOT / "shared" / "scripts" / "validate_recipes.py"


class ValidateRecipesCliTests(unittest.TestCase):
    def run_cli(self, root: Path, recipe: str | None = None, cwd: Path | None = None):
        command = [sys.executable, str(SCRIPT), "--root", str(root)]
        if recipe is not None:
            command.extend(["--recipe", recipe])
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            cwd=cwd,
        )

    def make_repository(self, root: Path):
        shutil.copy(ROOT / "recipe.schema.json", root / "recipe.schema.json")
        data = valid_recipe()
        recipe_dir = root / "recipes" / "alpha-directory"
        for relative in data["files"].values():
            path = recipe_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n", encoding="utf-8")
        payload = b'{"ok":true}\n'
        evidence = recipe_dir / "evidence" / "result.json"
        evidence.write_bytes(payload)
        data["evidence"] = [
            {
                "path": "evidence/result.json",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "description": "Sanitized test evidence",
            }
        ]
        recipe = recipe_dir / "recipe.yaml"
        recipe.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        return recipe_dir, evidence

    def test_validates_selected_recipe(self):
        result = self.run_cli(ROOT, "mistral-5-flash")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK mistral-5-flash", result.stdout)

    def test_rejects_unknown_recipe(self):
        result = self.run_cli(ROOT, "does-not-exist")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not found", result.stderr)

    def test_reports_schema_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe = root / "recipes" / "bad" / "recipe.yaml"
            recipe.parent.mkdir(parents=True)
            recipe.write_text("id: bad\n", encoding="utf-8")
            shutil.copy(ROOT / "recipe.schema.json", root / "recipe.schema.json")

            result = self.run_cli(root)

            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("bad", result.stderr)
            self.assertIn("required", result.stderr)

    def test_repository_validation_uses_recipe_relative_files_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe_dir, evidence = self.make_repository(root)
            valid = self.run_cli(root, cwd=recipe_dir / "scripts")
            self.assertEqual(valid.returncode, 0, valid.stderr)

            evidence.write_text('{"ok":false}\n', encoding="utf-8")
            mismatch = self.run_cli(root, cwd=recipe_dir / "scripts")
            self.assertEqual(mismatch.returncode, 1, mismatch.stderr)
            self.assertIn("evidence.0.sha256", mismatch.stderr)

    def test_repository_validation_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipe_dir, _ = self.make_repository(root)
            (recipe_dir / "scripts" / "start.sh").unlink()
            result = self.run_cli(root)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("files.start", result.stderr)

    def test_repository_validation_rejects_missing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, evidence = self.make_repository(root)
            evidence.unlink()
            result = self.run_cli(root)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("evidence.0.path", result.stderr)


if __name__ == "__main__":
    unittest.main()
