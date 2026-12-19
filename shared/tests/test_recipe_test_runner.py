import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "shared" / "scripts" / "run_recipe_tests.py"


class RecipeTestRunnerTests(unittest.TestCase):
    def write_recipe(
        self,
        root: Path,
        directory: str,
        recipe_id: str,
        test_name: str | None,
        passing: bool = True,
    ) -> None:
        recipe_dir = root / "recipes" / directory
        recipe_dir.mkdir(parents=True)
        (recipe_dir / "recipe.yaml").write_text(
            f"id: {recipe_id}\n", encoding="utf-8"
        )
        if test_name is None:
            return
        tests = recipe_dir / "tests"
        tests.mkdir()
        (tests / "test_recipe.py").write_text(
            "import unittest\n\n"
            "class RecipeTests(unittest.TestCase):\n"
            f"    def {test_name}(self):\n"
            f"        self.assertTrue({passing})\n",
            encoding="utf-8",
        )

    def run_runner(self, root: Path):
        self.assertTrue(SCRIPT.is_file(), "recipe test runner is missing")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(root)],
            capture_output=True,
            text=True,
            check=False,
            cwd=root,
        )

    def test_runner_executes_all_recipes_and_propagates_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "alpha-dir", "alpha", "test_alpha", passing=False)
            self.write_recipe(root, "beta-dir", "beta", "test_beta", passing=True)
            result = self.run_runner(root)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 1, output)
            self.assertIn("test_alpha", output)
            self.assertIn("test_beta", output)

    def test_runner_accepts_multiple_passing_recipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "alpha-dir", "alpha", "test_alpha")
            self.write_recipe(root, "beta-dir", "beta", "test_beta")
            result = self.run_runner(root)
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, output)
            self.assertIn("test_alpha", output)
            self.assertIn("test_beta", output)

    def test_runner_rejects_recipe_without_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "alpha-dir", "alpha", None)
            result = self.run_runner(root)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("tests", result.stderr)


if __name__ == "__main__":
    unittest.main()
