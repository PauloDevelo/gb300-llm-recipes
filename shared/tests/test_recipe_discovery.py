import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class RecipeDiscoveryTests(unittest.TestCase):
    def recipes_module(self):
        try:
            from shared.python import recipes
        except ModuleNotFoundError as exc:
            self.fail(f"recipe discovery is not implemented: {exc}")
        return recipes

    def write_recipe(self, root: Path, directory: str, recipe_id: str) -> None:
        path = root / "recipes" / directory / "recipe.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"id: {recipe_id}\n", encoding="utf-8")

    def test_discovers_multiple_recipes_in_id_order(self):
        recipes = self.recipes_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "zeta-dir", "beta")
            self.write_recipe(root, "alpha-dir", "alpha")

            found = recipes.discover_recipes(root)

            self.assertEqual([recipe.id for recipe in found], ["alpha", "beta"])
            self.assertEqual(
                [recipe.path.parent.name for recipe in found],
                ["alpha-dir", "zeta-dir"],
            )

    def test_rejects_missing_misnamed_and_ambiguous_manifests(self):
        recipes = self.recipes_module()
        for filename in (None, "recipe.yml"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.write_recipe(root, "valid", "alpha")
                broken = root / "recipes" / "broken"
                broken.mkdir()
                if filename is not None:
                    (broken / filename).write_text("id: broken\n", encoding="utf-8")
                with self.assertRaisesRegex(recipes.RecipeError, "recipe.yaml"):
                    recipes.discover_recipes(root)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "valid", "alpha")
            broken = root / "recipes" / "broken"
            broken.mkdir()
            (broken / "recipe.yaml").write_text("id: broken\n", encoding="utf-8")
            (broken / "recipe.yml").write_text("id: broken\n", encoding="utf-8")
            with self.assertRaisesRegex(recipes.RecipeError, "recipe.yaml"):
                recipes.discover_recipes(root)

    def test_rejects_symlinked_recipe_directory(self):
        recipes = self.recipes_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "actual", "alpha")
            try:
                (root / "recipes" / "linked").symlink_to(
                    root / "recipes" / "actual",
                    target_is_directory=True,
                )
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            with self.assertRaisesRegex(recipes.RecipeError, "symlink"):
                recipes.discover_recipes(root)

    def test_rejects_duplicate_recipe_ids(self):
        recipes = self.recipes_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_recipe(root, "first", "duplicate")
            self.write_recipe(root, "second", "duplicate")

            with self.assertRaisesRegex(recipes.RecipeError, "duplicate"):
                recipes.discover_recipes(root)


if __name__ == "__main__":
    unittest.main()
