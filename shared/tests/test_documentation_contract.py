import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class DocumentationContractTests(unittest.TestCase):
    def assert_markers(self, relative: str, markers: tuple[str, ...]):
        path = ROOT / relative
        self.assertTrue(path.is_file(), f"{relative} is missing")
        content = path.read_text(encoding="utf-8")
        for marker in markers:
            self.assertIn(marker, content, f"{relative} lacks {marker!r}")

    def test_top_level_agent_contract(self):
        self.assert_markers(
            "AGENTS.md",
            (
                "explicit recipe ID",
                "docs/RECIPE_FORMAT.md",
                "preflight",
                "ask before",
                "evidence",
                "dry-run",
                "validate_recipes.py",
            ),
        )

    def test_readme_has_multi_recipe_quick_start(self):
        self.assert_markers(
            "README.md",
            (
                "gb300-llm-recipes",
                "recipes/mistral-5-flash/",
                "validate_recipes.py",
                "2xB300",
                "experimental",
            ),
        )

    def test_recipe_format_and_addition_guides(self):
        self.assert_markers(
            "docs/RECIPE_FORMAT.md",
            (
                "recipe.schema.json",
                "coherency_profiles",
                "engine_defaults",
                "recipe-local",
                "relative",
                "evidence",
            ),
        )
        self.assert_markers(
            "docs/ADDING_A_RECIPE.md",
            (
                "unique",
                "recipes/",
                "validate_recipes.py",
                "tests",
                "sanitized",
            ),
        )
        self.assert_markers(
            "recipes/README.md",
            ("automatic", "recipe.yaml", "unique"),
        )

    def test_mistral_agent_instructions_preserve_safety_and_pins(self):
        self.assert_markers(
            "recipes/mistral-5-flash/AGENTS.md",
            (
                "418b84aa0a1f4c912fe220f544f515a44b259389",
                "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
                "CoherentGPUMemoryMode",
                "GPU UUID",
                "meta",
                "2,500,000",
                "1,500,000",
                "ask before",
                "LPDDR5X",
            ),
        )
        self.assert_markers(
            "recipes/mistral-5-flash/README.md",
            (
                "2xB300",
                "experimental",
                "LICENSE.md",
                "validate_recipes.py",
                "download_checkpoint.py",
                "preflight.py",
                "1048576",
            ),
        )


if __name__ == "__main__":
    unittest.main()
