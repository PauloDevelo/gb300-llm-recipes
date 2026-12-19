import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ProjectScaffoldTests(unittest.TestCase):
    def test_gitignore_excludes_local_artifacts_and_secrets(self):
        path = ROOT / ".gitignore"
        self.assertTrue(path.is_file(), ".gitignore is missing")
        content = path.read_text(encoding="utf-8")
        for marker in (
            "__pycache__/",
            ".venv/",
            ".superpowers/",
            "*.safetensors",
            "cache/",
            ".env",
            "*.key",
            "*.pem",
        ):
            self.assertIn(marker, content)

    def test_development_dependencies_are_pinned(self):
        path = ROOT / "requirements-dev.txt"
        self.assertTrue(path.is_file(), "requirements-dev.txt is missing")
        content = path.read_text(encoding="utf-8")
        self.assertIn("PyYAML==6.0.5", content)
        self.assertIn("jsonschema==4.26.0", content)
        for line in content.splitlines():
            if line and not line.startswith("#"):
                self.assertIn("==", line, line)


if __name__ == "__main__":
    unittest.main()
