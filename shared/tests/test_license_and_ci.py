import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class LicenseAndCiTests(unittest.TestCase):
    def assert_markers(self, relative: str, markers: tuple[str, ...]):
        path = ROOT / relative
        self.assertTrue(path.is_file(), f"{relative} is missing")
        content = path.read_text(encoding="utf-8")
        for marker in markers:
            self.assertIn(marker, content, f"{relative} lacks {marker!r}")

    def test_code_license_and_notices(self):
        self.assert_markers(
            "LICENSE",
            ("Apache License", "Version 2.0", "Copyright 2026 gb300-llm-recipes contributors"),
        )
        self.assert_markers(
            "NOTICE",
            (
                "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
                "SPDX-License-Identifier: Apache-2.0",
                "mistral-5-ecosystem-open-weight-license",
                "Fixture",
                "recipes/mistral-5-flash/tests/fixtures/mxfp4_routed_experts.16916ca.py",
            ),
        )
        notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
        fixture_section = notice.split("## Fixture provenance", 1)[1]
        self.assertIn(
            "`recipes/mistral-5-flash/tests/fixtures/mxfp4_routed_experts.16916ca.py`",
            fixture_section,
        )
        self.assert_markers(
            "recipes/mistral-5-flash/LICENSE-model.md",
            (
                "Mistral 5 Ecosystem Open-Weight License",
                "**Attribution notice:** 2026 - Mistral",
                "Model as a Service",
                "1 billion US dollars",
            ),
        )

    def test_security_doc_and_ci_workflow(self):
        self.assert_markers(
            "docs/SECURITY.md",
            ("working tree", "git history", "sanitize_evidence.py", "scan_repository.py"),
        )
        self.assert_markers(
            ".github/workflows/ci.yml",
            (
                "python-version: '3.12'",
                "requirements-dev.txt",
                "validate_recipes.py",
                "unittest",
                "scan_repository.py",
                "bash -n",
            ),
        )
    def test_ci_uses_pinned_actions_and_discovers_recipe_tests(self):
        path = ROOT / ".github" / "workflows" / "ci.yml"
        content = path.read_text(encoding="utf-8")
        self.assertIn(
            "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            content,
        )
        self.assertIn(
            "actions/setup-python@a26af69be951a213d495a4c3e4e4022e16d87065",
            content,
        )
        self.assertIn("run_recipe_tests.py", content)
        self.assertNotIn("actions/checkout@v", content)
        self.assertNotIn("actions/setup-python@v", content)
        self.assertNotIn("Run Mistral recipe tests", content)


if __name__ == "__main__":
    unittest.main()
