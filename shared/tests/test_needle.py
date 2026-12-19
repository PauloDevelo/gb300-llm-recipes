import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class NeedlePromptTests(unittest.TestCase):
    def needle_module(self):
        try:
            from shared.python import needle
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"needle prompt builder is not implemented: {exc}")
        return needle

    def test_places_needles_and_uses_unique_filler(self):
        needle = self.needle_module()
        result = needle.build_prompt(
            1000,
            ((0.1, "CODE-A"), (0.5, "CODE-B"), (0.9, "CODE-C")),
            nonce="fixed-test-nonce",
        )
        self.assertEqual(
            result.positions,
            {"CODE-A": 100, "CODE-B": 501, "CODE-C": 902},
        )
        lines = result.text.splitlines()
        filler = [line for line in lines if not line.startswith("Hidden code")]
        self.assertEqual(len(filler), len(set(filler)))
        for code, position in result.positions.items():
            self.assertTrue(
                any(code in line for line in lines[max(0, position - 1): position + 2]),
                code,
            )

    def test_nonce_changes_filler_without_moving_positions(self):
        needle = self.needle_module()
        specs = ((0.5, "CODE-B"),)
        first = needle.build_prompt(100, specs, nonce="first")
        second = needle.build_prompt(100, specs, nonce="second")
        self.assertNotEqual(first.text, second.text)
        self.assertEqual(first.positions, second.positions)

    def test_rejects_duplicate_depths_and_codes(self):
        needle = self.needle_module()
        with self.assertRaises(needle.NeedleError):
            needle.build_prompt(100, ((0.5, "A"), (0.5, "B")), nonce="x")
        with self.assertRaises(needle.NeedleError):
            needle.build_prompt(100, ((0.1, "A"), (0.9, "A")), nonce="x")


if __name__ == "__main__":
    unittest.main()
