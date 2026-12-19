import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class EvidenceTests(unittest.TestCase):
    def evidence_module(self):
        try:
            from shared.python import evidence
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"strict evidence helpers are not implemented: {exc}")
        return evidence

    def test_nonfinite_json_input_is_rejected(self):
        evidence = self.evidence_module()
        for text in (
            '{"value": NaN}',
            '{"value": Infinity}',
            '{"value": -Infinity}',
            '{"value": 1e999}',
            '{"nested": [{"value": 1e999}]}',
        ):
            with self.subTest(text=text):
                with self.assertRaises(evidence.StrictJsonError):
                    evidence.strict_json_loads(text)

    def test_nonfinite_json_output_is_rejected(self):
        evidence = self.evidence_module()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(evidence.StrictJsonError):
                    evidence.strict_json_dumps({"nested": [value]})

    def test_valid_json_round_trip(self):
        evidence = self.evidence_module()
        value = {"nested": [1, 2.5, True, None, "ok"]}
        rendered = evidence.strict_json_dumps(value)
        self.assertEqual(evidence.strict_json_loads(rendered), value)


if __name__ == "__main__":
    unittest.main()
