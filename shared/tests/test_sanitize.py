import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.security import Finding

SCRIPT = ROOT / "shared" / "scripts" / "sanitize_evidence.py"


class SanitizeTests(unittest.TestCase):
    def sanitize_module(self):
        try:
            from shared.python import sanitize
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"sanitization is not implemented: {exc}")
        return sanitize

    def test_text_redacts_credentials_and_private_identifiers(self):
        sanitize = self.sanitize_module()
        token = "gh" + "p_" + "not-a-real-token"
        gpu = "GPU-" + "12345678-abcd-4567-89ab-1234567890ab"
        text = (
            f"token={token} "
            + "Bearer "
            + "dummy.token "
            + f"gpu={gpu} "
            + "mac=02:00:00:00:00:"
            + "01 ip=192.0.2.10 public=198.51.100.5 "
            + "loopback=127.0.0.1 home=/home/"
            + "alice/workspaces "
            + "windows=C:\\Users\\"
            + "alice\\workspaces host=internal.example"
        )
        result = sanitize.sanitize_text(text, extra_literals=("internal.example",))
        for sensitive in (
            token,
            "dummy.token",
            gpu,
            "02:00:00:00:00:" + "01",
            "192.0.2.10",
            "198.51.100.5",
            "/home/" + "alice",
            "C:\\Users\\" + "alice",
            "internal.example",
        ):
            self.assertNotIn(sensitive, result)
        self.assertIn("127.0.0.1", result)

    def test_json_redacts_sensitive_fields_and_nested_values(self):
        sanitize = self.sanitize_module()
        result = sanitize.sanitize_json(
            {
                "api" + "_key": "dummy",
                "nested": {"message": "host internal.example"},
                "items": ["192.0.2.10"],
            },
            extra_literals=("internal.example",),
        )
        self.assertEqual(result["api_key"], "<redacted>")
        serialized = json.dumps(result)
        self.assertNotIn("internal.example", serialized)
        self.assertNotIn("192.0.2.10", serialized)

    def test_compound_credentials_are_redacted_without_hiding_token_counts(self):
        sanitize = self.sanitize_module()
        result = sanitize.sanitize_json(
            {
                "cli" + "ent" + "_sec" + "ret": "dummy",
                "ref" + "resh" + "_to" + "ken": "dummy",
                "completion_tokens": 12,
                "token_count": 12,
            }
        )
        self.assertEqual(result["client_secret"], "<redacted>")
        self.assertEqual(result["refresh_token"], "<redacted>")
        self.assertEqual(result["completion_tokens"], 12)
        self.assertEqual(result["token_count"], 12)

    def test_text_redacts_private_ipv6_and_preserves_loopback(self):
        sanitize = self.sanitize_module()
        private = "2001:4860:4860:" + ":8888"
        result = sanitize.sanitize_text(f"address={private} loopback=::1")
        self.assertNotIn(private, result)
        self.assertIn("::1", result)

    def test_text_assignments_are_redacted_without_hiding_code(self):
        sanitize = self.sanitize_module()
        client_name = "client" + "_secret"
        refresh_name = "refresh" + "_token"
        api_name = "api" + "_key"
        result = sanitize.sanitize_text(
            f"{client_name}=dummy {refresh_name}: dummy {api_name} = re.compile"
        )
        self.assertNotIn(f"{client_name}=dummy", result)
        self.assertNotIn(f"{refresh_name}: dummy", result)
        self.assertIn(f"{api_name} = re.compile", result)

    def test_expanded_shapes_are_sanitized(self):
        sanitize = self.sanitize_module()
        key = "encryption" + "_key"
        sensitive = (
            "vbc_" + "dummy123",
            "tk_" + "dummy123",
            "02-" + "00-00-00-00-01",
            "0200." + "0000.0001",
            "D:\\workspaces\\alice\\file.txt",
        )
        result = sanitize.sanitize_json(
            {
                key: "dummy",
                "nested": list(sensitive),
                "token_count": 12,
            }
        )
        self.assertEqual(result[key], "<redacted>")
        self.assertEqual(result["token_count"], 12)
        serialized = json.dumps(result)
        for value in sensitive:
            self.assertNotIn(value, serialized)

    def test_cli_sanitizes_json_without_printing_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.json"
            output = root / "output.json"
            denylist = root / "denylist.txt"
            source.write_text(
                json.dumps({"message": "host internal.example"}),
                encoding="utf-8",
            )
            denylist.write_text("internal.example\n", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(source),
                    str(output),
                    "--denylist-file",
                    str(denylist),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("internal.example", result.stdout)
            self.assertNotIn("internal.example", result.stderr)
            self.assertNotIn(
                "internal.example", output.read_text(encoding="utf-8")
            )

    def test_cli_blocks_output_with_residual_findings(self):
        spec = importlib.util.spec_from_file_location("sanitize_evidence", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIn("scan_text", dir(module))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.txt"
            output = root / "output.txt"
            source.write_text("clean", encoding="utf-8")
            with mock.patch.object(
                module,
                "scan_text",
                return_value=[Finding("input.txt", 1, "credential")],
            ):
                result = module.main([str(source), str(output)])
            self.assertEqual(result, 1)
            self.assertFalse(output.exists())

    def test_cli_refuses_to_overwrite_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.txt"
            source.write_text("unchanged", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(source), str(source)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("input and output must differ", result.stderr)
            self.assertEqual(source.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
