import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "shared" / "scripts" / "scan_repository.py"


class SecurityScanTests(unittest.TestCase):
    def security_module(self):
        try:
            from shared.python import security
        except (ModuleNotFoundError, ImportError) as exc:
            self.fail(f"security scanner is not implemented: {exc}")
        return security

    def test_scan_text_detects_shapes_without_returning_values(self):
        security = self.security_module()
        token = "gh" + "p_" + "not-a-real-token"
        ip = "10." + "0.0.1"
        gpu = "GPU-" + "12345678-abcd-4567-89ab-1234567890ab"
        home = "/home/" + "alice"
        findings = security.scan_text(
            f"token={token} ip={ip} gpu={gpu} home={home}",
            path="fixture.txt",
        )
        shapes = {finding.shape for finding in findings}
        self.assertTrue({"credential", "ipv4", "gpu-uuid", "local-path"} <= shapes)
        rendered = str(findings)
        for sensitive in (token, ip, gpu, home):
            self.assertNotIn(sensitive, rendered)

    def test_code_assignment_is_not_a_credential(self):
        security = self.security_module()
        findings = security.scan_text("_TOKEN = re.compile(\n", path="fixture.py")
        self.assertFalse(any(finding.shape == "credential" for finding in findings))

    def test_documentation_and_loopback_addresses_are_allowed(self):
        security = self.security_module()
        findings = security.scan_text(
            "127.0.0.1 0.0.0.0 192.0.2.1 198.51.100.1 203.0.113.1",
            path="fixture.txt",
        )
        self.assertEqual(findings, [])

    def test_history_scan_finds_removed_secret(self):
        security = self.security_module()
        token = "gh" + "p_" + "historicalDummy123"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test User"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
            target = root / "settings.txt"
            target.write_text(f"token={token}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "settings.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "initial"], check=True)
            first = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            target.write_text("clean\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "settings.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "remove"], check=True)

            findings = security.scan_history(root)

            self.assertTrue(any(finding.shape == "credential" for finding in findings))
            self.assertTrue(any(finding.commit == first for finding in findings))
            self.assertFalse(any(finding.shape == "credential" for finding in security.scan_worktree(root)))
            self.assertNotIn(token, str(findings))

    def test_history_scan_handles_utf8_without_hiding_findings(self):
        security = self.security_module()
        token = "gh" + "p_" + "utf8Dummy123"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test User"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
            target = root / "settings.txt"
            target.write_text(f"“quoted” token={token}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "settings.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "initial"], check=True)
            target.write_text("clean\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "settings.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "remove"], check=True)

            findings = security.scan_history(root)

            self.assertTrue(any(finding.shape == "credential" for finding in findings))
            self.assertNotIn(token, str(findings))

    def test_unquoted_yaml_ipv6_and_windows_paths_are_detected(self):
        security = self.security_module()
        key = "client_" + "secret"
        ip = "2001:4860:4860:" + ":8888"
        windows = "C:\\Users\\" + "alice\\file.txt"
        findings = security.scan_text(
            f"{key}: dummy\naddress={ip}\npath={windows}",
            path="fixture.txt",
        )
        shapes = {finding.shape for finding in findings}
        self.assertIn("credential", shapes)
        self.assertIn("ipv6", shapes)
        self.assertIn("local-path", shapes)

    def test_documentation_ipv6_is_allowed(self):
        security = self.security_module()
        self.assertEqual(security.scan_text("::1 2001:db8::1", path="fixture.txt"), [])

    def test_invalid_utf8_is_reported_in_worktree(self):
        security = self.security_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.txt").write_bytes(b"\xff\xfe")
            findings = security.scan_worktree(root)
            self.assertIn("invalid-utf8", {finding.shape for finding in findings})

    def test_invalid_utf8_history_fails_closed(self):
        security = self.security_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test User"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
            (root / "bad.txt").write_bytes(b"\xff\xfe")
            subprocess.run(["git", "-C", str(root), "add", "bad.txt"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "binary"], check=True)
            with self.assertRaises(security.SecurityError):
                security.scan_history(root)

    def test_findings_redact_sensitive_paths(self):
        security = self.security_module()
        token = "gh" + "p_" + "not-a-real-token.txt"
        ip = "10." + "0.0.1"
        findings = security.scan_text(f"address={ip}", path=token)
        self.assertTrue(findings)
        for finding in findings:
            self.assertNotIn(token, finding.path)
            self.assertNotIn(ip, finding.path)
            self.assertNotIn(token, str(finding))

    def test_worktree_findings_redact_sensitive_paths(self):
        security = self.security_module()
        token = "gh" + "p_" + "pathDummy123"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / f"{token}.bin").write_bytes(b"\x00\x01")
            findings = security.scan_worktree(root)
            self.assertTrue(findings)
            for finding in findings:
                self.assertNotIn(token, finding.path)
                self.assertNotIn(token, str(finding))

    def test_binary_and_large_files_are_flagged(self):
        security = self.security_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blob.bin").write_bytes(b"\x00\x01")
            with (root / "large.txt").open("wb") as stream:
                stream.truncate(20_000_001)
            shapes = {finding.shape for finding in security.scan_worktree(root)}
            self.assertIn("unscannable-binary", shapes)
            self.assertIn("unscannable-large", shapes)

    def test_blob_history_covers_binary_and_quoted_paths(self):
        security = self.security_module()
        token = "gh" + "p_" + "blobDummy123"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "Test User"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
            (root / "odd name.txt").write_text(f"token={token}\n", encoding="utf-8")
            (root / "blob.bin").write_bytes(b"\x00\xff")
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "fixtures"], check=True)
            findings = security.scan_history(root)
            shapes = {finding.shape for finding in findings}
            self.assertIn("credential", shapes)
            self.assertIn("unscannable-binary", shapes)
            self.assertNotIn(token, str(findings))

    def test_expanded_credential_mac_and_windows_shapes_are_detected(self):
        security = self.security_module()
        key = "encryption" + "_key"
        cases = (
            (f"{key}=dummy", "credential"),
            ("vbc_" + "dummy123", "credential"),
            ("tk_" + "dummy123", "credential"),
            ("02-" + "00-00-00-00-01", "mac"),
            ("0200." + "0000.0001", "mac"),
            ("D:\\workspaces\\alice\\file.txt", "local-path"),
        )
        for text, shape in cases:
            with self.subTest(shape=shape, text=text):
                findings = security.scan_text(text, path="fixture.txt")
                self.assertIn(shape, {finding.shape for finding in findings})
                self.assertNotIn(text, str(findings))

    def test_worktree_symlinks_are_not_followed(self):
        security = self.security_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "real.txt").write_text("clean", encoding="utf-8")
            try:
                (root / "link.txt").symlink_to("real.txt")
            except OSError as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            findings = security.scan_worktree(root)
            self.assertIn("unscannable-symlink", {finding.shape for finding in findings})

    def test_cli_output_does_not_include_sensitive_values(self):
        ip = "10." + "0.0.1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "input.txt").write_text(f"address={ip}\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--root", str(root), "--skip-history"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("ipv4", result.stdout)
            self.assertNotIn(ip, result.stdout)
            self.assertNotIn(ip, result.stderr)


if __name__ == "__main__":
    unittest.main()
