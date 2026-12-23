import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCRIPT = ROOT / "recipes" / "mistral-5-flash-flare" / "scripts" / "verify_checkpoint.py"


def load_module():
    spec = importlib.util.spec_from_file_location("flare_verify_checkpoint", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest():
    return {
        "schema_version": 1,
        "repository": "local-inference-lab/NemoChonk-Flash-422B-A24B-Preview",
        "revision": "041c8f11be97f3af4bd101c12e0ed23779aa766f",
        "core_id": "74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d",
        "publisher_namespace": "local-inference-lab",
        "publisher_fingerprint": "937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1",
        "core_rel": "models/example/model.safetensors",
    }


def inspect_document():
    return {
        "core": {
            "signatures_verified": True,
            "core_id": manifest()["core_id"],
            "bytes": 18000000,
            "publisher": {
                "name": "Local Inference Lab, Inc.",
                "namespace": "local-inference-lab",
                "fingerprint": manifest()["publisher_fingerprint"],
            },
            "companions": [{"name": "weights/layer-000.safetensors", "bytes": 1}],
        },
        "model": {
            "model_id": "NemoChonk-Flash-422B-A24B-Preview",
            "identity": "identity",
            "max_sequence_tokens": 1048576,
            "max_active": 64,
            "prefill_chunk_size": 8192,
        },
        "cache": {"page_tokens": 64},
        "speculation": {"widths": [1, 2, 4, 8], "token_capacity": 256},
    }


class FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class VerifyCheckpointTests(unittest.TestCase):
    def test_script_is_lf_and_help_works(self):
        self.assertTrue(SCRIPT.is_file())
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        source = SCRIPT.read_text(encoding="utf-8")
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-"):
            self.assertNotIn(marker, source)

    def test_validate_inspect_accepts_expected_core_and_rejects_mismatches(self):
        module = load_module()
        doc = inspect_document()
        report = module.validate_inspect(doc, manifest())
        self.assertTrue(report["ok"])
        self.assertEqual(report["core_id"], manifest()["core_id"])
        self.assertEqual(report["model"]["max_sequence_tokens"], 1048576)

        cases = [
            lambda d: d["core"].update(signatures_verified=False),
            lambda d: d["core"].update(core_id="0" * 64),
            lambda d: d["core"]["publisher"].update(namespace="other"),
            lambda d: d["core"]["publisher"].update(fingerprint="0" * 64),
            lambda d: d["model"].update(max_sequence_tokens=262144),
        ]
        for mutate in cases:
            with self.subTest(mutate=mutate):
                bad = json.loads(json.dumps(doc))
                mutate(bad)
                with self.assertRaises(module.VerifyError):
                    module.validate_inspect(bad, manifest())

    def test_verify_checkpoint_runs_docker_inspect_with_expected_mounts(self):
        module = load_module()
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return FakeCompleted(0, json.dumps(inspect_document()), "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cores"
            trust = root / "trust"
            core_rel = manifest()["core_rel"]
            (cache / core_rel).parent.mkdir(parents=True)
            (cache / core_rel).write_bytes(b"x")
            trust.mkdir()
            (trust / "publisher.json").write_text("[]", encoding="utf-8")
            (trust / "trust.toml").write_text("", encoding="utf-8")
            image = "sha256:" + "1" * 64
            report = module.verify_checkpoint(
                image_digest=image,
                core_cache=cache,
                core_rel=core_rel,
                trust_dir=trust,
                manifest=manifest(),
                runner=runner,
            )
        self.assertTrue(report["ok"])
        command = calls[0]
        self.assertEqual(command[:6], ["docker", "run", "--rm", "--network", "none", "--entrypoint"])
        self.assertIn("/usr/bin/flare", command)
        self.assertIn(image, command)
        self.assertIn("inspect", command)
        self.assertIn(f"/cores/{core_rel}", command)
        self.assertIn("--publisher-keys", command)
        self.assertIn("--trust-store", command)
        self.assertIn("--json", command)
        self.assertIn(f"type=bind,src={cache},dst=/cores,readonly", command)
        self.assertIn(f"type=bind,src={trust},dst=/trust,readonly", command)

    def test_verify_checkpoint_rejects_failed_inspect_and_missing_files(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trust = root / "trust"
            trust.mkdir()
            (trust / "publisher.json").write_text("[]", encoding="utf-8")
            (trust / "trust.toml").write_text("", encoding="utf-8")
            with self.assertRaises(module.VerifyError):
                module.inspect_core(
                    image_digest="not-an-image",
                    core_cache=root,
                    core_rel="x",
                    trust_dir=trust,
                )
            with self.assertRaises(module.VerifyError):
                module.inspect_core(
                    image_digest="sha256:" + "1" * 64,
                    core_cache=root,
                    core_rel="missing",
                    trust_dir=trust,
                )
            cache = root / "cores"
            cache.mkdir()
            (cache / "x").write_bytes(b"x")
            with self.assertRaises(module.VerifyError):
                module.verify_checkpoint(
                    image_digest="sha256:" + "1" * 64,
                    core_cache=cache,
                    core_rel="x",
                    trust_dir=trust,
                    manifest=manifest(),
                    runner=lambda command, **kwargs: FakeCompleted(1, "", "bad"),
                )


if __name__ == "__main__":
    unittest.main()
