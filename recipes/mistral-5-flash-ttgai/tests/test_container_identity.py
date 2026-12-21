import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "recipes" / "mistral-5-flash-ttgai" / "scripts" / "container_identity.py"
VALID_IMAGE_ID = "sha256:" + "0123456789abcdef" * 4
OTHER_IMAGE_ID = "sha256:" + "fedcba9876543210" * 4


def actual_identity(expected):
    return {
        "Image": expected["image_digest"],
        "Config": {
            "Cmd": expected["launch_args"],
            "Entrypoint": expected["entrypoint"],
            "Env": [f"{key}={value}" for key, value in expected["environment"].items()],
            "StopTimeout": expected["stop_timeout"],
        },
        "HostConfig": {
            "NetworkMode": expected["network_mode"],
            "DeviceRequests": [
                {
                    "DeviceIDs": [expected["gpu_uuid"]],
                    "Capabilities": [["gpu"]],
                }
            ],
            "RestartPolicy": {"Name": expected["restart_policy"]},
            "Ulimits": [
                {
                    "Name": "memlock",
                    "Soft": expected["memlock"]["soft"],
                    "Hard": expected["memlock"]["hard"],
                }
            ],
        },
        "Mounts": [
            {
                "Type": mount["type"],
                "Source": mount["source"],
                "Destination": mount["destination"],
                "RW": mount["rw"],
            }
            for mount in expected["mounts"]
        ],
    }


class ContainerIdentityTests(unittest.TestCase):
    def module(self):
        self.assertTrue(SCRIPT.is_file(), "container identity helper is missing")
        spec = importlib.util.spec_from_file_location("container_identity", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def expected(self, module, root):
        return module.expected_identity(
            model=root / "model",
            cache_dir=root / "cache",
            gpu_uuid="GPU-dummy",
            image_digest=VALID_IMAGE_ID,
            port=30006,
            launch_args=[
                "serve",
                "/model",
                "--port",
                "30006",
                "--max-model-len",
                "1048576",
            ],
        )

    def test_recipe_declares_identity_helper(self):
        content = (ROOT / "recipes" / "mistral-5-flash-ttgai" / "recipe.yaml").read_text(encoding="utf-8")
        self.assertIn("container_identity: scripts/container_identity.py", content)

    def test_valid_identity_passes(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            expected = self.expected(module, Path(tmp))
            module.verify_container_identity([actual_identity(expected)], expected)

    def test_identity_mismatches_are_rejected(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            expected = self.expected(module, Path(tmp))
            mutations = (
                lambda actual: actual["HostConfig"]["DeviceRequests"][0].__setitem__("DeviceIDs", ["GPU-other"]),
                lambda actual: actual.__setitem__("Image", OTHER_IMAGE_ID),
                lambda actual: actual["Mounts"][0].__setitem__("Source", "/wrong"),
                lambda actual: actual["Config"].__setitem__("Cmd", ["serve", "/model", "--port", "9999"]),
                lambda actual: actual["HostConfig"].__setitem__("NetworkMode", "bridge"),
                lambda actual: actual["Config"].__setitem__("StopTimeout", 999),
            )
            for mutate in mutations:
                with self.subTest(mutate=mutate):
                    actual = actual_identity(expected)
                    mutate(actual)
                    with self.assertRaises(module.IdentityError):
                        module.verify_container_identity([actual], expected)

    def test_incomplete_identity_is_rejected(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            expected = self.expected(module, Path(tmp))
            actual = actual_identity(expected)
            del actual["Config"]["Cmd"]
            with self.assertRaises(module.IdentityError):
                module.verify_container_identity([actual], expected)

    def test_inspection_timeout_is_sanitized(self):
        module = self.module()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(
                module.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd="secret-command", timeout=20),
            ):
                with contextlib.redirect_stderr(stderr):
                    result = module.main(
                        [
                            "--container-name",
                            "private-container",
                            "--model",
                            str(root / "model"),
                            "--cache-dir",
                            str(root / "cache"),
                            "--gpu-uuid",
                            "GPU-dummy",
                            "--image-digest",
                            VALID_IMAGE_ID,
                            "--port",
                            "30006",
                            "--launch-arg=serve",
                        ]
                    )
        self.assertEqual(result, 2)
        self.assertNotIn("secret-command", stderr.getvalue())
        self.assertNotIn("private-container", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
