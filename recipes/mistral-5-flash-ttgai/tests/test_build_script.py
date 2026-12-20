import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.script_fixtures import run_bash, write_lf

RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
SCRIPT = RECIPE / "scripts" / "build.sh"
VALID_IMAGE_ID = "sha256:" + "0123456789abcdef" * 4


class BuildScriptTests(unittest.TestCase):
    def make_docker(self, root: Path, image_id: str = VALID_IMAGE_ID):
        args_file = root / "args.txt"
        calls_file = root / "calls.txt"
        docker = root / "docker"
        write_lf(
            docker,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${DOCKER_CALLS_FILE}"
if [[ $1 == build ]]; then
    printf '%s\n' "$@" > "${DOCKER_ARGS_FILE}"
fi
if [[ $1 == image && $2 == inspect ]]; then
    printf '%s\n' "${MOCK_IMAGE_ID}"
fi
exit "${DOCKER_EXIT_CODE:-0}"
""",
        )
        docker.chmod(0o755)
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{root.as_posix()}:/usr/bin:/bin",
                "DOCKER_ARGS_FILE": args_file.as_posix(),
                "DOCKER_CALLS_FILE": calls_file.as_posix(),
                "MOCK_IMAGE_ID": image_id,
                "IMAGE": "test-image",
            }
        )
        return env, args_file, calls_file

    def test_build_script_is_lf_and_syntax_valid(self):
        self.assertTrue(SCRIPT.is_file(), "build script is missing")
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = run_bash(SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_build_script_pins_image_and_uses_isolated_context(self):
        self.assertTrue(SCRIPT.is_file(), "build script is missing")
        content = SCRIPT.read_text(encoding="utf-8")
        for marker in (
            "set -euo pipefail",
            "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
            "sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63",
            "PATCH_PRUNED_SHA256=",
            "PATCH_CACHE_SHA256=",
            "--provenance=false",
            '"${RECIPE_DIR}/Dockerfile"',
            '"${RECIPE_DIR}"',
        ):
            self.assertIn(marker, content)
        for marker in ("/home/", "/mnt/", "GPU-", "10.0."):
            self.assertNotIn(marker, content)

    def test_build_script_invokes_docker_and_reports_validated_image_id(self):
        self.assertTrue(SCRIPT.is_file(), "build script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, args_file, _ = self.make_docker(root)
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = args_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[0], "build")
            self.assertIn("--file", args)
            self.assertIn("--tag", args)
            self.assertIn("--provenance=false", args)
            self.assertIn("test-image", args)
            self.assertIn(
                "ENGINE_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3",
                args,
            )
            self.assertTrue(args[-1].replace("\\", "/").endswith("/recipes/mistral-5-flash-ttgai"))
            self.assertIn(f"IMAGE_ID={VALID_IMAGE_ID}", result.stdout)

    def test_build_script_rejects_invalid_image_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, _, _ = self.make_docker(root, image_id="not-a-digest")
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("image ID", result.stderr)

    def test_build_script_verifies_patch_before_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, args_file, _ = self.make_docker(root)
            sha256sum = root / "sha256sum"
            write_lf(sha256sum, "#!/usr/bin/env bash\nexit 1\n")
            sha256sum.chmod(0o755)
            env["SHA256SUM"] = sha256sum.as_posix()
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(args_file.exists())

    def test_build_script_rejects_mutable_build_inputs(self):
        for name, value in (
            ("BASE_IMAGE", "nvidia/cuda:latest"),
            ("ENGINE_COMMIT", "main"),
            ("UV_VERSION", "latest"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env, args_file, _ = self.make_docker(root)
                env[name] = value
                result = run_bash(SCRIPT, env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(args_file.exists())


if __name__ == "__main__":
    unittest.main()
