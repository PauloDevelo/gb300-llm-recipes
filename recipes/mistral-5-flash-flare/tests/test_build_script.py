import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.script_fixtures import run_bash, write_lf

RECIPE = ROOT / "recipes" / "mistral-5-flash-flare"
SCRIPT = RECIPE / "scripts" / "build.sh"
DOCKERFILE = RECIPE / "Dockerfile"
VALID_IMAGE_ID = "sha256:" + "0123456789abcdef" * 4
FLARE_COMMIT = "22853e7540442a10958619f8ce3394e18d464ea2"
BASE_DIGEST = "ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5"


class BuildScriptTests(unittest.TestCase):
    def make_docker(self, root: Path, image_id: str = VALID_IMAGE_ID):
        args_file = root / "args.txt"
        calls_file = root / "calls.txt"
        run_file = root / "run.txt"
        docker = root / "docker"
        write_lf(
            docker,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${DOCKER_CALLS_FILE}"
case "$1" in
  build)
    printf '%s\n' "$@" > "${DOCKER_ARGS_FILE}"
    exit "${BUILD_EXIT_CODE:-0}"
    ;;
  image)
    if [[ ${2:-} == inspect ]]; then
      if [[ "$*" == *'Config.Labels'* ]]; then
        printf '%s\n' "${MOCK_LABEL_REVISION:-22853e7540442a10958619f8ce3394e18d464ea2}"
      else
        printf '%s\n' "${MOCK_IMAGE_ID}"
      fi
      exit "${INSPECT_EXIT_CODE:-0}"
    fi
    ;;
  run)
    printf '%s\n' "$*" >> "${DOCKER_RUN_FILE}"
    if [[ "$*" == *"--version"* ]]; then
      printf '%s\n' "${MOCK_VERSION:-flare 0.0.0}"
      exit "${VERSION_EXIT_CODE:-0}"
    fi
    exit "${HELP_EXIT_CODE:-0}"
    ;;
esac
exit 0
""",
        )
        docker.chmod(0o755)
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{root.as_posix()}:/usr/bin:/bin",
                "DOCKER_ARGS_FILE": args_file.as_posix(),
                "DOCKER_CALLS_FILE": calls_file.as_posix(),
                "DOCKER_RUN_FILE": run_file.as_posix(),
                "MOCK_IMAGE_ID": image_id,
                "MOCK_LABEL_REVISION": FLARE_COMMIT,
                "IMAGE": "test-image",
            }
        )
        return env, args_file, calls_file, run_file

    def test_build_script_is_lf_and_syntax_valid(self):
        self.assertTrue(SCRIPT.is_file(), "build script is missing")
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = run_bash(SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_build_script_and_dockerfile_pin_source_toolchain_and_entries(self):
        content = SCRIPT.read_text(encoding="utf-8")
        for marker in (
            "set -euo pipefail",
            BASE_DIGEST,
            FLARE_COMMIT,
            "1.94.1",
            "--provenance=false",
            '"${RECIPE_DIR}/Dockerfile"',
            '"${RECIPE_DIR}"',
        ):
            self.assertIn(marker, content)
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-", "ppa.local-inference-lab.ai"):
            self.assertNotIn(marker, content)

        self.assertTrue(DOCKERFILE.is_file(), "Dockerfile is missing")
        dockerfile_bytes = DOCKERFILE.read_bytes()
        self.assertNotIn(b"\r", dockerfile_bytes)
        dockerfile = dockerfile_bytes.decode("utf-8")
        for marker in (
            BASE_DIGEST,
            FLARE_COMMIT,
            "RUST_TOOLCHAIN=1.94.1",
            "cargo build --locked --release --manifest-path flare-cli/Cargo.toml --bin flare",
            "git fetch -q --depth 1 origin",
            "org.opencontainers.image.revision",
            "libibverbs-dev",
            "ENTRYPOINT [\"/usr/bin/flare\"]",
        ):
            self.assertIn(marker, dockerfile)
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-", "ppa.local-inference-lab.ai"):
            self.assertNotIn(marker, dockerfile)

    def test_build_script_invokes_docker_and_reports_image_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, args_file, _, run_file = self.make_docker(root)
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = args_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[0], "build")
            self.assertIn("--platform", args)
            self.assertIn("--provenance=false", args)
            self.assertIn("--file", args)
            self.assertIn("--tag", args)
            self.assertIn(f"BASE_IMAGE={BASE_DIGEST}", args)
            self.assertIn(f"FLARE_COMMIT={FLARE_COMMIT}", args)
            self.assertIn("RUST_TOOLCHAIN=1.94.1", args)
            self.assertTrue(args[-1].replace("\\", "/").endswith("/recipes/mistral-5-flash-flare"))
            run_calls = run_file.read_text(encoding="utf-8")
            self.assertIn("--help", run_calls)
            self.assertIn("--version", run_calls)
            self.assertIn("Config.Labels", Path(env["DOCKER_CALLS_FILE"]).read_text(encoding="utf-8"))
            self.assertIn(f"IMAGE_ID={VALID_IMAGE_ID}", result.stdout)

    def test_build_script_rejects_invalid_image_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, _, _, _ = self.make_docker(root, image_id="not-a-digest")
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("image ID", result.stderr)

    def test_build_script_rejects_revision_or_cli_mismatch(self):
        for overrides in (
            {"MOCK_LABEL_REVISION": "0" * 40},
            {"HELP_EXIT_CODE": "1"},
            {"VERSION_EXIT_CODE": "1"},
            {"MOCK_VERSION": "not-flare"},
        ):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env, _, _, _ = self.make_docker(root)
                env.update(overrides)
                result = run_bash(SCRIPT, env=env)
                self.assertNotEqual(result.returncode, 0)

    def test_build_script_rejects_mutable_inputs(self):
        for name, value in (
            ("BASE_IMAGE", "ubuntu:24.04"),
            ("FLARE_COMMIT", "main"),
            ("RUST_TOOLCHAIN", "stable"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env, args_file, _, _ = self.make_docker(root)
                env[name] = value
                result = run_bash(SCRIPT, env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(args_file.exists())


if __name__ == "__main__":
    unittest.main()
