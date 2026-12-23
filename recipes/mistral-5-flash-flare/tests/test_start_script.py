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
SCRIPT = RECIPE / "scripts" / "start.sh"
VALID_IMAGE_ID = "sha256:" + "0123456789abcdef" * 4
OTHER_IMAGE_ID = "sha256:" + "fedcba9876543210" * 4
CORE_REL = "models/local-inference-lab/NemoChonk-Flash-422B-A24B-Preview/core/model.safetensors"


class StartScriptTests(unittest.TestCase):
    def make_tools(self, root: Path):
        calls = root / "docker-calls.txt"
        run_args = root / "docker-run-args.txt"
        python_args = root / "python-args.txt"
        awk_calls = root / "awk-calls.txt"
        docker = root / "docker"
        write_lf(
            docker,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${DOCKER_CALLS_FILE}"
if [[ $1 == image && $2 == inspect ]]; then
    printf '%s\n' "${MOCK_IMAGE_ID}"
    exit "${IMAGE_INSPECT_EXIT:-0}"
fi
if [[ $1 == inspect ]]; then
    exit "${DOCKER_INSPECT_EXIT:-1}"
fi
if [[ $1 == run ]]; then
    printf '%s\n' "$@" > "${DOCKER_RUN_ARGS_FILE}"
    exit 0
fi
exit 0
""",
        )
        python = root / "python"
        write_lf(
            python,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${PYTHON_ARGS_FILE}"
case "$*" in
  *boot_monitor.py*) exit "${PYTHON_EXIT_CODE:-0}" ;;
esac
exit 0
""",
        )
        awk = root / "awk"
        write_lf(
            awk,
            """#!/usr/bin/env bash
printf 'awk\n' >> "${AWK_CALLS_FILE}"
printf '100.00'
""",
        )
        for tool in (docker, python, awk):
            tool.chmod(0o755)
        return calls, run_args, python_args, awk_calls, docker, python, awk

    def make_files(self, root: Path):
        cache = root / "cores"
        trust = root / "trust"
        core_file = cache / CORE_REL
        core_file.parent.mkdir(parents=True, exist_ok=True)
        core_file.write_bytes(b"core")
        trust.mkdir()
        (trust / "publisher.json").write_text("[]\n", encoding="utf-8")
        (trust / "trust.toml").write_text("", encoding="utf-8")
        return cache, trust

    def environment(self, root: Path, tools):
        calls, run_args, python_args, awk_calls, docker, python, awk = tools
        cache, trust = self.make_files(root)
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{root.as_posix()}:/usr/bin:/bin",
                "DOCKER_CALLS_FILE": calls.as_posix(),
                "DOCKER_RUN_ARGS_FILE": run_args.as_posix(),
                "PYTHON_ARGS_FILE": python_args.as_posix(),
                "AWK_CALLS_FILE": awk_calls.as_posix(),
                "DOCKER": docker.as_posix(),
                "PYTHON": python.as_posix(),
                "AWK": awk.as_posix(),
                "MOCK_IMAGE_ID": VALID_IMAGE_ID,
                "EXPECTED_IMAGE_DIGEST": VALID_IMAGE_ID,
                "FLARE_CORE_CACHE": cache.as_posix(),
                "FLARE_CORE_REL": CORE_REL,
                "FLARE_TRUST_DIR": trust.as_posix(),
                "FLARE_GPU_DEV": "GPU-dummy",
                "NAME": "test-flare",
            }
        )
        return env

    def test_help_and_private_default_scan(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = run_bash(SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        content = SCRIPT.read_text(encoding="utf-8")
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-d1a4725b"):
            self.assertNotIn(marker, content)

    def test_required_host_values_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            for name in (
                "EXPECTED_IMAGE_DIGEST",
                "FLARE_CORE_CACHE",
                "FLARE_CORE_REL",
                "FLARE_GPU_DEV",
            ):
                env.pop(name)
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            for name in (
                "EXPECTED_IMAGE_DIGEST",
                "FLARE_CORE_CACHE",
                "FLARE_CORE_REL",
                "FLARE_GPU_DEV",
            ):
                self.assertIn(name, result.stderr)

    def test_start_constructs_safe_run_and_invokes_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            calls, run_args, python_args, awk_calls, _, _, _ = tools
            args = run_args.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[0], "run")
            self.assertEqual(args[1], "-d")
            self.assertIn("--network", args)
            self.assertIn("host", args)
            self.assertIn("--gpus", args)
            self.assertIn("device=GPU-dummy", args)
            self.assertTrue(any(arg.startswith("type=bind,src=") and arg.endswith(",dst=/cores,readonly") for arg in args))
            self.assertTrue(any(arg.startswith("type=bind,src=") and arg.endswith(",dst=/trust") for arg in args))
            self.assertIn(VALID_IMAGE_ID, args)
            index = args.index(f"/cores/{CORE_REL}")
            self.assertEqual(args[index - 1], "run")
            self.assertIn("--verify-weights", args)
            self.assertIn("--mtp-draft-tokens", args)
            self.assertEqual(args[args.index("--mtp-draft-tokens") + 1], "7")
            self.assertEqual(args[args.index("--port") + 1], "30006")
            self.assertEqual(args[args.index("--served-model-name") + 1], "mistral-5-flash")
            self.assertEqual(args[args.index("--max-concurrency") + 1], "64")
            self.assertIn("--memory-limit=-2G", args)
            self.assertEqual(
                args[args.index("--dangerously-accept-publisher") + 1],
                "local-inference-lab",
            )
            self.assertEqual(
                args[args.index("--dangerously-approve-key") + 1],
                "937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1",
            )
            self.assertIn("boot_monitor.py", python_args.read_text(encoding="utf-8"))
            self.assertIn("100.00", python_args.read_text(encoding="utf-8"))
            self.assertEqual(awk_calls.read_text(encoding="utf-8").strip(), "awk")
            self.assertTrue(calls.exists())

    def test_publisher_override_reaches_docker_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            env["FLARE_PUBLISHER"] = "local-development"
            env["FLARE_PUBLISHER_FP"] = (
                "41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad"
            )
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = tools[1].read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                args[args.index("--dangerously-accept-publisher") + 1],
                "local-development",
            )
            self.assertEqual(
                args[args.index("--dangerously-approve-key") + 1],
                env["FLARE_PUBLISHER_FP"],
            )

    def test_publisher_identity_is_validated_before_run(self):
        for override in (
            {"FLARE_PUBLISHER": "Local Development"},
            {"FLARE_PUBLISHER_FP": "not-a-fingerprint"},
        ):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tools = self.make_tools(root)
                env = self.environment(root, tools)
                env.update(override)
                result = run_bash(SCRIPT, env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(tools[1].exists())

    def test_monitor_failure_stops_new_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            env["PYTHON_EXIT_CODE"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 1)
            calls = tools[0].read_text(encoding="utf-8")
            self.assertIn("stop", calls)

    def test_existing_container_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            env["DOCKER_INSPECT_EXIT"] = "0"
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)

    def test_memory_limit_is_validated_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools = self.make_tools(root)
            env = self.environment(root, tools)
            env["MEMORY_LIMIT"] = "2G; rm -rf /"
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MEMORY_LIMIT", result.stderr)
            self.assertFalse(tools[1].exists())

    def test_image_digest_and_core_file_are_validated_before_run(self):
        for override in (
            {"MOCK_IMAGE_ID": OTHER_IMAGE_ID},
            {"EXPECTED_IMAGE_DIGEST": "not-a-digest"},
            {"FLARE_CORE_REL": "missing/model.safetensors"},
        ):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tools = self.make_tools(root)
                env = self.environment(root, tools)
                env.update(override)
                result = run_bash(SCRIPT, env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(tools[1].exists())


if __name__ == "__main__":
    unittest.main()
