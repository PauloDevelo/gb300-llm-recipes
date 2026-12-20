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
SCRIPT = RECIPE / "scripts" / "start.sh"
VALID_IMAGE_ID = "sha256:" + "0123456789abcdef" * 4
OTHER_IMAGE_ID = "sha256:" + "fedcba9876543210" * 4


class StartScriptTests(unittest.TestCase):
    def make_tools(self, root: Path):
        calls = root / "docker-calls.txt"
        run_args = root / "docker-run-args.txt"
        python_args = root / "python-args.txt"
        docker = root / "docker"
        write_lf(
            docker,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${DOCKER_CALLS_FILE}"
if [[ $1 == image && $2 == inspect ]]; then
    printf '%s\n' "${MOCK_IMAGE_ID}"
    exit "${DOCKER_IMAGE_INSPECT_EXIT:-0}"
fi
if [[ $1 == inspect ]]; then
    if [[ ${2:-} == --format ]]; then
        printf '%s\n' "${MOCK_CONTAINER_IMAGE_ID}"
    fi
    exit "${DOCKER_INSPECT_EXIT:-1}"
fi
if [[ $1 == run ]]; then
    printf '%s\n' "$@" > "${DOCKER_RUN_ARGS_FILE}"
fi
exit 0
""",
        )
        python = root / "python"
        write_lf(
            python,
            """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${PYTHON_ARGS_FILE}"
case "$1" in
    *container_identity.py) exit "${IDENTITY_EXIT_CODE:-0}" ;;
    *preflight.py) exit "${PREFLIGHT_EXIT_CODE:-0}" ;;
    *boot_monitor.py) exit "${PYTHON_EXIT_CODE:-0}" ;;
esac
exit 0
""",
        )
        docker.chmod(0o755)
        python.chmod(0o755)
        return calls, run_args, python_args, python

    def make_awk(self, root: Path):
        awk = root / "awk"
        write_lf(
            awk,
            """#!/usr/bin/env bash
printf 'awk\n' >> "${DOCKER_CALLS_FILE}"
if [[ -f "${AWK_SECOND_FILE}" ]]; then
    echo 200
else
    touch "${AWK_SECOND_FILE}"
    echo 100
fi
""",
        )
        awk.chmod(0o755)
        return awk

    def environment(self, root: Path, python: Path, calls: Path, run_args: Path, python_args: Path):
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{root.as_posix()}:/usr/bin:/bin",
                "DOCKER_CALLS_FILE": calls.as_posix(),
                "DOCKER_RUN_ARGS_FILE": run_args.as_posix(),
                "PYTHON_ARGS_FILE": python_args.as_posix(),
                "PYTHON": python.as_posix(),
                "MODEL": (root / "model").as_posix(),
                "CACHE_DIR": (root / "cache").as_posix(),
                "MISTRAL5_GPU_DEV": "GPU-dummy",
                "EXPECTED_IMAGE_DIGEST": VALID_IMAGE_ID,
                "MOCK_IMAGE_ID": VALID_IMAGE_ID,
                "MOCK_CONTAINER_IMAGE_ID": VALID_IMAGE_ID,
                "SWAP_BASELINE_MIB": "100",
            }
        )
        (root / "model").mkdir(exist_ok=True)
        return env

    def test_help_and_private_default_scan(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        self.assertNotIn(b"\r", SCRIPT.read_bytes())
        result = run_bash(SCRIPT, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        content = SCRIPT.read_text(encoding="utf-8")
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-" + "d1a4725b"):
            self.assertNotIn(marker, content)

    def test_required_host_values_are_enforced(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            for name in ("MODEL", "CACHE_DIR", "MISTRAL5_GPU_DEV"):
                env.pop(name)
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MODEL", result.stderr)
            self.assertIn("CACHE_DIR", result.stderr)
            self.assertIn("MISTRAL5_GPU_DEV", result.stderr)

    def test_start_constructs_safe_run_and_invokes_monitor(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = run_args.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[0], "run")
            self.assertIn("device=GPU-dummy", args)
            self.assertIn("CUDA_VISIBLE_DEVICES=GPU-dummy", args)
            self.assertIn("NVIDIA_VISIBLE_DEVICES=GPU-dummy", args)
            self.assertIn("1048576", args)
            self.assertIn("128", args)
            self.assertIn("8192", args)
            self.assertEqual(args[args.index("--max-num-seqs") + 1], "128")
            self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "8192")
            self.assertEqual(args[args.index("--cpu-offload-gb") + 1], "0")
            self.assertIn('{"max_cudagraph_capture_size":512}', args)
            self.assertIn("--enable-prompt-tokens-details", args)
            self.assertIn('{"method":"mtp","num_speculative_tokens":3}', args)
            self.assertNotIn("--cpu-offload-params", args)
            self.assertNotIn("--enforce-eager", args)
            self.assertNotIn("--gpu-memory-utilization", args)
            monitor = python_args.read_text(encoding="utf-8")
            self.assertIn("boot_monitor.py", monitor)
            self.assertIn("--baseline-swap-mib", monitor)
            self.assertIn("2500000", monitor)
            self.assertIn("1500000", monitor)

    def test_spec_metrics_are_opt_in_and_validated(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["SPEC_METRICS"] = "summary"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = run_args.read_text(encoding="utf-8")
            self.assertIn("--per-request-spec-decode-metrics", args)
            self.assertIn("summary", args)
            env["SPEC_METRICS"] = "invalid"
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)

    def test_monitor_failure_stops_new_container(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["PYTHON_EXIT_CODE"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("stop", calls.read_text(encoding="utf-8"))

    def test_swap_baseline_precedes_docker_run(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            awk = self.make_awk(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["AWK"] = awk.as_posix()
            env.pop("SWAP_BASELINE_MIB")
            env["AWK_SECOND_FILE"] = (root / "awk-called").as_posix()
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = calls.read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum(line == "awk" for line in lines), 1, (result.stdout, result.stderr, lines))
            run_index = next(i for i, line in enumerate(lines) if line.startswith("run "))
            self.assertLess(lines.index("awk"), run_index)
            self.assertIn("100", python_args.read_text(encoding="utf-8"))

    def test_swap_baseline_precedes_docker_start(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            awk = self.make_awk(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["AWK"] = awk.as_posix()
            env.pop("SWAP_BASELINE_MIB")
            env["AWK_SECOND_FILE"] = (root / "awk-called").as_posix()
            env["DOCKER_INSPECT_EXIT"] = "0"
            env["ALLOW_EXISTING"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            lines = calls.read_text(encoding="utf-8").splitlines()
            self.assertEqual(sum(line == "awk" for line in lines), 1, (result.stdout, result.stderr, lines))
            start_index = next(i for i, line in enumerate(lines) if line.startswith("start "))
            self.assertLess(lines.index("awk"), start_index)
            self.assertIn("100", python_args.read_text(encoding="utf-8"))

    def test_image_digest_is_required_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env.pop("EXPECTED_IMAGE_DIGEST")
            missing = run_bash(SCRIPT, env=env)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("EXPECTED_IMAGE_DIGEST", missing.stderr)
            env["EXPECTED_IMAGE_DIGEST"] = "not-a-digest"
            invalid = run_bash(SCRIPT, env=env)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertFalse(run_args.exists())

    def test_image_mismatch_stops_before_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["MOCK_IMAGE_ID"] = OTHER_IMAGE_ID
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(" run ", calls.read_text(encoding="utf-8"))

    def test_existing_container_mismatch_stops_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["DOCKER_INSPECT_EXIT"] = "0"
            env["ALLOW_EXISTING"] = "1"
            env["MOCK_CONTAINER_IMAGE_ID"] = OTHER_IMAGE_ID
            env["IDENTITY_EXIT_CODE"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("start", calls.read_text(encoding="utf-8"))

    def test_recreate_verifies_replacement_image_before_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["DOCKER_INSPECT_EXIT"] = "0"
            env["RECREATE"] = "1"
            env["MOCK_IMAGE_ID"] = OTHER_IMAGE_ID
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            lines = calls.read_text(encoding="utf-8").splitlines()
            self.assertFalse(
                any(line.startswith(("stop ", "rm ")) for line in lines),
                lines,
            )

    def test_existing_container_verifies_preflight_and_identity_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["DOCKER_INSPECT_EXIT"] = "0"
            env["ALLOW_EXISTING"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            python_calls = python_args.read_text(encoding="utf-8")
            self.assertIn("preflight.py", python_calls)
            self.assertIn("container_identity.py", python_calls)
            self.assertLess(
                python_calls.index("preflight.py"),
                python_calls.index("container_identity.py"),
            )
            self.assertLess(
                python_calls.index("container_identity.py"),
                python_calls.index("boot_monitor.py"),
            )
            self.assertIn("start", calls.read_text(encoding="utf-8"))

    def test_preflight_failure_stops_existing_container(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["DOCKER_INSPECT_EXIT"] = "0"
            env["ALLOW_EXISTING"] = "1"
            env["PREFLIGHT_EXIT_CODE"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("start", calls.read_text(encoding="utf-8"))

    def test_new_container_uses_immutable_image_and_verifies_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = run_args.read_text(encoding="utf-8").splitlines()
            self.assertIn(VALID_IMAGE_ID, args)
            self.assertNotIn("mistral5-vllm:ttgai-16916ca", args)
            python_calls = python_args.read_text(encoding="utf-8")
            self.assertLess(
                python_calls.index("container_identity.py"),
                python_calls.index("boot_monitor.py"),
            )

    def test_identity_failure_stops_new_container_before_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["IDENTITY_EXIT_CODE"] = "1"
            result = run_bash(SCRIPT, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertIn("stop", calls.read_text(encoding="utf-8"))
            self.assertNotIn("boot_monitor.py", python_args.read_text(encoding="utf-8"))

    def test_existing_container_requires_explicit_choice(self):
        self.assertTrue(SCRIPT.is_file(), "start script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls, run_args, python_args, python = self.make_tools(root)
            env = self.environment(root, python, calls, run_args, python_args)
            env["DOCKER_INSPECT_EXIT"] = "0"
            blocked = run_bash(SCRIPT, env=env)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertNotIn(" run ", calls.read_text(encoding="utf-8"))
            env["ALLOW_EXISTING"] = "1"
            allowed = run_bash(SCRIPT, env=env)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertIn("start", calls.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
