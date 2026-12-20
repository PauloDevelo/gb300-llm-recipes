import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.tests.script_fixtures import run_bash, write_lf

RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
STOP = RECIPE / "scripts" / "stop.sh"
ROLLBACK = RECIPE / "scripts" / "rollback.sh"
WAIT = RECIPE / "scripts" / "wait_for_release.py"


class StopRollbackTests(unittest.TestCase):
    def make_tools(self, root: Path):
        calls = root / "calls.txt"
        python_args = root / "python-args.txt"
        docker = root / "docker"
        write_lf(
            docker,
            "#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"${DOCKER_CALLS_FILE}\"\nexit 0\n",
        )
        python = root / "python"
        write_lf(
            python,
            "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"${PYTHON_ARGS_FILE}\"\nexit \"${PYTHON_EXIT_CODE:-0}\"\n",
        )
        docker.chmod(0o755)
        python.chmod(0o755)
        env = os.environ.copy()
        env.update(
            {
                "PATH": f"{root.as_posix()}:/usr/bin:/bin",
                "DOCKER_CALLS_FILE": calls.as_posix(),
                "PYTHON_ARGS_FILE": python_args.as_posix(),
                "PYTHON": python.as_posix(),
                "NAME": "test-lane",
            }
        )
        return env, calls, python_args

    def test_stop_script_stops_and_optionally_removes(self):
        self.assertTrue(STOP.is_file(), "stop script is missing")
        self.assertNotIn(b"\r", STOP.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, calls, _ = self.make_tools(root)
            env["REMOVE"] = "1"
            result = run_bash(STOP, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            content = calls.read_text(encoding="utf-8")
            self.assertIn("stop -t 120 test-lane", content)
            self.assertIn("rm test-lane", content)

    def test_rollback_requires_gpu_uuid(self):
        self.assertTrue(ROLLBACK.is_file(), "rollback script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, calls, _ = self.make_tools(root)
            result = run_bash(ROLLBACK, env=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("MISTRAL5_GPU_DEV", result.stderr)
            self.assertFalse(calls.exists())

    def test_rollback_waits_for_release_without_relaunch(self):
        self.assertTrue(ROLLBACK.is_file(), "rollback script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, calls, python_args = self.make_tools(root)
            env.update(
                {
                    "MISTRAL5_GPU_DEV": "GPU-dummy",
                    "MIN_FREE_MIB": "250000",
                    "REMOVE": "1",
                }
            )
            result = run_bash(ROLLBACK, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            monitor = python_args.read_text(encoding="utf-8")
            self.assertIn("wait_for_release.py", monitor)
            self.assertIn("250000", monitor)
            content = calls.read_text(encoding="utf-8")
            self.assertIn("stop", content)
            self.assertIn("rm test-lane", content)
            self.assertNotIn(" run ", content)
            self.assertNotIn(" start ", content)

    def test_release_failure_does_not_relaunch(self):
        self.assertTrue(ROLLBACK.is_file(), "rollback script is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env, calls, _ = self.make_tools(root)
            env["MISTRAL5_GPU_DEV"] = "GPU-dummy"
            env["PYTHON_EXIT_CODE"] = "1"
            result = run_bash(ROLLBACK, env=env)
            self.assertEqual(result.returncode, 1)
            content = calls.read_text(encoding="utf-8")
            self.assertNotIn(" run ", content)
            self.assertNotIn(" start ", content)

    def test_wait_for_release_parses_memory_and_bounds_queries(self):
        self.assertTrue(WAIT.is_file(), "release helper is missing")
        spec = importlib.util.spec_from_file_location("wait_for_release", WAIT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.parse_free_mib("250703\n"), 250703.0)
        calls = []

        def runner(command, **kwargs):
            calls.append(command)
            return module.subprocess.CompletedProcess(
                command, 0, stdout="250703\n", stderr=""
            )

        sample = module.free_memory_sampler("GPU-dummy", runner=runner)
        self.assertEqual(sample(), 250703.0)
        self.assertIn("--id=GPU-dummy", calls[0])
        self.assertIn("--query-gpu=memory.free", calls[0])
    def test_nonfinite_and_timeout_errors_are_credential_safe(self):
        self.assertTrue(WAIT.is_file(), "release helper is missing")
        spec = importlib.util.spec_from_file_location("wait_for_release", WAIT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for value in ("nan", "inf", "-inf"):
            with self.assertRaises(module.LifecycleError):
                module.parse_free_mib(value)

        def runner(command, **kwargs):
            raise subprocess.TimeoutExpired(cmd=command, timeout=20)

        sample = module.free_memory_sampler("GPU-dummy", runner=runner)
        with self.assertRaises(module.LifecycleError) as caught:
            sample()
        self.assertNotIn("GPU-dummy", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
