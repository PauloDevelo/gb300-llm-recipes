"""Bash script test helpers. These helpers are test-only."""

import os
import shutil
import subprocess
from pathlib import Path


def bash_executable() -> str:
    candidates = (
        os.environ.get("BASH"),
        r"C:\Program Files\Git\bin\bash.exe",
        "/bin/bash",
        shutil.which("bash"),
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("no bash executable found")


def run_bash(script: Path, *args: str, env: dict[str, str] | None = None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        [bash_executable(), script.as_posix(), *args],
        capture_output=True,
        text=True,
        check=False,
        env=merged,
    )


def write_lf(path: Path, content: str) -> None:
    path.write_bytes(content.encode("utf-8"))
