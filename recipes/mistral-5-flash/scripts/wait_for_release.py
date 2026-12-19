#!/usr/bin/env python3
"""Wait for GB300 free memory without automatic container relaunch."""

import argparse
import math
import subprocess
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.lifecycle import LifecycleError, wait_for_free_memory


def parse_free_mib(text: str) -> float:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise LifecycleError("expected exactly one GPU memory reading")
    try:
        value = float(lines[0])
    except ValueError as exc:
        raise LifecycleError("invalid GPU memory reading") from exc
    if not math.isfinite(value) or value < 0:
        raise LifecycleError("GPU memory reading must be finite and non-negative")
    return value


def free_memory_sampler(gpu_uuid: str, *, runner=subprocess.run):
    def sample() -> float:
        try:
            result = runner(
                [
                    "nvidia-smi",
                    f"--id={gpu_uuid}",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            raise LifecycleError("nvidia-smi memory query failed") from None
        if result.returncode != 0:
            raise LifecycleError("nvidia-smi memory query failed")
        return parse_free_mib(result.stdout or "")

    return sample


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--min-free-mib", type=float, default=250000)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--interval", type=float, default=1)
    args = parser.parse_args(argv)
    try:
        recovered = wait_for_free_memory(
            free_memory_sampler(args.gpu_uuid),
            args.min_free_mib,
            timeout_s=args.timeout,
            interval_s=args.interval,
        )
    except (OSError, LifecycleError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if not recovered:
        print(
            "ERROR GPU memory did not recover before the timeout. "
            "Automated relaunch is disabled; operator investigation is required.",
            file=sys.stderr,
        )
        return 1
    print("GPU memory recovered. Start the previous lane manually.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
