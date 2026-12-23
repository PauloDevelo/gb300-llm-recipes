#!/usr/bin/env python3
"""Wait for a Flare container to become healthy and record boot checks."""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps
from shared.python.openai_client import APIError, request_json
from shared.python.preflight import parse_meminfo, swap_used_mib


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def container_state(container_name: str, *, runner=subprocess.run) -> tuple[str, bool]:
    try:
        result = runner(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.Status}} {{.State.OOMKilled}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("docker inspect failed") from exc
    if result.returncode != 0:
        raise RuntimeError("docker inspect failed")
    parts = (result.stdout or "").strip().split(maxsplit=1)
    if len(parts) != 2:
        raise RuntimeError("unexpected docker inspect output")
    return parts[0], parts[1].lower() == "true"


def health_status(port: int, *, timeout: float = 5) -> str | None:
    try:
        response = request_json(f"http://127.0.0.1:{port}", "/health", timeout=timeout)
    except APIError:
        return None
    if response.status != 200 or not isinstance(response.body, dict):
        return None
    status = response.body.get("status")
    return status if isinstance(status, str) else None


def swap_used() -> float:
    try:
        meminfo = parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
        return swap_used_mib(meminfo)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("cannot read host swap usage") from exc


def wait_for_boot(
    *,
    container_name: str,
    port: int,
    timeout_s: float,
    interval_s: float,
    baseline_swap_mib: float,
    max_swap_growth_mib: float = 1024.0,
    runner=subprocess.run,
    state_reader=None,
    health_probe=None,
    swap_reader=None,
) -> dict:
    _finite(timeout_s, "timeout")
    _finite(interval_s, "interval")
    _finite(baseline_swap_mib, "baseline_swap_mib")
    _finite(max_swap_growth_mib, "max_swap_growth_mib")
    if timeout_s <= 0 or interval_s <= 0:
        raise ValueError("timeout and interval must be positive")
    state_reader = state_reader or (lambda: container_state(container_name, runner=runner))
    health_probe = health_probe or (lambda: health_status(port))
    swap_reader = swap_reader or swap_used
    started = time.monotonic()
    health = None
    status = None
    oom = False
    while True:
        status, oom = state_reader()
        if status != "running" or oom:
            raise RuntimeError(f"container state is {status}, oom_killed={oom}")
        health = health_probe()
        if health == "ok":
            break
        if health not in (None, "sleeping"):
            raise RuntimeError(f"unexpected health status: {health!r}")
        if time.monotonic() - started >= timeout_s:
            raise TimeoutError(f"container did not become healthy within {timeout_s:.1f}s")
        time.sleep(interval_s)
    waited = time.monotonic() - started
    swap_growth = float(swap_reader()) - baseline_swap_mib
    if not math.isfinite(swap_growth):
        raise RuntimeError("non-finite swap growth")
    if swap_growth > max_swap_growth_mib:
        raise RuntimeError(
            f"swap growth {swap_growth:.1f} MiB exceeds {max_swap_growth_mib:.1f} MiB"
        )
    return {
        "ok": True,
        "container_name": container_name,
        "port": port,
        "container_status": status,
        "health_status": health,
        "waited_s": round(waited, 3),
        "baseline_swap_mib": round(baseline_swap_mib, 2),
        "swap_growth_mib": round(swap_growth, 2),
        "max_swap_growth_mib": max_swap_growth_mib,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container-name", required=True)
    parser.add_argument("--port", type=int, default=30006)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--interval", type=float, default=2)
    parser.add_argument("--baseline-swap-mib", type=float)
    parser.add_argument("--max-swap-growth-mib", type=float, default=1024)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        baseline = args.baseline_swap_mib if args.baseline_swap_mib is not None else swap_used()
        report = wait_for_boot(
            container_name=args.container_name,
            port=args.port,
            timeout_s=args.timeout,
            interval_s=args.interval,
            baseline_swap_mib=baseline,
            max_swap_growth_mib=args.max_swap_growth_mib,
        )
    except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 1
    print(f"OK health={report['health_status']} waited_s={report['waited_s']}")
    if args.out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
