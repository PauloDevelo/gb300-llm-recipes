#!/usr/bin/env python3
"""Monitor the TTGAI Mistral lane boot and enforce KV, OOM, and swap requirements."""

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
for import_path in (ROOT, SCRIPT_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from shared.python.lifecycle import LifecycleError
from boot_policy import assess_boot, parse_kv_tokens
from shared.python.openai_client import APIError, request_json
from shared.python.evidence import StrictJsonError, strict_json_dumps
from shared.python.preflight import parse_meminfo, swap_used_mib


def _require_finite(**values: float) -> None:
    for name, value in values.items():
        try:
            valid = (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value)
            )
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise LifecycleError(f"{name} must be finite")


def _container_state(runner, container_name: str) -> tuple[str, bool]:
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
    except (subprocess.SubprocessError, OSError):
        raise LifecycleError("docker inspect failed") from None
    if result.returncode != 0:
        raise LifecycleError("docker inspect failed")
    parts = (result.stdout or "").strip().split(maxsplit=1)
    if len(parts) != 2:
        raise LifecycleError("unexpected docker inspect output")
    return parts[0], parts[1].lower() == "true"


def _container_logs(runner, container_name: str) -> str:
    try:
        result = runner(
            ["docker", "logs", container_name],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        raise LifecycleError("docker logs failed") from None
    if result.returncode != 0:
        raise LifecycleError("docker logs failed")
    return (result.stdout or "") + (result.stderr or "")


def _health(port: int) -> bool:
    try:
        response = request_json(f"http://127.0.0.1:{port}", "/health", timeout=5)
        return response.status == 200
    except APIError:
        return False


def _swap_used() -> float:
    return swap_used_mib(parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8")))


def evaluate_once(
    *,
    container_name: str,
    port: int,
    baseline_swap_mib: float,
    target: int,
    rollback_below: int,
    max_swap_growth_mib: float,
    runner=subprocess.run,
    health_check=None,
    swap_reader=None,
) -> dict | None:
    _require_finite(
        baseline_swap_mib=baseline_swap_mib,
        target=target,
        rollback_below=rollback_below,
        max_swap_growth_mib=max_swap_growth_mib,
    )
    health_check = health_check or (lambda: _health(port))
    swap_reader = swap_reader or _swap_used
    container_status, oom_killed = _container_state(runner, container_name)
    swap_growth = swap_reader() - baseline_swap_mib
    _require_finite(swap_growth_mib=swap_growth)

    if container_status != "running" or oom_killed or swap_growth > max_swap_growth_mib:
        report = assess_boot(
            container_status,
            oom_killed,
            swap_growth,
            None,
            target=target,
            rollback_below=rollback_below,
            max_swap_growth_mib=max_swap_growth_mib,
        )
        report.update(
            {"container_status": container_status, "swap_growth_mib": swap_growth}
        )
        return report
    if not health_check():
        return None

    try:
        kv_tokens = parse_kv_tokens(_container_logs(runner, container_name))
    except LifecycleError:
        kv_tokens = None
    report = assess_boot(
        container_status,
        oom_killed,
        swap_growth,
        kv_tokens,
        target=target,
        rollback_below=rollback_below,
        max_swap_growth_mib=max_swap_growth_mib,
    )
    report.update(
        {"container_status": container_status, "swap_growth_mib": swap_growth}
    )
    return report


def run_monitor(
    *,
    container_name: str,
    port: int,
    baseline_swap_mib: float,
    timeout_s: float,
    interval_s: float,
    target: int,
    rollback_below: int,
    max_swap_growth_mib: float,
    runner=subprocess.run,
    health_check=None,
    swap_reader=None,
    clock=time.perf_counter,
    sleeper=time.sleep,
) -> dict:
    _require_finite(
        baseline_swap_mib=baseline_swap_mib,
        timeout_s=timeout_s,
        interval_s=interval_s,
        target=target,
        rollback_below=rollback_below,
        max_swap_growth_mib=max_swap_growth_mib,
    )
    if timeout_s < 0 or interval_s <= 0:
        raise LifecycleError(
            "monitor timeout and interval must be finite, with a positive interval"
        )
    started = clock()
    while True:
        report = evaluate_once(
            container_name=container_name,
            port=port,
            baseline_swap_mib=baseline_swap_mib,
            target=target,
            rollback_below=rollback_below,
            max_swap_growth_mib=max_swap_growth_mib,
            runner=runner,
            health_check=health_check,
            swap_reader=swap_reader,
        )
        if report is not None:
            report["elapsed_s"] = clock() - started
            return report
        if clock() - started >= timeout_s:
            growth = (swap_reader or _swap_used)() - baseline_swap_mib
            report = assess_boot(
                "running",
                False,
                growth,
                None,
                target=target,
                rollback_below=rollback_below,
                max_swap_growth_mib=max_swap_growth_mib,
            )
            report["errors"].append(f"boot timeout after {timeout_s} seconds")
            report["status"] = "failed"
            report["ok"] = False
            report.update(
                {
                    "container_status": "running",
                    "swap_growth_mib": growth,
                    "elapsed_s": clock() - started,
                }
            )
            return report
        sleeper(interval_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container-name", default="mistral5-vllm-ttgai")
    parser.add_argument("--port", type=int, default=30006)
    parser.add_argument("--baseline-swap-mib", type=float, required=True)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--target", type=int, default=2500000)
    parser.add_argument("--rollback-below", type=int, default=1500000)
    parser.add_argument("--max-swap-growth-mib", type=float, default=1024)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    try:
        report = run_monitor(
            container_name=args.container_name,
            port=args.port,
            baseline_swap_mib=args.baseline_swap_mib,
            timeout_s=args.timeout,
            interval_s=args.interval,
            target=args.target,
            rollback_below=args.rollback_below,
            max_swap_growth_mib=args.max_swap_growth_mib,
        )
    except (OSError, LifecycleError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    for warning in report["warnings"]:
        print(f"WARNING {warning}", file=sys.stderr)
    for error in report["errors"]:
        print(f"ERROR {error}", file=sys.stderr)
    print(f"RESULT status={report['status']} kv_tokens={report['kv_tokens']}")
    if args.json_out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
