"""Mistral-specific startup-log parsing and boot acceptance policy."""

import math
import re

from shared.python.lifecycle import LifecycleError

_KV_MARKER = "GPU KV cache size"
_COUNT = r"(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)"
_DECIMAL = r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_KV_RECORD = re.compile(
    rf"^\(EngineCore pid=\d+\) INFO \d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}} "
    rf"\[kv_cache_utils\.py:\d+\] GPU KV cache size: ({_COUNT}) tokens, "
    rf"Maximum concurrency for ({_COUNT}) tokens per request: ({_DECIMAL})x$"
)


def parse_kv_metric(log_text: str) -> dict:
    candidates = [
        line.strip()
        for line in log_text.splitlines()
        if _KV_MARKER in line
    ]
    if len(candidates) != 1:
        raise LifecycleError("expected exactly one unambiguous GPU KV cache metric")
    match = _KV_RECORD.fullmatch(candidates[0])
    if match is None:
        raise LifecycleError("GPU KV cache metric has an invalid format")
    try:
        tokens = int(match.group(1).replace(",", ""))
        context_tokens = int(match.group(2).replace(",", ""))
        concurrency = float(match.group(3))
    except ValueError as exc:
        raise LifecycleError("GPU KV cache metric has invalid numbers") from exc
    if tokens <= 0 or context_tokens <= 0:
        raise LifecycleError("GPU KV metric counts must be positive")
    if not math.isfinite(concurrency) or concurrency <= 0:
        raise LifecycleError("GPU KV concurrency must be finite and positive")
    return {
        "kv_tokens": tokens,
        "context_tokens": context_tokens,
        "concurrency": concurrency,
    }


def parse_kv_tokens(log_text: str) -> int:
    return parse_kv_metric(log_text)["kv_tokens"]


def assess_boot(
    container_status: str,
    oom_killed: bool,
    swap_growth_mib: float,
    kv_tokens: int | None,
    *,
    target: int = 2500000,
    rollback_below: int = 1500000,
    max_swap_growth_mib: float = 1024,
) -> dict:
    numeric_inputs = {
        "swap_growth_mib": swap_growth_mib,
        "target": target,
        "rollback_below": rollback_below,
        "max_swap_growth_mib": max_swap_growth_mib,
    }
    for name, value in numeric_inputs.items():
        if not math.isfinite(value):
            raise LifecycleError(f"{name} must be finite")
    if target <= 0 or rollback_below <= 0 or rollback_below >= target:
        raise LifecycleError("KV target and rollback floor are inconsistent")
    if max_swap_growth_mib < 0:
        raise LifecycleError("max_swap_growth_mib must not be negative")
    if kv_tokens is not None and (
        not isinstance(kv_tokens, int)
        or isinstance(kv_tokens, bool)
        or not math.isfinite(kv_tokens)
        or kv_tokens <= 0
    ):
        raise LifecycleError("kv_tokens must be a positive integer or null")

    errors = []
    warnings = []
    if container_status != "running":
        errors.append(f"container status is {container_status}, not running")
    if oom_killed:
        errors.append("container reported OOMKilled=true")
    if swap_growth_mib > max_swap_growth_mib:
        errors.append(
            f"swap grew by {swap_growth_mib:.2f} MiB, above "
            f"the {max_swap_growth_mib:.2f} MiB limit"
        )
    if kv_tokens is None:
        errors.append("GPU KV cache metric is missing")
    elif kv_tokens < rollback_below:
        errors.append(
            f"KV pool {kv_tokens} is below the rollback floor {rollback_below}"
        )
    elif kv_tokens < target:
        warnings.append(f"KV pool {kv_tokens} is below the target {target}")

    if errors:
        status = "failed"
    elif warnings:
        status = "below_target"
    else:
        status = "healthy"
    return {
        "ok": not errors,
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "kv_tokens": kv_tokens,
    }
