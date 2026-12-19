"""Generic bounded lifecycle helpers."""

import math
import time
from typing import Callable


class LifecycleError(RuntimeError):
    """Raised when lifecycle evidence is missing or invalid."""


def wait_for_free_memory(
    sampler: Callable[[], float],
    required_mib: float,
    *,
    timeout_s: float = 90,
    interval_s: float = 1,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll until free memory recovers or the bounded timeout expires."""

    if not all(math.isfinite(value) for value in (required_mib, timeout_s, interval_s)):
        raise LifecycleError("memory wait configuration must be finite")
    if required_mib <= 0 or timeout_s < 0 or interval_s <= 0:
        raise ValueError("invalid memory wait configuration")
    started = clock()
    while True:
        free_mib = sampler()
        if not math.isfinite(free_mib):
            raise LifecycleError("free memory reading must be finite")
        if free_mib >= required_mib:
            return True
        if clock() - started >= timeout_s:
            return False
        sleeper(interval_s)
