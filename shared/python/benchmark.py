"""Concurrent benchmark trials with raw timing and acceptance evidence."""

import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class Measurement:
    trial: int
    index: int
    ttft_s: float
    total_s: float
    prompt_tokens: int
    completion_tokens: int
    accepted_draft_tokens: int | None = None
    draft_tokens: int | None = None
    verified_tokens: int | None = None
    spec_steps: int | None = None
    acceptance_histogram: tuple[int, ...] | None = None
    nonce: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    chunk_timestamps: tuple[float, ...] = ()
    content_missing: bool = False


def cached_tokens_from_usage(usage: Any) -> int | None:
    """Read prompt_tokens_details.cached_tokens or return None when absent."""

    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise ValueError("usage must be an object")
    details = usage.get("prompt_tokens_details")
    if details is None:
        return None
    if not isinstance(details, dict):
        raise ValueError("prompt_tokens_details must be an object")
    value = details.get("cached_tokens")
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("cached_tokens must be a non-negative integer or null")
    return value


def _value(measurement: Any, attribute: str) -> Any:
    if isinstance(measurement, Measurement):
        return getattr(measurement, attribute)
    return measurement[attribute]


def _total(measurements: list[Any], attribute: str) -> int | None:
    values = [_value(measurement, attribute) for measurement in measurements]
    if any(value is None for value in values):
        return None
    return sum(values)


def _ratio(numerator: int | None, denominator: int | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return round(numerator / denominator, 6)


def _histogram(measurements: list[Any]) -> list[int] | None:
    histograms = [_value(measurement, "acceptance_histogram") for measurement in measurements]
    if any(histogram is None for histogram in histograms):
        return None
    lengths = {len(histogram) for histogram in histograms}
    if len(lengths) != 1:
        return None
    return [sum(values) for values in zip(*histograms)]


def _intervals(measurement: Any) -> list[float]:
    timestamps = _value(measurement, "chunk_timestamps")
    if any(not math.isfinite(value) for value in timestamps):
        raise ValueError("chunk timestamps must be finite")
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError("chunk timestamps must be nondecreasing")
    return [later - earlier for earlier, later in zip(timestamps, timestamps[1:])]


def _validate_timing(measurements: list[Any]) -> None:
    for measurement in measurements:
        content_missing = _value(measurement, "content_missing")
        if not isinstance(content_missing, bool):
            raise ValueError("content_missing must be a boolean")
        ttft = _value(measurement, "ttft_s")
        total = _value(measurement, "total_s")
        if not math.isfinite(ttft) or not math.isfinite(total):
            raise ValueError("request timing must be finite")
        if ttft < 0 or total < ttft:
            raise ValueError("request timing is inconsistent")
        trial = _value(measurement, "trial")
        index = _value(measurement, "index")
        if not isinstance(trial, int) or isinstance(trial, bool):
            raise ValueError("trial must be an integer")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("index must be a non-negative integer")
        for attribute in (
            "prompt_tokens",
            "completion_tokens",
            "accepted_draft_tokens",
            "draft_tokens",
            "verified_tokens",
            "spec_steps",
        ):
            value = _value(measurement, attribute)
            if value is None and attribute not in ("prompt_tokens", "completion_tokens"):
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{attribute} must be a non-negative integer or null")
        histogram = _value(measurement, "acceptance_histogram")
        if histogram is not None and (
            not isinstance(histogram, (list, tuple))
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in histogram
            )
        ):
            raise ValueError("acceptance_histogram must contain non-negative integers")


def _summarize_measurements(measurements: list[Any]) -> dict[str, Any]:
    _validate_timing(measurements)
    accepted = _total(measurements, "accepted_draft_tokens")
    draft = _total(measurements, "draft_tokens")
    verified = _total(measurements, "verified_tokens")
    steps = _total(measurements, "spec_steps")
    cached_values = [
        cached_tokens_from_usage(_value(measurement, "usage"))
        for measurement in measurements
    ]
    cached_complete = all(value is not None for value in cached_values)
    cached_total = sum(cached_values) if cached_complete else None
    cached_p50 = statistics.median(cached_values) if cached_complete else None
    histogram = _histogram(measurements)
    per_position_acceptance = None
    if histogram is not None:
        histogram_steps = sum(histogram)
        if histogram_steps > 0:
            running = 0
            positions = []
            for count in reversed(histogram[1:]):
                running += count
                positions.append(running)
            positions.reverse()
            per_position_acceptance = [
                round(count / histogram_steps, 6) for count in positions
            ]
    accepted_per_step = (
        round(accepted / steps, 6)
        if accepted is not None and steps is not None and steps > 0
        else None
    )
    accepted_output_per_step = (
        round((accepted + steps) / steps, 6)
        if accepted is not None and steps is not None and steps > 0
        else None
    )
    intervals = [interval for measurement in measurements for interval in _intervals(measurement)]
    per_request_medians = []
    for measurement in measurements:
        request_intervals = _intervals(measurement)
        if request_intervals:
            per_request_medians.append(statistics.median(request_intervals))
    median_tpot = (
        round(statistics.median(per_request_medians), 6)
        if per_request_medians
        else None
    )
    return {
        "request_count": len(measurements),
        "total_completion_tokens": _total(measurements, "completion_tokens"),
        "total_accepted_draft_tokens": accepted,
        "total_draft_tokens": draft,
        "total_verified_tokens": verified,
        "total_spec_steps": steps,
        "draft_acceptance_rate": _ratio(accepted, draft),
        "mean_acceptance_length": (
            round(1 + accepted / steps, 6)
            if accepted is not None and steps is not None and steps > 0
            else None
        ),
        "acceptance_histogram": histogram,
        "per_position_acceptance": per_position_acceptance,
        "accepted_draft_tokens_per_spec_step": accepted_per_step,
        "accepted_output_tokens_per_step": accepted_output_per_step,
        "cached_tokens_total": cached_total,
        "cached_tokens_p50": cached_p50,
        "missing_content_requests": sum(
            1 for measurement in measurements if _value(measurement, "content_missing")
        ),
        "median_ttft_s": round(
            statistics.median(_value(measurement, "ttft_s") for measurement in measurements),
            6,
        ),
        "median_total_s": round(
            statistics.median(_value(measurement, "total_s") for measurement in measurements),
            6,
        ),
        "median_itl_s": round(statistics.median(intervals), 6) if intervals else None,
        "median_tpot_s": median_tpot,
        "median_decode_tok_per_s": (
            round(1 / median_tpot, 6) if median_tpot and median_tpot > 0 else None
        ),
    }


def summarize_trial(
    trial: int,
    wall_s: float,
    measurements: list[Measurement],
    *,
    warmup: bool = False,
) -> dict[str, Any]:
    """Summarize one wall-clock trial without hiding its raw requests."""

    if wall_s <= 0 or not math.isfinite(wall_s):
        raise ValueError("trial wall time must be positive and finite")
    if not measurements:
        raise ValueError("trial requires at least one measurement")
    report = _summarize_measurements(measurements)
    completion = report["total_completion_tokens"]
    report.update(
        {
            "trial": trial,
            "warmup": warmup,
            "wall_s": wall_s,
            "aggregate_completion_tok_per_s": round(completion / wall_s, 6),
            "measurements": [asdict(measurement) for measurement in measurements],
        }
    )
    return report


def _summarize_cell(trials: list[dict[str, Any]]) -> dict[str, Any]:
    measurements = [
        measurement
        for trial in trials
        for measurement in trial["measurements"]
    ]
    report = _summarize_measurements(measurements)
    report.update(
        {
            "wall_s": round(sum(trial["wall_s"] for trial in trials), 6),
            "median_aggregate_completion_tok_per_s": round(
                statistics.median(
                    trial["aggregate_completion_tok_per_s"] for trial in trials
                ),
                6,
            ),
        }
    )
    return report


def run_cell(
    request_one: Callable[[int, int, bool], Measurement],
    concurrency: int,
    *,
    repetitions: int = 3,
    warmup: int = 1,
) -> dict[str, Any]:
    """Run warm-up and measured trials at one concurrency level."""

    if any(
        not isinstance(value, int) or isinstance(value, bool)
        for value in (concurrency, repetitions, warmup)
    ):
        raise ValueError("concurrency, repetitions, and warmup must be integers")
    if concurrency < 1 or repetitions < 1 or warmup < 0:
        raise ValueError("concurrency and repetitions must be positive, warmup non-negative")

    def execute(trial: int, is_warmup: bool) -> dict[str, Any]:
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            measurements = list(
                executor.map(
                    lambda index: request_one(trial, index, is_warmup),
                    range(concurrency),
                )
            )
        wall_s = time.perf_counter() - started
        return summarize_trial(trial, wall_s, measurements, warmup=is_warmup)

    warmup_trials = [execute(-(index + 1), True) for index in range(warmup)]
    trials = [execute(index, False) for index in range(repetitions)]
    return {
        "concurrency": concurrency,
        "warmup_trials": warmup_trials,
        "trials": trials,
        "summary": _summarize_cell(trials),
    }
