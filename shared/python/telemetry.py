"""Background GPU telemetry with injectable sampling for tests."""

import csv
import io
import math
import subprocess
import threading
import time
from typing import Any, Callable


class TelemetryError(RuntimeError):
    """Raised when a telemetry sample cannot be collected safely."""


class TelemetryRecorder:
    """Collect dictionary samples on a background thread."""

    def __init__(self, sampler: Callable[[], dict[str, Any]], *, interval: float = 1.0):
        if (
            isinstance(interval, bool)
            or not isinstance(interval, (int, float))
            or not math.isfinite(interval)
            or interval <= 0
        ):
            raise ValueError("telemetry interval must be finite and positive")
        self.sampler = sampler
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self.errors: list[dict[str, str]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self.sampler()
                if not isinstance(sample, dict):
                    raise TelemetryError("sampler must return a dictionary")
                self.samples.append(
                    {
                        "elapsed_s": round(time.perf_counter() - self._started, 6),
                        **sample,
                    }
                )
            except Exception as exc:
                self.errors.append({"error_type": type(exc).__name__})
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("telemetry recorder is already running")
        self._stop.clear()
        self._started = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        if self._thread is None:
            return self.samples
        self._stop.set()
        self._thread.join(timeout=max(15, self.interval * 2))
        if self._thread.is_alive():
            raise TelemetryError("telemetry recorder did not stop")
        return self.samples


class NvidiaSmiSampler:
    """Sample GPU metrics without requesting or retaining GPU UUIDs."""

    FIELDS = (
        "index",
        "name",
        "memory.used",
        "memory.total",
        "utilization.gpu",
        "utilization.memory",
        "clocks.sm",
        "clocks.mem",
        "power.draw",
        "power.limit",
        "temperature.gpu",
        "temperature.memory",
        "clocks_event_reasons.active",
    )
    NUMERIC_FIELDS = frozenset(FIELDS[2:-1])
    OPTIONAL_NUMERIC_FIELDS = frozenset({"temperature.memory"})

    def __init__(self, *, runner: Callable = subprocess.run):
        self.runner = runner

    def __call__(self) -> dict[str, Any]:
        command = [
            "nvidia-smi",
            "--query-gpu=" + ",".join(self.FIELDS),
            "--format=csv,noheader,nounits",
        ]
        try:
            result = self.runner(
                command,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            raise TelemetryError("nvidia-smi query failed") from None
        if result.returncode != 0:
            raise TelemetryError(f"nvidia-smi exited with status {result.returncode}")

        gpus = []
        for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
            if not row:
                continue
            if len(row) != len(self.FIELDS):
                raise TelemetryError("unexpected nvidia-smi column count")
            gpu = {}
            for field, value in zip(self.FIELDS, row):
                value = value.strip()
                if field == "index":
                    gpu[field] = int(value)
                elif field == "name" or field == "clocks_event_reasons.active":
                    gpu[field] = value
                elif field in self.NUMERIC_FIELDS:
                    if value in ("", "N/A", "None"):
                        gpu[field] = None
                        continue
                    try:
                        numeric = float(value)
                    except ValueError:
                        raise TelemetryError("invalid nvidia-smi metric") from None
                    if not math.isfinite(numeric):
                        raise TelemetryError("nvidia-smi metric must be finite")
                    gpu[field] = numeric
            gpus.append(gpu)
        sample = {"gpus": gpus}
        validate_gpu_sample(sample)
        return sample


def validate_gpu_sample(sample: dict[str, Any]) -> None:
    """Require a nonempty inventory and finite required metrics for every GPU."""

    if not isinstance(sample, dict) or not isinstance(sample.get("gpus"), list):
        raise TelemetryError("telemetry sample requires a GPU list")
    gpus = sample["gpus"]
    if not gpus:
        raise TelemetryError("telemetry returned no GPUs")
    indices = set()
    for gpu in gpus:
        if not isinstance(gpu, dict):
            raise TelemetryError("GPU telemetry record must be an object")
        for field in NvidiaSmiSampler.FIELDS:
            if field not in gpu:
                raise TelemetryError(f"missing telemetry field {field}")
        index = gpu["index"]
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise TelemetryError("GPU index must be a non-negative integer")
        if index in indices:
            raise TelemetryError("duplicate GPU index in telemetry sample")
        indices.add(index)
        if not isinstance(gpu["name"], str) or not gpu["name"].strip():
            raise TelemetryError("GPU name must be non-empty")
        for field in NvidiaSmiSampler.NUMERIC_FIELDS:
            value = gpu[field]
            if value is None and field in NvidiaSmiSampler.OPTIONAL_NUMERIC_FIELDS:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise TelemetryError(f"telemetry field {field} must be finite")
        reason = gpu["clocks_event_reasons.active"]
        if not isinstance(reason, str) or not reason.strip():
            raise TelemetryError("clock event reasons must be recorded")


def validate_gpu_samples(samples: list[dict[str, Any]]) -> None:
    if not samples:
        raise TelemetryError("telemetry collection produced no samples")
    for sample in samples:
        validate_gpu_sample(sample)


def telemetry_warnings(samples: list[dict[str, Any]]) -> list[str]:
    """Warn when another GPU may contend for compute or shared power."""

    for sample in samples:
        for gpu in sample.get("gpus", []):
            name = str(gpu.get("name", ""))
            utilization = gpu.get("utilization.gpu")
            if (
                "gb300" not in name.lower()
                and isinstance(utilization, (int, float))
                and utilization > 0
            ):
                return [
                    "Non-GB300 GPU activity was detected. Review compute contention "
                    "and the shared system power budget before comparing trials."
                ]
    return []
