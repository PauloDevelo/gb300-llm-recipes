"""Fail-closed host preflight decisions for GB300 recipes."""

import math
import re
import socket
from typing import Any, Callable


class PreflightError(ValueError):
    """Raised when host state cannot be evaluated safely."""


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def driver_major(version: str) -> int:
    match = re.match(r"^(\d+)(?:\.|$)", version)
    if not match:
        raise PreflightError("invalid NVIDIA driver version")
    return int(match.group(1))


def _parameter(value: str) -> str:
    normalized = value.strip().strip('"')
    return "" if normalized.lower() == "unset" else normalized


def detect_coherency(driver_version: str, parameter: str) -> str:
    major = driver_major(driver_version)
    normalized = _parameter(parameter)
    if major < 610 and normalized == "":
        return "pre-r610-full-coherent"
    if major >= 610 and normalized == "driver":
        return "cdmm"
    raise PreflightError(
        "unsupported driver/coherency combination: "
        f"driver major {major}, parameter {normalized or 'unset'}"
    )


def parse_meminfo(text: str) -> dict[str, int]:
    values = {}
    for match in re.finditer(r"^([A-Za-z_]+):\s+(\d+)\s+kB", text, re.MULTILINE):
        values[match.group(1)] = int(match.group(2))
    return values


def swap_used_mib(meminfo: dict[str, int]) -> float:
    return (meminfo["SwapTotal"] - meminfo["SwapFree"]) / 1024.0


def port_available(port: int, host: str = "0.0.0.0") -> bool:
    if not 1 <= port <= 65535:
        return False
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
        return True
    except OSError:
        return False


def _profile_status(
    recipe: dict[str, Any],
    profile_id: str,
    driver_version: str,
    parameter: str,
) -> tuple[str, str | None]:
    profiles = recipe["hardware"]["coherency_profiles"]
    profile = next((item for item in profiles if item["id"] == profile_id), None)
    if profile is None:
        raise PreflightError(f"recipe has no coherency profile {profile_id}")
    if _parameter(profile["parameter"]) != _parameter(parameter):
        raise PreflightError(f"coherency parameter does not match profile {profile_id}")
    required = str(profile["driver"])
    if required.startswith(">="):
        minimum = int(re.match(r"\D*(\d+)", required).group(1))
        matches = driver_major(driver_version) >= minimum
    else:
        matches = driver_version == required
    if not matches:
        return "unvalidated", f"driver {driver_version} is not the recorded profile driver {required}"
    return profile["status"], None


def evaluate_preflight(
    snapshot: dict[str, Any],
    recipe: dict[str, Any],
    *,
    checkpoint_bytes: int,
    gpu_selector: Callable[[list[dict[str, Any]], str | None], dict[str, Any]] | None = None,
    required_uuid: str | None = None,
    min_available_gib: float,
    min_free_disk_gib: float,
    allow_unvalidated: bool = False,
    allow_existing: bool = False,
    port: int = 30006,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {
        "ok": False,
        "errors": errors,
        "warnings": warnings,
        "profile": None,
        "coherency_status": None,
        "gpu": None,
        "resources": {},
    }

    resources_valid = True
    for name, value in (
        ("min_available_gib", min_available_gib),
        ("min_free_disk_gib", min_free_disk_gib),
    ):
        if not _finite_number(value) or value < 0:
            errors.append(f"{name} must be finite and non-negative")
            resources_valid = False
    if (
        not isinstance(checkpoint_bytes, int)
        or isinstance(checkpoint_bytes, bool)
        or not _finite_number(checkpoint_bytes)
        or checkpoint_bytes <= 0
    ):
        errors.append("checkpoint_bytes must be a positive finite integer")
        resources_valid = False
    if (
        not isinstance(port, int)
        or isinstance(port, bool)
        or not 1 <= port <= 65535
    ):
        errors.append("port must be an integer between 1 and 65535")

    if snapshot.get("system") != "Linux":
        errors.append("system must be Linux")
    if str(snapshot.get("machine", "")).lower() not in ("aarch64", "arm64"):
        errors.append("machine must be aarch64")
    if snapshot.get("page_size") != 65536:
        errors.append("page size must be 65536 bytes for the tested profile")

    driver = str(snapshot.get("driver_version", ""))
    parameter = str(snapshot.get("coherency_parameter", ""))
    try:
        profile_id = detect_coherency(driver, parameter)
        report["profile"] = profile_id
        status, warning = _profile_status(recipe, profile_id, driver, parameter)
        report["coherency_status"] = status
        if warning:
            warnings.append(warning)
        if status == "unvalidated":
            message = f"coherency profile {profile_id} is unvalidated on this driver"
            if allow_unvalidated:
                warnings.append(message + "; proceeding only because approval was explicit")
            else:
                errors.append(message + "; explicit approval is required")
    except PreflightError as exc:
        errors.append(str(exc))

    try:
        if gpu_selector is None:
            raise PreflightError("a recipe GPU selector is required")
        gpu = gpu_selector(snapshot.get("gpus", []), required_uuid)
        report["gpu"] = {
            "name": gpu.get("name"),
            "memory.total": gpu.get("memory.total"),
            "addressing_mode": gpu.get("addressing_mode"),
        }
    except PreflightError as exc:
        errors.append(str(exc))

    if resources_valid:
        try:
            meminfo = snapshot["meminfo"]
            raw_values = (
                meminfo["MemAvailable"],
                meminfo["SwapTotal"],
                meminfo["SwapFree"],
                snapshot["disk_free_bytes"],
            )
            if not all(_finite_number(value) for value in raw_values):
                errors.append("resource snapshot values must be finite")
            else:
                available_gib = meminfo["MemAvailable"] / 1048576.0
                disk_gib = snapshot["disk_free_bytes"] / float(2**30)
                swap_mib = swap_used_mib(meminfo)
                if min(raw_values) < 0 or swap_mib < 0:
                    errors.append("resource snapshot values must be non-negative")
                else:
                    report["resources"] = {
                        "mem_available_gib": round(available_gib, 2),
                        "disk_free_gib": round(disk_gib, 2),
                        "swap_used_mib": round(swap_mib, 2),
                        "checkpoint_gib": round(checkpoint_bytes / float(2**30), 2),
                    }
                    if available_gib < min_available_gib:
                        errors.append(
                            f"insufficient memory: {available_gib:.2f} GiB available, "
                            f"{min_available_gib:.2f} GiB required"
                        )
                    if disk_gib < min_free_disk_gib:
                        errors.append(
                            f"insufficient disk: {disk_gib:.2f} GiB free, "
                            f"{min_free_disk_gib:.2f} GiB required"
                        )
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            errors.append(f"invalid resource snapshot: {type(exc).__name__}")

    if snapshot.get("port_in_use"):
        errors.append(f"port {port} is already in use")
    if snapshot.get("container_exists"):
        if allow_existing:
            warnings.append("container already exists; reuse was explicitly allowed")
        else:
            errors.append("container already exists; ask before stopping or reusing it")

    report["ok"] = not errors
    return report
