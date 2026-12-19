"""Evidence sanitization for credentials and private identifiers."""

import ipaddress
import re
from typing import Any, Iterable

from shared.python.detection import (
    ASSIGNMENT_PATTERNS,
    MAC_PATTERNS,
    TOKEN_REPLACEMENTS,
    WINDOWS_HOME_PATTERN,
)

_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]+")
_IPV4 = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
_IPV6 = re.compile(r"(?<![0-9A-Fa-f:])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![0-9A-Fa-f:])")
_UNIX_HOME = re.compile(r"(?<=/home/)[^/\s]+")
_LOCAL_PATH = re.compile(r"/(?:mnt|var/lib|opt/smarthome)/[^\s\"']+")
_SENSITIVE_PARTS = {
    "secret",
    "password",
    "authorization",
    "credential",
    "credentials",
}


def _replace_ipv4(match: re.Match) -> str:
    value = match.group(0)
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return "<redacted-ipv4>"
    if value in ("127.0.0.1", "0.0.0.0"):
        return value
    return "<redacted-ipv4>"


def _replace_ipv6(match: re.Match) -> str:
    value = match.group(0)
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return value
    if address.is_loopback or address.is_unspecified:
        return value
    return "<redacted-ipv6>"


def _redact_assignment(match: re.Match) -> str:
    return match.group("prefix") + "<redacted>"


def _sensitive_key(key: str, value: Any) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
    ordered_parts = normalized.split("_")
    parts = set(ordered_parts)
    if parts & _SENSITIVE_PARTS:
        return True
    if "token" in parts:
        numeric_count = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and bool(parts & {"count", "total", "num", "length"})
        )
        return not numeric_count
    return len(ordered_parts) > 1 and ordered_parts[-1] in {"key", "token", "secret"}


def _replace_windows_home(match: re.Match) -> str:
    value = match.group(0)
    drive = value[0]
    folder = "Users" if "\\users\\" in value.lower() else "workspaces"
    return f"{drive}:\\{folder}\\<user>"


def sanitize_text(text: str, *, extra_literals: Iterable[str] = ()) -> str:
    """Redact common secret shapes and private identifiers from text."""

    result = text
    for pattern, replacement in TOKEN_REPLACEMENTS:
        result = pattern.sub(replacement, result)
    for pattern in ASSIGNMENT_PATTERNS:
        result = pattern.sub(_redact_assignment, result)
    result = _GPU_UUID.sub("<gpu-uuid>", result)
    for pattern in MAC_PATTERNS:
        result = pattern.sub("<mac>", result)
    result = _IPV4.sub(_replace_ipv4, result)
    result = _IPV6.sub(_replace_ipv6, result)
    result = _UNIX_HOME.sub("<user>", result)
    result = WINDOWS_HOME_PATTERN.sub(_replace_windows_home, result)
    result = _LOCAL_PATH.sub("<local-path>", result)
    for literal in sorted((item for item in extra_literals if item), key=len, reverse=True):
        result = result.replace(literal, "<redacted>")
    return result


def sanitize_path(path: str) -> str:
    """Redact sensitive values that may appear in a reported path."""

    return sanitize_text(path)


def sanitize_json(value: Any, *, extra_literals: Iterable[str] = ()) -> Any:
    """Recursively sanitize JSON values while preserving its structure."""

    literals = tuple(extra_literals)
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if isinstance(key, str) and _sensitive_key(key, item):
                result[key] = "<redacted>"
            else:
                result[key] = sanitize_json(item, extra_literals=literals)
        return result
    if isinstance(value, list):
        return [sanitize_json(item, extra_literals=literals) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, extra_literals=literals)
    return value
