"""Deterministic benchmark prompt families with token-count calibration."""

import hashlib
import math
from typing import Any

from shared.python.openai_client import request_json

FAMILIES = ("code-json", "summarize-qa", "reasoning-prose")

_TEMPLATES = {
    "code-json": (
        'Record {index}: {{"id":"{digest}","seq":{index},'
        '"family":"code-json","value":"{digest}"}}'
    ),
    "summarize-qa": (
        "Passage {index}: note {digest} records the maintenance review "
        "for unit {index} with stable observations and routine checks."
    ),
    "reasoning-prose": (
        "Step {index}: case {digest} gives a bounded planning constraint "
        "for task {index} and asks for a careful next move."
    ),
}

_INSTRUCTIONS = {
    "code-json": "Produce a valid JSON summary of the records above.",
    "summarize-qa": "Summarize the passages above in concise prose.",
    "reasoning-prose": "Reason through one representative case above and answer concisely.",
}

_MAX_CALIBRATION_ATTEMPTS = 6


class WorkloadError(ValueError):
    """Raised when a workload family, prompt, or calibration input is invalid."""


def _validate_family(family: str) -> None:
    if not isinstance(family, str) or family not in FAMILIES:
        raise WorkloadError(f"unknown workload family: {family!r}")


def _validate_positive_integer(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise WorkloadError(f"{field} must be a positive integer")
    return value


def _validate_timeout(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise WorkloadError("timeout must be finite and positive")
    return float(value)


def _validate_endpoint(root: str, model: str) -> None:
    if not isinstance(root, str) or not root.strip():
        raise WorkloadError("tokenize root must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise WorkloadError("model must be a non-empty string")


def build_prompt(family: str, line_count: int, *, nonce: str) -> str:
    """Build a deterministic prompt with unique per-line content."""

    _validate_family(family)
    _validate_positive_integer(line_count, "line_count")
    if not isinstance(nonce, str) or not nonce:
        raise WorkloadError("nonce must be a non-empty string")
    template = _TEMPLATES[family]
    lines = [
        template.format(
            index=index,
            digest=hashlib.sha256(
                f"{family}:{nonce}:{index}".encode("utf-8")
            ).hexdigest()[:16],
        )
        for index in range(line_count)
    ]
    lines.append(_INSTRUCTIONS[family])
    return "\n".join(lines)


def count_tokens(root: str, model: str, text: str, timeout: float) -> int:
    """Ask the engine tokenizer for an exact prompt token count."""

    _validate_endpoint(root, model)
    _validate_timeout(timeout)
    if not isinstance(text, str) or not text:
        raise WorkloadError("tokenize text must be a non-empty string")
    response = request_json(
        root,
        "/tokenize",
        {"model": model, "prompt": text},
        timeout=min(float(timeout), 120.0),
    )
    body = response.body
    count = body.get("count") if isinstance(body, dict) else None
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise WorkloadError("tokenize endpoint returned an invalid count")
    return count


def calibrate_line_count(
    root: str,
    model: str,
    family: str,
    target_tokens: int,
    *,
    nonce: str,
    timeout: float,
) -> int:
    """Find a line count whose prompt is within 2% of target_tokens."""

    _validate_endpoint(root, model)
    _validate_family(family)
    _validate_positive_integer(target_tokens, "target_tokens")
    if not isinstance(nonce, str) or not nonce:
        raise WorkloadError("nonce must be a non-empty string")
    timeout = _validate_timeout(timeout)

    sample = build_prompt(family, 200, nonce=f"{nonce}-sample")
    sample_count = count_tokens(root, model, sample, timeout)
    per_line = sample_count / 200.0
    if per_line <= 0:
        raise WorkloadError("tokenizer returned a non-positive per-line rate")
    max_lines = max(1000, target_tokens * 2)
    line_count = max(1, int(round(target_tokens / per_line)))
    if line_count > max_lines:
        raise WorkloadError("token calibration exceeded the line-count bound")
    tolerance = max(1.0, target_tokens * 0.02)
    for _ in range(_MAX_CALIBRATION_ATTEMPTS):
        built = build_prompt(family, line_count, nonce=f"{nonce}-calibration")
        count = count_tokens(root, model, built, timeout)
        if abs(count - target_tokens) <= tolerance:
            return line_count
        updated = int(round(line_count * target_tokens / max(count, 1)))
        if updated == line_count:
            updated += 1 if count < target_tokens else -1
        updated = max(1, updated)
        if updated > max_lines:
            raise WorkloadError("token calibration exceeded the line-count bound")
        line_count = updated
    raise WorkloadError("token calibration did not converge")
