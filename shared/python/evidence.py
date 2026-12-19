"""Strict JSON helpers for engine responses and published evidence."""

import json
import math
from typing import Any


class StrictJsonError(ValueError):
    """Raised when JSON contains non-finite numbers or invalid numeric data."""


def validate_json_value(value: Any) -> None:
    """Recursively reject NaN and infinities, including exponent overflow."""

    if isinstance(value, float) and not math.isfinite(value):
        raise StrictJsonError("JSON numbers must be finite")
    if isinstance(value, dict):
        for item in value.values():
            validate_json_value(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_json_value(item)


def _reject_constant(_value: str) -> None:
    raise StrictJsonError("JSON numbers must be finite")


def strict_json_loads(text: str | bytes) -> Any:
    """Parse JSON and reject non-standard or non-finite numeric values."""

    value = json.loads(text, parse_constant=_reject_constant)
    validate_json_value(value)
    return value


def strict_json_dumps(value: Any, **kwargs: Any) -> str:
    """Serialize JSON only after recursive finite-number validation."""

    validate_json_value(value)
    kwargs["allow_nan"] = False
    return json.dumps(value, **kwargs)
