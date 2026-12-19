"""JSON Schema loading and recipe-specific safety checks."""

import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError as JsonSchemaError

from shared.python.evidence import StrictJsonError, strict_json_loads


class SchemaError(ValueError):
    """Raised when the recipe schema itself cannot be loaded."""


def load_schema(path: Path) -> dict[str, Any]:
    """Load and check a Draft 2020-12 schema."""

    try:
        with Path(path).open(encoding="utf-8") as stream:
            schema = strict_json_loads(stream.read())
        Draft202012Validator.check_schema(schema)
    except (OSError, json.JSONDecodeError, StrictJsonError, JsonSchemaError) as exc:
        raise SchemaError(f"cannot load recipe schema {path}: {exc}") from exc
    return schema


def _location(parts: Any) -> str:
    return ".".join(str(part) for part in parts) or "recipe"


def _relative_path_error(location: str, value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    path = PurePosixPath(value)
    invalid = (
        not value
        or "\\" in value
        or path.is_absolute()
        or re.match(r"^[A-Za-z]:", value)
        or ".." in path.parts
    )
    if invalid:
        return f"{location} must be a relative path inside the recipe without '..'"
    return None


def _validate_relative_paths(data: dict[str, Any]) -> list[str]:
    errors = []
    files = data.get("files")
    if isinstance(files, dict):
        for name, value in files.items():
            error = _relative_path_error(f"files.{name}", value)
            if error:
                errors.append(error)

    evidence = data.get("evidence")
    if isinstance(evidence, list):
        for index, item in enumerate(evidence):
            if isinstance(item, dict):
                error = _relative_path_error(f"evidence.{index}.path", item.get("path"))
                if error:
                    errors.append(error)
    return errors


def _validate_kv_thresholds(data: dict[str, Any]) -> list[str]:
    validation = data.get("validation")
    if not isinstance(validation, dict):
        return []
    kv_tokens = validation.get("kv_tokens")
    if not isinstance(kv_tokens, dict):
        return []
    target = kv_tokens.get("target")
    floor = kv_tokens.get("rollback_below")
    if (
        isinstance(target, int)
        and not isinstance(target, bool)
        and isinstance(floor, int)
        and not isinstance(floor, bool)
        and target <= floor
    ):
        return [
            "validation.kv_tokens.target must be greater than "
            "validation.kv_tokens.rollback_below"
        ]
    return []


def _validate_coherency_profiles(data: dict[str, Any]) -> list[str]:
    hardware = data.get("hardware")
    if not isinstance(hardware, dict):
        return []
    profiles = hardware.get("coherency_profiles")
    if not isinstance(profiles, list):
        return []
    errors = []
    seen = set()
    for index, profile in enumerate(profiles):
        if not isinstance(profile, dict):
            continue
        profile_id = profile.get("id")
        if profile_id in seen:
            errors.append(
                f"hardware.coherency_profiles.{index}.id: duplicate profile {profile_id}"
            )
        seen.add(profile_id)
        driver = profile.get("driver")
        parameter = profile.get("parameter")
        if not isinstance(driver, str) or not isinstance(parameter, str):
            continue
        normalized = parameter.strip().strip('"')
        if normalized.lower() == "unset":
            normalized = ""
        if profile_id == "pre-r610-full-coherent":
            match = re.match(r"^(\d+)(?:\.|$)", driver)
            if (
                normalized
                or driver.startswith(">=")
                or match is None
                or int(match.group(1)) >= 610
            ):
                errors.append(
                    "hardware.coherency_profiles must use an exact pre-610 "
                    "driver and an unset parameter for pre-r610-full-coherent"
                )
        elif profile_id == "cdmm":
            match = re.fullmatch(r">=\s*(\d+)(?:\.\d+)*", driver)
            if normalized != "driver" or match is None or int(match.group(1)) < 610:
                errors.append(
                    "hardware.coherency_profiles cdmm requires the driver "
                    "parameter and a >=610 driver floor"
                )
    return errors


def validate_recipe(data: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Return all schema and safety errors in deterministic order."""

    validator = Draft202012Validator(schema)
    errors = [
        f"{_location(error.absolute_path)}: {error.message}"
        for error in validator.iter_errors(data)
    ]
    errors.extend(_validate_relative_paths(data))
    errors.extend(_validate_kv_thresholds(data))
    errors.extend(_validate_coherency_profiles(data))
    return sorted(errors)
