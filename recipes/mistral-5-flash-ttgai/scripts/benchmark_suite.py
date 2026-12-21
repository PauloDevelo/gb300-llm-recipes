#!/usr/bin/env python3
"""Run manifest-driven Mistral 5 Flash benchmark suites with cache checks."""

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
RECIPE_DIR = SCRIPT_DIR.parent
for import_path in (ROOT, SCRIPT_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from shared.python import workloads
from shared.python.benchmark import cached_tokens_from_usage
from shared.python.evidence import (
    StrictJsonError,
    strict_json_dumps,
    strict_json_loads,
    validate_json_value,
)
from shared.python.openai_client import APIError
from shared.python.telemetry import (
    NvidiaSmiSampler,
    TelemetryError,
    TelemetryRecorder,
    telemetry_warnings,
    validate_gpu_samples,
)

DEFAULT_SUITE = RECIPE_DIR / "workloads" / "suite.json"


def _load_recipe_benchmark():
    path = SCRIPT_DIR / "benchmark.py"
    spec = importlib.util.spec_from_file_location("mistral_recipe_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = _load_recipe_benchmark()


class SuiteError(ValueError):
    """Raised when a suite manifest, profile, or cache assertion is invalid."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: Any, field: str) -> int:
    if not _is_int(value) or value < 1:
        raise SuiteError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if not _is_int(value) or value < 0:
        raise SuiteError(f"{field} must be a non-negative integer")
    return value


def _string_list(value: Any, field: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
        or len(set(value)) != len(value)
    ):
        raise SuiteError(f"{field} must be a non-empty list of unique strings")
    return value


def _integer_list(
    value: Any,
    field: str,
    *,
    minimum: int = 1,
) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or any(not _is_int(item) or item < minimum for item in value)
        or len(set(value)) != len(value)
    ):
        qualifier = "positive" if minimum == 1 else f">= {minimum}"
        raise SuiteError(f"{field} must be a non-empty list of unique {qualifier} integers")
    return value


def validate_manifest(manifest: Any) -> dict:
    if not isinstance(manifest, dict):
        raise SuiteError("suite manifest must be an object")
    if manifest.get("schema_version") != 1 or not _is_int(manifest.get("schema_version")):
        raise SuiteError("unsupported suite schema_version")
    model = manifest.get("model")
    if not isinstance(model, str) or not model:
        raise SuiteError("suite model must be a non-empty string")
    _positive_int(manifest.get("attention_block_size_tokens"), "attention_block_size_tokens")
    sampling = manifest.get("sampling")
    if not isinstance(sampling, dict):
        raise SuiteError("suite sampling must be an object")
    _integer_list(sampling.get("max_tokens"), "sampling.max_tokens")
    temperature = sampling.get("temperature")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise SuiteError("sampling.temperature must be finite and non-negative")
    top_p = sampling.get("top_p")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise SuiteError("sampling.top_p must be finite and in (0, 1]")
    if not isinstance(sampling.get("reasoning_effort"), str) or not sampling["reasoning_effort"]:
        raise SuiteError("sampling.reasoning_effort must be a non-empty string")
    families = _string_list(manifest.get("families"), "families")
    if any(family not in workloads.FAMILIES for family in families):
        raise SuiteError("suite contains an unknown workload family")
    _integer_list(manifest.get("input_lengths"), "input_lengths")
    _integer_list(manifest.get("concurrency"), "concurrency")
    modes = _string_list(manifest.get("cache_modes"), "cache_modes")
    if any(mode not in ("cold", "warm") for mode in modes):
        raise SuiteError("cache_modes must contain only cold or warm")
    profiles = manifest.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise SuiteError("suite profiles must be a non-empty object")
    for name, profile in profiles.items():
        if not isinstance(name, str) or not name or not isinstance(profile, dict):
            raise SuiteError("each suite profile must be a named object")
    return manifest


def load_manifest(path: Path) -> dict:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        manifest = strict_json_loads(raw)
    except (OSError, json.JSONDecodeError, StrictJsonError) as exc:
        raise SuiteError("could not read suite manifest") from exc
    return validate_manifest(manifest)


def expand_profile(manifest: dict, profile_name: str) -> dict:
    validate_manifest(manifest)
    if not isinstance(profile_name, str) or profile_name not in manifest["profiles"]:
        raise SuiteError(f"unknown suite profile: {profile_name!r}")
    profile = manifest["profiles"][profile_name]
    repetitions = _positive_int(profile.get("repetitions"), "profile.repetitions")
    warmup = _nonnegative_int(profile.get("warmup"), "profile.warmup")
    allowed_families = set(manifest["families"])
    allowed_lengths = set(manifest["input_lengths"])
    allowed_concurrency = set(manifest["concurrency"])
    allowed_modes = set(manifest["cache_modes"])
    allowed_max_tokens = set(manifest["sampling"]["max_tokens"])
    cells: list[dict[str, Any]] = []
    seen: dict[tuple[str, int, str, int], set[int]] = {}

    def add_cell(
        family: Any,
        input_length: Any,
        concurrency: Any,
        cache_mode: Any,
        max_tokens: Any,
    ) -> None:
        if family not in allowed_families or family not in workloads.FAMILIES:
            raise SuiteError("profile cell has an invalid family")
        if input_length not in allowed_lengths or not _is_int(input_length):
            raise SuiteError("profile cell has an invalid input_length")
        if cache_mode not in allowed_modes:
            raise SuiteError("profile cell has an invalid cache_mode")
        if max_tokens not in allowed_max_tokens or not _is_int(max_tokens):
            raise SuiteError("profile cell has an invalid max_tokens")
        if (
            not isinstance(concurrency, list)
            or not concurrency
            or any(not _is_int(item) or item not in allowed_concurrency for item in concurrency)
        ):
            raise SuiteError("profile cell has invalid concurrency levels")
        if len(set(concurrency)) != len(concurrency):
            raise SuiteError("profile cell concurrency levels must be unique")
        key = (family, input_length, cache_mode, max_tokens)
        used = seen.setdefault(key, set())
        if used.intersection(concurrency):
            raise SuiteError("duplicate profile cell")
        used.update(concurrency)
        cells.append(
            {
                "family": family,
                "input_length": input_length,
                "concurrency": list(concurrency),
                "cache_mode": cache_mode,
                "max_tokens": max_tokens,
            }
        )

    matrix = profile.get("matrix")
    if matrix is not None:
        if not isinstance(matrix, dict):
            raise SuiteError("profile matrix must be an object")
        for field in ("families", "input_lengths", "cache_modes", "max_tokens"):
            if field not in matrix:
                raise SuiteError(f"profile matrix missing {field}")
        if ("concurrency" in matrix) == ("concurrency_by_length" in matrix):
            raise SuiteError(
                "profile matrix requires exactly one of concurrency or concurrency_by_length"
            )
        matrix_families = _string_list(matrix["families"], "matrix.families")
        matrix_lengths = _integer_list(matrix["input_lengths"], "matrix.input_lengths")
        matrix_modes = _string_list(matrix["cache_modes"], "matrix.cache_modes")
        max_tokens = _positive_int(matrix["max_tokens"], "matrix.max_tokens")
        if any(family not in allowed_families for family in matrix_families):
            raise SuiteError("matrix.families contains an undeclared family")
        if any(length not in allowed_lengths for length in matrix_lengths):
            raise SuiteError("matrix.input_lengths contains an undeclared length")
        if any(mode not in allowed_modes for mode in matrix_modes):
            raise SuiteError("matrix.cache_modes contains an undeclared mode")
        if max_tokens not in allowed_max_tokens:
            raise SuiteError("matrix.max_tokens is not declared in sampling.max_tokens")
        if "concurrency" in matrix:
            shared_concurrency = _integer_list(matrix["concurrency"], "matrix.concurrency")
            if any(item not in allowed_concurrency for item in shared_concurrency):
                raise SuiteError("matrix.concurrency contains an undeclared level")
            by_length = {length: shared_concurrency for length in matrix_lengths}
        else:
            mapping = matrix["concurrency_by_length"]
            if not isinstance(mapping, dict):
                raise SuiteError("matrix.concurrency_by_length must be an object")
            by_length = {}
            for length in matrix_lengths:
                if str(length) in mapping:
                    levels = mapping[str(length)]
                elif length in mapping:
                    levels = mapping[length]
                else:
                    raise SuiteError("matrix.concurrency_by_length is missing a length")
                if (
                    not isinstance(levels, list)
                    or not levels
                    or any(item not in allowed_concurrency or not _is_int(item) for item in levels)
                ):
                    raise SuiteError(
                        "matrix.concurrency_by_length contains invalid levels"
                    )
                by_length[length] = levels
        for family in matrix_families:
            for length in matrix_lengths:
                for mode in matrix_modes:
                    add_cell(family, length, by_length[length], mode, max_tokens)

    explicit = profile.get("cells", [])
    if not isinstance(explicit, list):
        raise SuiteError("profile cells must be a list")
    for entry in explicit:
        if not isinstance(entry, dict):
            raise SuiteError("each profile cell must be an object")
        for field in ("family", "input_length", "concurrency", "cache_mode", "max_tokens"):
            if field not in entry:
                raise SuiteError(f"profile cell missing {field}")
        add_cell(
            entry["family"],
            entry["input_length"],
            entry["concurrency"],
            entry["cache_mode"],
            entry["max_tokens"],
        )
    if not cells:
        raise SuiteError("profile has no cells")
    return {"profile": profile_name, "repetitions": repetitions, "warmup": warmup, "cells": cells}


def _measurements(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        measurement
        for trial in trials
        for measurement in trial.get("measurements", [])
    ]


def _validate_cell(
    report: dict[str, Any],
    *,
    cell: dict[str, Any],
    concurrency: int,
    calibration: dict[str, Any],
    expanded: dict[str, Any],
    sampling: dict[str, Any],
    block_size: int,
) -> dict[str, Any]:
    if report.get("cache_mode") != cell["cache_mode"]:
        raise SuiteError("benchmark cell cache mode does not match the suite cell")
    if report.get("concurrency") != concurrency:
        raise SuiteError("benchmark cell concurrency does not match the suite cell")
    trials = report.get("trials")
    warmup_trials = report.get("warmup_trials")
    if not isinstance(trials, list) or not isinstance(warmup_trials, list):
        raise SuiteError("benchmark cell is missing trials")
    if len(trials) != expanded["repetitions"]:
        raise SuiteError("benchmark cell measured trial count does not match repetitions")
    if len(warmup_trials) != expanded["warmup"]:
        raise SuiteError("benchmark cell warmup trial count does not match warmup")
    measured = _measurements(trials)
    warmups = _measurements(warmup_trials)
    expected_requests = expanded["repetitions"] * concurrency
    expected_warmups = expanded["warmup"] * concurrency
    if len(measured) != expected_requests or expected_requests < 1:
        raise SuiteError("benchmark cell measured request count does not match concurrency")
    if len(warmups) != expected_warmups:
        raise SuiteError("benchmark cell warmup request count does not match concurrency")

    def cached(measurement: dict[str, Any]) -> int:
        value = cached_tokens_from_usage(measurement.get("usage"))
        if value is None:
            raise SuiteError("response is missing prompt_tokens_details.cached_tokens")
        return value

    all_values = [cached(measurement) for measurement in warmups + measured]
    measured_values = [cached(measurement) for measurement in measured]
    eligible = bool(calibration["cache_eligible"])
    if cell["cache_mode"] == "cold":
        if any(value != 0 for value in all_values):
            raise SuiteError("cold cache cell reported cached tokens")
    elif not eligible:
        if any(value != 0 for value in all_values):
            raise SuiteError("under-block warm prompt reported cached tokens")
    elif expanded["warmup"] > 0:
        if any(value <= 0 for value in measured_values):
            raise SuiteError("warm eligible cell did not report cached tokens after warm-up")
    else:
        if not any(value > 0 for value in measured_values):
            raise SuiteError("warm eligible cell did not report cached tokens")

    result = dict(report)
    result.update(
        {
            "family": cell["family"],
            "input_length": cell["input_length"],
            "calibrated_tokens": calibration["prompt_tokens"],
            "cache_eligible": eligible,
            "max_tokens": cell["max_tokens"],
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "reasoning_effort": sampling["reasoning_effort"],
            "block_size_tokens": block_size,
            "cache_observed": {
                "min": min(all_values),
                "max": max(all_values),
                "total": sum(all_values),
                "measured_min": min(measured_values),
                "measured_max": max(measured_values),
            },
        }
    )
    return result


def probe_prompt_tokens(
    root: str,
    model: str,
    family: str,
    line_count: int,
    target_tokens: int,
    *,
    nonce: str,
    timeout: float,
) -> dict[str, Any]:
    """Sample three prompts and accept when their median is within 5%."""

    if not isinstance(nonce, str) or not nonce:
        raise SuiteError("probe nonce must be a non-empty string")
    samples = []
    for index in range(3):
        probe = workloads.build_prompt(
            family, line_count, nonce=f"{nonce}-probe-{index}"
        )
        samples.append(workloads.count_tokens(root, model, probe, timeout))
    median = int(statistics.median(samples))
    if abs(median - target_tokens) > max(1, target_tokens * 0.05):
        raise SuiteError(
            f"calibrated prompt tokens {median} outside 5% band for "
            f"{family} {target_tokens}"
        )
    return {
        "prompt_tokens": median,
        "samples": samples,
        "min": min(samples),
        "max": max(samples),
    }


def run_suite(
    base: str,
    root: str,
    model: str,
    manifest: dict,
    profile: str,
    *,
    manifest_path: Path | None = None,
    timeout: float = 3600,
    nonce: str | None = None,
    sampler: Callable | None = None,
    telemetry_interval: float = 1.0,
    block_size_tokens: int | None = None,
) -> dict:
    """Run one manifest profile and return raw trials, medians, and hashes.

    ``block_size_tokens`` overrides the manifest default when the engine's
    MTP-dependent attention block size is known from the boot log.
    """

    if not isinstance(base, str) or not base or not isinstance(root, str) or not root:
        raise SuiteError("base and root endpoints must be non-empty strings")
    if not isinstance(model, str) or not model:
        raise SuiteError("model must be a non-empty string")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise SuiteError("timeout must be finite and positive")
    if (
        isinstance(telemetry_interval, bool)
        or not isinstance(telemetry_interval, (int, float))
        or not math.isfinite(telemetry_interval)
        or telemetry_interval <= 0
    ):
        raise SuiteError("telemetry_interval must be finite and positive")
    if sampler is not None and not callable(sampler):
        raise SuiteError("sampler must be callable or None")
    if nonce is None:
        base_nonce = uuid.uuid4().hex
    elif not isinstance(nonce, str) or not nonce:
        raise SuiteError("nonce must be a non-empty string or None")
    else:
        base_nonce = nonce
    expanded = expand_profile(manifest, profile)
    if block_size_tokens is not None:
        _positive_int(block_size_tokens, "block_size_tokens")
        block_size = block_size_tokens
    else:
        block_size = manifest["attention_block_size_tokens"]
    sampling = manifest["sampling"]

    pairs = sorted(
        {(cell["family"], cell["input_length"]) for cell in expanded["cells"]}
    )
    calibrations: dict[tuple[str, int], dict[str, Any]] = {}
    calibration_list: list[dict[str, Any]] = []
    for family, length in pairs:
        line_count = workloads.calibrate_line_count(
            root,
            model,
            family,
            length,
            nonce=f"{base_nonce}-cal-{family}-{length}",
            timeout=timeout,
        )
        metrics = probe_prompt_tokens(
            root,
            model,
            family,
            line_count,
            length,
            nonce=f"{base_nonce}-{family}-{length}",
            timeout=timeout,
        )
        entry = {
            "family": family,
            "input_length": length,
            "line_count": line_count,
            "prompt_tokens": metrics["prompt_tokens"],
            "probe_min": metrics["min"],
            "probe_max": metrics["max"],
            "cache_eligible": metrics["prompt_tokens"] >= block_size,
        }
        calibrations[(family, length)] = entry
        calibration_list.append(entry)

    recorder = (
        TelemetryRecorder(sampler, interval=telemetry_interval)
        if sampler is not None
        else None
    )
    if recorder is not None:
        recorder.start()
    cells_out: list[dict[str, Any]] = []
    try:
        for cell in expanded["cells"]:
            calibration = calibrations[(cell["family"], cell["input_length"])]
            line_count = calibration["line_count"]
            family = cell["family"]

            def build(nonce_value: str, *, family=family, line_count=line_count) -> str:
                return workloads.build_prompt(family, line_count, nonce=nonce_value)

            for concurrency in cell["concurrency"]:
                report = benchmark.run_benchmark(
                    base,
                    model,
                    concurrency=(concurrency,),
                    repetitions=expanded["repetitions"],
                    warmup=expanded["warmup"],
                    cache_mode=cell["cache_mode"],
                    max_tokens=cell["max_tokens"],
                    temperature=sampling["temperature"],
                    top_p=sampling["top_p"],
                    reasoning_effort=sampling["reasoning_effort"],
                    prompt="",
                    prompt_builder=build,
                    timeout=float(timeout),
                )
                cells_out.append(
                    _validate_cell(
                        report["cells"][0],
                        cell=cell,
                        concurrency=concurrency,
                        calibration=calibration,
                        expanded=expanded,
                        sampling=sampling,
                        block_size=block_size,
                    )
                )
    finally:
        if recorder is not None:
            recorder.stop()

    config = {
        "profile": profile,
        "repetitions": expanded["repetitions"],
        "warmup": expanded["warmup"],
        "model": model,
        "sampling": sampling,
        "attention_block_size_tokens": block_size,
        "cells": expanded["cells"],
    }
    if manifest_path is not None:
        path = Path(manifest_path)
        try:
            manifest_bytes = path.read_bytes()
        except OSError as exc:
            raise SuiteError("could not read suite manifest for hashing") from exc
        manifest_record = {
            "path": path.name,
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }
    else:
        manifest_record = {
            "path": None,
            "sha256": hashlib.sha256(
                strict_json_dumps(manifest, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        }
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "schema_version": 1,
        "model": model,
        "profile": profile,
        "manifest": manifest_record,
        "script": {"path": "scripts/benchmark_suite.py", "sha256": script_sha},
        "config": config,
        "config_sha256": hashlib.sha256(
            strict_json_dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "calibration": calibration_list,
        "cells": cells_out,
    }
    if recorder is not None:
        if recorder.errors:
            raise TelemetryError("telemetry collection failed")
        validate_gpu_samples(recorder.samples)
        report["telemetry"] = {
            "samples": recorder.samples,
            "errors": recorder.errors,
            "warnings": telemetry_warnings(recorder.samples),
        }
    validate_json_value(report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="http://127.0.0.1:30006")
    parser.add_argument("--base")
    parser.add_argument("--model")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--profile", default="screen")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--nonce")
    parser.add_argument(
        "--block-size-tokens",
        type=int,
        help="Actual attention block size from the boot log (overrides manifest default)",
    )
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.telemetry and not args.out:
        parser.error("--telemetry requires --out")
    if not math.isfinite(args.telemetry_interval) or args.telemetry_interval <= 0:
        parser.error("--telemetry-interval must be finite and positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    try:
        manifest = load_manifest(args.suite)
        model = args.model or manifest["model"]
        root = args.root.rstrip("/")
        base = args.base or root + "/v1"
        sampler = NvidiaSmiSampler() if args.telemetry else None
        report = run_suite(
            base,
            root,
            model,
            manifest,
            args.profile,
            manifest_path=args.suite,
            timeout=args.timeout,
            nonce=args.nonce,
            sampler=sampler,
            telemetry_interval=args.telemetry_interval,
            block_size_tokens=args.block_size_tokens,
        )
    except (SuiteError, APIError, TelemetryError, ValueError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if args.out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    for cell in report["cells"]:
        summary = cell["summary"]
        print(
            f"RESULT profile={report['profile']} family={cell['family']} "
            f"length={cell['input_length']} cache={cell['cache_mode']} "
            f"concurrency={cell['concurrency']} "
            f"median_tok_s={summary['median_aggregate_completion_tok_per_s']} "
            f"median_ttft_s={summary['median_ttft_s']} "
            f"cached_p50={summary['cached_tokens_p50']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
