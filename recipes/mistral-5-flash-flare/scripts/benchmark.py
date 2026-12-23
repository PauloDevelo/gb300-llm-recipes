#!/usr/bin/env python3
"""Benchmark Mistral 5 Flash with reproducible trials and prefix-cache controls."""

import argparse
import hashlib
import json
import math
import sys
import uuid
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.benchmark import Measurement, run_cell
from shared.python.evidence import (
    StrictJsonError,
    strict_json_dumps,
    strict_json_loads,
    validate_json_value,
)
from shared.python.openai_client import APIError, request_json
from shared.python.telemetry import (
    NvidiaSmiSampler,
    TelemetryError,
    TelemetryRecorder,
    telemetry_warnings,
    validate_gpu_samples,
)

DEFAULT_PROMPT = (
    "Write a detailed explanation of how TCP congestion control works, covering "
    "slow start, congestion avoidance, fast retransmit and fast recovery. "
    "Use about 350 words."
)


def _integer(value, field: str, *, optional: bool = False):
    if value is None and optional:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer or null")
    return value


def _optional_integer(container: dict, key: str):
    return _integer(container.get(key), key, optional=True)


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _has_content(data: dict) -> bool:
    for choice in data.get("choices", []):
        delta = choice.get("delta", {})
        if delta.get("content"):
            return True
    return False


def _has_reasoning(data: dict) -> bool:
    for choice in data.get("choices", []):
        delta = choice.get("delta", {})
        if delta.get("reasoning") or delta.get("reasoning_content"):
            return True
    return False


def _merge_record(current: dict, incoming: dict, label: str) -> dict:
    if current and current != incoming:
        raise ValueError(f"conflicting {label} records across chunks")
    return incoming


def _speculative_fields(usage: dict, metrics: dict) -> dict:
    if not isinstance(usage, dict):
        raise ValueError("usage must be an object")
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    details = usage.get("completion_tokens_details") or {}
    if not isinstance(details, dict):
        raise ValueError("completion_tokens_details must be an object")
    speculative = metrics.get("speculative_decoding") or {}
    if not isinstance(speculative, dict):
        raise ValueError("speculative_decoding metrics must be an object")
    legacy_accepted = _optional_integer(details, "accepted_prediction_tokens")
    legacy_draft = _optional_integer(details, "draft_tokens")
    spec_accepted = _optional_integer(speculative, "num_accepted_draft_tokens")
    spec_draft = _optional_integer(speculative, "num_draft_tokens")
    accepted = spec_accepted if spec_accepted is not None else legacy_accepted
    draft = spec_draft if spec_draft is not None else legacy_draft
    if spec_accepted is not None and legacy_accepted is not None and accepted != legacy_accepted:
        raise ValueError("conflicting accepted draft token metrics")
    if spec_draft is not None and legacy_draft is not None and draft != legacy_draft:
        raise ValueError("conflicting draft token metrics")
    verified = _optional_integer(speculative, "num_verified_draft_tokens")
    steps = _optional_integer(speculative, "num_spec_steps")
    if accepted is not None and draft is not None and accepted > draft:
        raise ValueError("accepted draft tokens exceed drafted tokens")
    if draft and steps is not None and steps == 0:
        raise ValueError("nonzero draft tokens cannot have zero spec steps")
    histogram = speculative.get("acceptance_histogram")
    if histogram is not None:
        if not isinstance(histogram, list) or not histogram:
            raise ValueError("acceptance_histogram must be a non-empty array or null")
        histogram = tuple(_integer(value, "acceptance_histogram") for value in histogram)
        histogram_steps = sum(histogram)
        if steps is not None and histogram_steps != steps:
            raise ValueError("acceptance_histogram total must match spec steps")
        if (
            accepted is not None
            and sum(index * count for index, count in enumerate(histogram)) != accepted
        ):
            raise ValueError(
                "acceptance_histogram must account for accepted draft tokens"
            )
    return {
        "accepted_draft_tokens": accepted,
        "draft_tokens": draft,
        "verified_tokens": verified,
        "spec_steps": steps,
        "acceptance_histogram": histogram,
    }


def _run_benchmark(
    base: str,
    model: str,
    *,
    concurrency: tuple[int, ...] = (1, 4, 8),
    repetitions: int = 3,
    warmup: int = 1,
    cache_mode: str = "cold",
    max_tokens: int = 400,
    temperature: float = 0.7,
    top_p: float = 1.0,
    reasoning_effort: str = "low",
    prompt: str = DEFAULT_PROMPT,
    prompt_builder: Callable[[str], str] | None = None,
    timeout: float = 600,
) -> dict:
    if prompt_builder is not None and not callable(prompt_builder):
        raise ValueError("prompt_builder must be callable or None")
    if cache_mode not in ("cold", "warm"):
        raise ValueError("cache_mode must be 'cold' or 'warm'")
    if not concurrency or any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in concurrency
    ):
        raise ValueError("concurrency levels must be positive integers")
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 1
        or not isinstance(warmup, int)
        or isinstance(warmup, bool)
        or warmup < 0
    ):
        raise ValueError("repetitions and warmup must be integers within their bounds")
    if (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens < 1
    ):
        raise ValueError("max_tokens must be a positive integer")
    for name, value in (
        ("temperature", temperature),
        ("top_p", top_p),
        ("timeout", timeout),
    ):
        if not _finite_number(value):
            raise ValueError(f"{name} must be finite")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    cells = []
    for concurrency_value in concurrency:
        def request_one(trial: int, index: int, is_warmup: bool) -> Measurement:
            nonce = (
                f"warm-{concurrency_value}"
                if cache_mode == "warm"
                else uuid.uuid4().hex
            )
            if prompt_builder is not None:
                full_prompt = prompt_builder(nonce)
                if not isinstance(full_prompt, str) or not full_prompt:
                    raise ValueError("prompt_builder must return a non-empty string")
            else:
                full_prompt = f"Benchmark nonce: {nonce}\n{prompt}"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": full_prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "reasoning_effort": reasoning_effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            response = request_json(
                base,
                "/chat/completions",
                payload,
                timeout=timeout,
                stream=True,
            )
            if not response.done:
                raise ValueError("stream ended before [DONE]")
            if not response.chunks:
                raise ValueError("stream returned no chunks")

            usage = {}
            metrics = {}
            content_timestamps = []
            reasoning_timestamps = []
            for chunk in response.chunks:
                try:
                    data = strict_json_loads(chunk.data)
                except (json.JSONDecodeError, StrictJsonError) as exc:
                    raise ValueError("stream returned invalid JSON") from exc
                if _has_content(data):
                    content_timestamps.append(chunk.elapsed_s)
                if _has_reasoning(data):
                    reasoning_timestamps.append(chunk.elapsed_s)
                if data.get("usage"):
                    usage = _merge_record(usage, data["usage"], "usage")
                if data.get("metrics"):
                    metrics = _merge_record(metrics, data["metrics"], "metrics")
            if not usage:
                raise ValueError("stream response is missing usage")
            prompt_tokens = _integer(usage.get("prompt_tokens"), "prompt_tokens")
            completion_tokens = _integer(usage.get("completion_tokens"), "completion_tokens")
            content_missing = not content_timestamps
            if content_missing:
                if reasoning_timestamps:
                    timestamps = reasoning_timestamps
                elif completion_tokens > 0:
                    timestamps = [response.elapsed_s]
                else:
                    raise ValueError("stream returned no generated tokens")
            else:
                timestamps = content_timestamps
            speculative = _speculative_fields(usage, metrics)
            return Measurement(
                trial=trial,
                index=index,
                ttft_s=timestamps[0],
                total_s=response.elapsed_s,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                accepted_draft_tokens=speculative["accepted_draft_tokens"],
                draft_tokens=speculative["draft_tokens"],
                verified_tokens=speculative["verified_tokens"],
                spec_steps=speculative["spec_steps"],
                acceptance_histogram=speculative["acceptance_histogram"],
                nonce=nonce,
                usage=usage,
                metrics=metrics,
                chunk_timestamps=tuple(timestamps),
                content_missing=content_missing,
            )

        cell = run_cell(
            request_one,
            concurrency_value,
            repetitions=repetitions,
            warmup=warmup,
        )
        cell["cache_mode"] = cache_mode
        cells.append(cell)

    return {
        "model": model,
        "config": {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "reasoning_effort": reasoning_effort,
            "repetitions": repetitions,
            "warmup": warmup,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        },
        "cells": cells,
    }


def run_benchmark(
    base: str,
    model: str,
    *,
    concurrency: tuple[int, ...] = (1, 4, 8),
    repetitions: int = 3,
    warmup: int = 1,
    cache_mode: str = "cold",
    max_tokens: int = 400,
    temperature: float = 0.7,
    top_p: float = 1.0,
    reasoning_effort: str = "low",
    prompt: str = DEFAULT_PROMPT,
    prompt_builder: Callable[[str], str] | None = None,
    timeout: float = 600,
    sampler: Callable | None = None,
    telemetry_interval: float = 1.0,
) -> dict:
    if prompt_builder is not None and not callable(prompt_builder):
        raise ValueError("prompt_builder must be callable or None")
    recorder = (
        TelemetryRecorder(sampler, interval=telemetry_interval)
        if sampler is not None
        else None
    )
    if recorder is not None:
        recorder.start()
    try:
        report = _run_benchmark(
            base,
            model,
            concurrency=concurrency,
            repetitions=repetitions,
            warmup=warmup,
            cache_mode=cache_mode,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            prompt=prompt,
            prompt_builder=prompt_builder,
            timeout=timeout,
        )
    finally:
        if recorder is not None:
            recorder.stop()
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


def _concurrency(value: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(part) for part in value.split(",") if part)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("concurrency must be comma-separated integers") from exc
    if not levels or any(level < 1 for level in levels):
        raise argparse.ArgumentTypeError("concurrency levels must be positive")
    return levels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:30006/v1")
    parser.add_argument("--model", default="mistral-5-flash")
    parser.add_argument("--concurrency", type=_concurrency, default=(1, 4, 8))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cache-mode", choices=("cold", "warm", "both"), default="cold")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--telemetry-interval", type=float, default=1.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.telemetry and not args.out:
        parser.error("--telemetry requires --out")
    if not math.isfinite(args.telemetry_interval) or args.telemetry_interval <= 0:
        parser.error("--telemetry-interval must be finite and positive")

    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else DEFAULT_PROMPT
    modes = ("cold", "warm") if args.cache_mode == "both" else (args.cache_mode,)
    sampler = NvidiaSmiSampler() if args.telemetry else None
    try:
        reports = [
            run_benchmark(
                args.base,
                args.model,
                concurrency=args.concurrency,
                repetitions=args.repetitions,
                warmup=args.warmup,
                cache_mode=mode,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                reasoning_effort=args.reasoning_effort,
                prompt=prompt,
                timeout=args.timeout,
                sampler=sampler,
                telemetry_interval=args.telemetry_interval,
            )
            for mode in modes
        ]
    except (TelemetryError, APIError, ValueError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    report = {
        "model": args.model,
        "config": reports[0]["config"],
        "cells": [cell for item in reports for cell in item["cells"]],
    }
    samples = [
        sample
        for item in reports
        for sample in item.get("telemetry", {}).get("samples", [])
    ]
    errors = [
        error
        for item in reports
        for error in item.get("telemetry", {}).get("errors", [])
    ]
    if samples or errors:
        report["telemetry"] = {
            "samples": samples,
            "errors": errors,
            "warnings": telemetry_warnings(samples),
        }
    for cell in report["cells"]:
        summary = cell["summary"]
        print(
            f"RESULT cache={cell['cache_mode']} concurrency={cell['concurrency']} "
            f"median_tok_s={summary['median_aggregate_completion_tok_per_s']} "
            f"median_ttft_s={summary['median_ttft_s']}"
        )
    if args.out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
