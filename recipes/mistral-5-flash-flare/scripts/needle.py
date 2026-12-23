#!/usr/bin/env python3
"""Run calibrated multi-depth long-context needle tests."""

import argparse
import hashlib
import math
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.needle import NeedleError, build_prompt, filler_lines
from shared.python.evidence import StrictJsonError, strict_json_dumps
from shared.python.openai_client import APIError, request_json

DEFAULT_CODES = ("A1B2C3D4", "ZQ7XK4M2", "Z9Y8X7W6")


def parse_depths(value: str) -> tuple[float, ...]:
    try:
        depths = tuple(sorted(float(part) for part in value.split(",") if part))
    except ValueError as exc:
        raise NeedleError("depths must be comma-separated numbers") from exc
    if not depths or len(set(depths)) != len(depths):
        raise NeedleError("depths must be non-empty and unique")
    if any(not 0 < depth < 1 for depth in depths):
        raise NeedleError("depths must be between 0 and 1")
    return depths


def parse_codes(value: str | None, depths: tuple[float, ...]) -> tuple[str, ...]:
    if value is None:
        if len(depths) == len(DEFAULT_CODES):
            return DEFAULT_CODES
        return tuple(f"CODE-{index + 1}" for index in range(len(depths)))
    codes = tuple(part for part in value.split(",") if part)
    if len(codes) != len(depths) or len(set(codes)) != len(codes):
        raise NeedleError("codes must be unique and match the depth count")
    return codes


def count_tokens(root: str, model: str, text: str, timeout: float) -> int:
    response = request_json(
        root,
        "/tokenize",
        {"model": model, "prompt": text},
        timeout=min(timeout, 120),
    )
    count = response.body.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise NeedleError("tokenize endpoint returned an invalid count")
    return count


def calibrate(
    root: str,
    model: str,
    target_tokens: int,
    specifications: tuple[tuple[float, str], ...],
    nonce: str,
    timeout: float,
) -> int:
    sample = "\n".join(filler_lines(200, nonce=nonce + "-sample"))
    sample_count = count_tokens(root, model, sample, timeout)
    per_line = sample_count / 200.0
    line_count = max(len(specifications) + 1, int(target_tokens / per_line))
    tolerance = max(1, target_tokens * 0.02)
    for _ in range(6):
        built = build_prompt(line_count, specifications, nonce=nonce + "-calibration")
        count = count_tokens(root, model, built.text, timeout)
        if abs(count - target_tokens) <= tolerance:
            return line_count
        updated = int(line_count * target_tokens / max(count, 1))
        if updated == line_count:
            updated += 1 if count < target_tokens else -1
        line_count = max(len(specifications) + 1, updated)
    raise NeedleError("token calibration did not converge")


def run_needle(
    root: str,
    base: str,
    model: str,
    *,
    target_tokens: int,
    depths: tuple[float, ...],
    codes: tuple[str, ...],
    max_tokens: int,
    effort: str,
    timeout: float,
    nonce: str,
    depth_tolerance: float = 0.05,
) -> dict:
    if (
        not isinstance(target_tokens, int)
        or isinstance(target_tokens, bool)
        or target_tokens < 1
    ):
        raise NeedleError("target_tokens must be a positive integer")
    if (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or max_tokens < 1
    ):
        raise NeedleError("max_tokens must be a positive integer")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise NeedleError("timeout must be finite and positive")
    if not depths or len(depths) != len(codes):
        raise NeedleError("depths and codes must be non-empty and have equal length")
    if any(
        isinstance(depth, bool)
        or not isinstance(depth, (int, float))
        or not math.isfinite(depth)
        or not 0 < depth < 1
        for depth in depths
    ):
        raise NeedleError("depths must be finite and between 0 and 1")
    if not math.isfinite(depth_tolerance) or not 0 < depth_tolerance < 1:
        raise NeedleError("depth_tolerance must be finite and between 0 and 1")
    specifications = tuple(zip(depths, codes))
    line_count = calibrate(
        root,
        model,
        target_tokens,
        specifications,
        nonce,
        timeout,
    )
    results = []
    for depth, code in specifications:
        built = build_prompt(
            line_count,
            specifications,
            nonce=f"{nonce}-{depth}",
        )
        reported_tokens = count_tokens(root, model, built.text, timeout)
        tolerance = max(1, target_tokens * 0.05)
        if abs(reported_tokens - target_tokens) > tolerance:
            raise NeedleError(
                f"prompt token count {reported_tokens} is outside the 5% target band"
            )
        position = built.positions[code]
        prefix = "\n".join(built.text.splitlines()[:position])
        prefix_tokens = (
            count_tokens(root, model, prefix, timeout)
            if prefix
            else 0
        )
        token_depth = prefix_tokens / reported_tokens
        if abs(token_depth - depth) > depth_tolerance:
            raise NeedleError(
                f"token depth {token_depth:.4f} for {depth} exceeds "
                f"the {depth_tolerance} tolerance"
            )
        question = (
            f"\n\nQuestion: What is the hidden code at depth {depth}? "
            "Reply with the code only."
        )
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": built.text + question}
            ],
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
        }
        started = time.perf_counter()
        response = request_json(
            base,
            "/chat/completions",
            payload,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - started
        message = response.body["choices"][0]["message"]
        content = (message.get("content") or "").strip()
        normalized_content = " ".join(content.split())
        usage = response.body.get("usage", {})
        results.append(
            {
                "depth": depth,
                "code": code,
                "position": position,
                "prefix_tokens": prefix_tokens,
                "token_depth": token_depth,
                "ok": response.status == 200 and normalized_content == code,
                "elapsed_s": round(elapsed, 3),
                "prompt_tokens": reported_tokens,
                "prompt_tokens_usage": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "content": content[:200],
                "reasoning_len": len(
                    message.get("reasoning")
                    or message.get("reasoning_content")
                    or ""
                ),
                "question": question,
                "prompt_sha256": hashlib.sha256(
                    (built.text + question).encode("utf-8")
                ).hexdigest(),
            }
        )
    return {
        "ok": all(result["ok"] for result in results),
        "target_tokens": target_tokens,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="http://127.0.0.1:30006")
    parser.add_argument("--base")
    parser.add_argument("--model", default="mistral-5-flash")
    parser.add_argument("--target-tokens", type=int, default=950000)
    parser.add_argument("--depths", default="0.1,0.5,0.9")
    parser.add_argument("--codes")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--depth-tolerance", type=float, default=0.05)
    parser.add_argument("--nonce", default=uuid.uuid4().hex)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        depths = parse_depths(args.depths)
        codes = parse_codes(args.codes, depths)
        report = run_needle(
            args.root,
            args.base or args.root.rstrip("/") + "/v1",
            args.model,
            target_tokens=args.target_tokens,
            depths=depths,
            codes=codes,
            max_tokens=args.max_tokens,
            effort=args.effort,
            timeout=args.timeout,
            nonce=args.nonce,
            depth_tolerance=args.depth_tolerance,
        )
    except (NeedleError, APIError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError) as exc:
        print(f"ERROR malformed response: {type(exc).__name__}", file=sys.stderr)
        return 2

    report["model"] = args.model
    for result in report["results"]:
        print(
            f"RESULT depth={result['depth']} ok={result['ok']} "
            f"prompt_tokens={result['prompt_tokens']} elapsed_s={result['elapsed_s']}"
        )
    if args.out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
