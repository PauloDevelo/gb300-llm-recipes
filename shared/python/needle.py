"""Deterministic non-repeating long-context needle prompts."""

import hashlib
from dataclasses import dataclass


class NeedleError(ValueError):
    """Raised when needle specifications are invalid."""


@dataclass(frozen=True)
class PromptBuild:
    text: str
    positions: dict[str, int]


def filler_lines(count: int, *, nonce: str) -> list[str]:
    """Return deterministic unique filler lines for a nonce."""

    if count < 0:
        raise NeedleError("filler line count must not be negative")
    lines = []
    for index in range(count):
        digest = hashlib.sha256(f"{nonce}:{index}".encode("utf-8")).hexdigest()
        lines.append(
            f"Line {index}: {digest} lorem ipsum dolor sit amet, "
            "consectetur adipiscing elit."
        )
    return lines


def build_prompt(
    line_count: int,
    specifications: tuple[tuple[float, str], ...],
    *,
    nonce: str,
) -> PromptBuild:
    """Insert coded needles and return zero-based prompt line positions."""

    if line_count < 1:
        raise NeedleError("line_count must be positive")
    specs = list(specifications)
    depths = [depth for depth, _ in specs]
    codes = [code for _, code in specs]
    if len(set(depths)) != len(depths):
        raise NeedleError("needle depths must be unique")
    if len(set(codes)) != len(codes) or any(not code for code in codes):
        raise NeedleError("needle codes must be non-empty and unique")
    if any(not 0 < depth < 1 for depth in depths):
        raise NeedleError("needle depths must be between 0 and 1")

    lines = filler_lines(line_count, nonce=nonce)
    positions = {}
    for offset, (depth, code) in enumerate(sorted(specs)):
        filler_index = min(line_count - 1, max(0, int(line_count * depth)))
        prompt_index = filler_index + offset
        if prompt_index > len(lines):
            raise NeedleError("needle position is outside the prompt")
        lines.insert(
            prompt_index,
            f"Hidden code at depth {depth}: the code is {code}.",
        )
        positions[code] = prompt_index
    return PromptBuild(text="\n".join(lines), positions=positions)
