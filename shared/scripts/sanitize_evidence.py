#!/usr/bin/env python3
"""Sanitize one evidence file without printing its contents."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.sanitize import sanitize_json, sanitize_text
from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.security import SecurityError, scan_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--denylist-file", type=Path)
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must differ")

    try:
        literals = (
            tuple(
                line.strip()
                for line in args.denylist_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if args.denylist_file
            else ()
        )
        if args.input.suffix.lower() == ".json":
            data = strict_json_loads(args.input.read_text(encoding="utf-8"))
            sanitized = sanitize_json(data, extra_literals=literals)
            rendered = strict_json_dumps(sanitized, indent=2) + "\n"
        else:
            rendered = sanitize_text(
                args.input.read_text(encoding="utf-8"),
                extra_literals=literals,
            )
        findings = scan_text(
            rendered,
            path="<sanitized>",
            extra_literals=literals,
        )
        if findings:
            for finding in findings:
                print(str(finding), file=sys.stderr)
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    except (OSError, json.JSONDecodeError, StrictJsonError, SecurityError) as exc:
        print(f"ERROR {type(exc).__name__}", file=sys.stderr)
        return 2
    print("sanitized 1 file")
    return 0


if __name__ == "__main__":
    sys.exit(main())
