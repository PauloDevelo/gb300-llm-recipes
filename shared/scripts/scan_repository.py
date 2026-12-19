#!/usr/bin/env python3
"""Scan a worktree and its git history without printing sensitive values."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps
from shared.python.security import SecurityError, scan_history, scan_worktree


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--skip-history", action="store_true")
    parser.add_argument("--denylist-file", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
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
        findings = scan_worktree(args.root, extra_literals=literals)
        if not args.skip_history:
            findings.extend(scan_history(args.root, extra_literals=literals))
    except (OSError, SecurityError) as exc:
        print(f"ERROR {type(exc).__name__}", file=sys.stderr)
        return 2

    for finding in findings:
        print(str(finding))
    if args.json_out:
        try:
            rendered = strict_json_dumps(
                [asdict(finding) for finding in findings],
                indent=2,
            ) + "\n"
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR {type(exc).__name__}", file=sys.stderr)
            return 2
    if findings:
        return 1
    print("OK no findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
