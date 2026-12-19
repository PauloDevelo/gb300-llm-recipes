#!/usr/bin/env python3
"""Run the test suite of every discovered repository recipe."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import RecipeError, discover_recipes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    root = args.root.resolve()

    try:
        recipes = discover_recipes(root)
    except RecipeError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    if not recipes:
        print("ERROR no recipes found", file=sys.stderr)
        return 2

    failed = False
    for recipe in recipes:
        tests = recipe.path.parent / "tests"
        if not tests.is_dir() or not any(tests.glob("test_*.py")):
            print(f"ERROR {recipe.id}: recipe tests are missing", file=sys.stderr)
            failed = True
            continue
        relative_tests = tests.relative_to(root).as_posix()
        print(f"RUN {recipe.id}: {relative_tests}", flush=True)
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    relative_tests,
                    "-p",
                    "test_*.py",
                    "-v",
                ],
                cwd=root,
                check=False,
            )
        except OSError as exc:
            print(f"ERROR {recipe.id}: cannot run tests: {exc}", file=sys.stderr)
            failed = True
            continue
        if result.returncode != 0:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
