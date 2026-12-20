#!/usr/bin/env python3
"""Verify the Mistral checkpoint against its pinned sanitized manifest."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-ttgai"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.checkpoint import CheckpointError, verify_checkpoint
from shared.python.recipes import RecipeError, load_recipe
from shared.python.sanitize import sanitize_json
from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.security import SecurityError, scan_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "checkpoint-manifest.json",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    try:
        recipe = load_recipe(RECIPE_DIR / "recipe.yaml").data
        with args.manifest.open(encoding="utf-8") as stream:
            manifest = strict_json_loads(stream.read())
        if manifest.get("model") != recipe["model"]["id"]:
            raise CheckpointError("model mismatch between recipe and manifest")
        if manifest.get("revision") != recipe["model"]["revision"]:
            raise CheckpointError("revision mismatch between recipe and manifest")
        report = verify_checkpoint(
            args.checkpoint_root,
            manifest,
            recipe["model"]["files"],
        )
    except (OSError, json.JSONDecodeError, StrictJsonError, RecipeError, CheckpointError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    report = {
        "model": manifest["model"],
        "revision": manifest["revision"],
        **report,
    }
    try:
        report = sanitize_json(report)
        rendered = strict_json_dumps(report, indent=2) + "\n"
        findings = scan_text(rendered, path="<checkpoint-report>")
    except (TypeError, ValueError, SecurityError):
        print("ERROR invalid checkpoint report", file=sys.stderr)
        return 2
    if findings:
        print("ERROR checkpoint report contains residual sensitive data", file=sys.stderr)
        return 2

    for result in report["results"]:
        print(f"{result['status']:15s} {result['path']}")
    if report["extras"]:
        print(f"EXTRA FILES: {report['extras']}")
    if report["symlinks"]:
        print(f"SYMLINKS: {report['symlinks']}")
    if report["errors"]:
        print(f"SCAN ERRORS: {report['errors']}")
    print(
        f"RESULT ok={report['ok']} files={report['file_count']} "
        f"extras={len(report['extras'])} symlinks={len(report['symlinks'])} "
        f"errors={len(report['errors'])}"
    )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
