#!/usr/bin/env python3
"""Download the pinned checkpoint with hf and verify it afterward."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-ttgai"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.checkpoint import (
    CheckpointError,
    validate_checkpoint_destination,
    validate_manifest,
    verify_checkpoint,
)
from shared.python.recipes import RecipeError, load_recipe
from shared.python.sanitize import sanitize_json
from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.security import SecurityError, scan_text


def download_checkpoint(
    *,
    model: str,
    revision: str,
    local_dir: Path,
    manifest: dict,
    expected_file_count: int,
    max_workers: int = 4,
    dry_run: bool = False,
    cache_dir: Path | None = None,
    hf_executable: str = "hf",
    runner=subprocess.run,
) -> dict:
    if manifest.get("model") != model:
        raise CheckpointError("model mismatch between request and manifest")
    if manifest.get("revision") != revision:
        raise CheckpointError("revision mismatch between request and manifest")
    validate_manifest(manifest, expected_file_count)
    validate_checkpoint_destination(local_dir, manifest)
    if (
        not isinstance(max_workers, int)
        or isinstance(max_workers, bool)
        or max_workers < 1
    ):
        raise CheckpointError("max_workers must be a positive integer")
    hf_home = cache_dir or local_dir.parent / f"{local_dir.name}-hf-cache"
    try:
        hf_home.resolve().relative_to(local_dir.resolve())
    except ValueError:
        pass
    else:
        raise CheckpointError("HF_HOME must be outside the checkpoint directory")
    env = os.environ.copy()
    env["HF_HOME"] = str(hf_home)

    command = [
        hf_executable,
        "download",
        model,
        "--type",
        "model",
        "--revision",
        revision,
        "--local-dir",
        str(local_dir),
        "--max-workers",
        str(max_workers),
    ]
    try:
        planned = runner(
            [*command, "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
    except (subprocess.SubprocessError, OSError):
        raise CheckpointError("hf dry-run command failed") from None
    output = (planned.stdout or "") + (planned.stderr or "")
    matches = re.findall(r"Fetching\s+(\d+)\s+files?", output)
    if planned.returncode != 0 or len(matches) != 1:
        raise CheckpointError("could not determine one unambiguous planned download file count")
    planned_files = int(matches[0])
    if planned_files != expected_file_count:
        raise CheckpointError(
            f"planned file count {planned_files} does not match manifest {expected_file_count}"
        )
    if dry_run:
        return {"ok": True, "planned_files": planned_files, "downloaded": False}

    validate_checkpoint_destination(local_dir, manifest)
    local_dir.mkdir(parents=True, exist_ok=True)
    hf_home.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = runner(command, capture_output=True, text=True, check=False, env=env)
    except (subprocess.SubprocessError, OSError):
        raise CheckpointError("hf download command failed") from None
    if downloaded.returncode != 0:
        raise CheckpointError(f"hf download failed with status {downloaded.returncode}")
    verification = verify_checkpoint(local_dir, manifest, expected_file_count)
    return {
        "ok": verification["ok"],
        "planned_files": planned_files,
        "downloaded": True,
        "verification": verification,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "checkpoint-manifest.json",
    )
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--hf-executable", default="hf")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        recipe = load_recipe(RECIPE_DIR / "recipe.yaml").data
        with args.manifest.open(encoding="utf-8") as stream:
            manifest = strict_json_loads(stream.read())
        report = download_checkpoint(
            model=args.model or recipe["model"]["id"],
            revision=args.revision or recipe["model"]["revision"],
            local_dir=args.local_dir,
            manifest=manifest,
            expected_file_count=recipe["model"]["files"],
            max_workers=args.max_workers,
            dry_run=args.dry_run,
            cache_dir=args.hf_home,
            hf_executable=args.hf_executable,
        )
    except (OSError, json.JSONDecodeError, StrictJsonError, RecipeError, CheckpointError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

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

    if args.dry_run:
        print(f"PLANNED files={report['planned_files']}")
    else:
        print(f"RESULT ok={report['ok']} files={report['planned_files']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
