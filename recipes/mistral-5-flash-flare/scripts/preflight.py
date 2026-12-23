#!/usr/bin/env python3
"""Collect GB300 host state and evaluate the Mistral 5 Flash Flare recipe preflight."""

import argparse
import csv
import json
import math
import mmap
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-flare"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.preflight import (
    PreflightError,
    evaluate_preflight,
    parse_meminfo,
    port_available,
)
from shared.python.recipes import RecipeError, load_recipe


GPU_UUID_PATTERN = re.compile(
    r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def _page_size() -> int:
    fallback = getattr(mmap, "PAGESIZE", 4096)
    if not isinstance(fallback, int) or fallback <= 0:
        fallback = 4096
    try:
        value = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return fallback
    return int(value) if isinstance(value, int) and value > 0 else fallback


def select_flare_gpu(gpus: list[dict[str, Any]], required_uuid: str | None) -> dict[str, Any]:
    if not required_uuid or not GPU_UUID_PATTERN.fullmatch(required_uuid):
        raise PreflightError("a valid GPU UUID is required")
    candidates = []
    for gpu in gpus:
        try:
            memory = float(gpu.get("memory.total", 0))
        except (TypeError, ValueError):
            continue
        if (
            gpu.get("uuid") == required_uuid
            and "gb300" in str(gpu.get("name", "")).lower()
            and str(gpu.get("addressing_mode", "")).upper() == "ATS"
            and math.isfinite(memory)
            and memory >= 240 * 1024
        ):
            candidates.append(gpu)
    if not candidates:
        raise PreflightError("GPU UUID did not match a compatible ATS GB300")
    if len(candidates) > 1:
        raise PreflightError("GPU UUID matched multiple container records")
    return candidates[0]


def manifest_package_bytes(path: Path, expected_file_count: int) -> dict[str, Any]:
    try:
        manifest = strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, StrictJsonError) as exc:
        raise PreflightError("invalid core manifest") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise PreflightError("unsupported core manifest schema")
    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != expected_file_count:
        raise PreflightError("core manifest file count does not match recipe")
    if manifest.get("file_count") != len(files):
        raise PreflightError("core manifest file_count mismatch")
    total = 0
    for entry in files:
        if not isinstance(entry, dict):
            raise PreflightError("core manifest entries must be objects")
        size = entry.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise PreflightError("core manifest has an invalid file size")
        total += size
    package_bytes = manifest.get("package_bytes")
    if (
        not isinstance(package_bytes, int)
        or isinstance(package_bytes, bool)
        or package_bytes <= 0
        or package_bytes != total
    ):
        raise PreflightError("core manifest package_bytes mismatch")
    return manifest


def _existing_parent(path: Path) -> Path:
    current = path.resolve()
    while not current.exists():
        if current.parent == current:
            raise PreflightError("core cache has no existing parent directory")
        current = current.parent
    if not current.is_dir():
        raise PreflightError("core cache parent is not a directory")
    return current


def collect_snapshot(
    core_cache: Path,
    port: int,
    container_name: str,
    *,
    runner=subprocess.run,
) -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,uuid,memory.total,driver_version,addressing_mode",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = runner(command, capture_output=True, text=True, timeout=20, check=False)
    except (subprocess.SubprocessError, OSError):
        raise PreflightError("nvidia-smi inventory failed") from None
    if result.returncode != 0:
        raise PreflightError("nvidia-smi inventory failed")
    gpus = []
    driver_version = None
    for row in csv.reader((result.stdout or "").splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 5:
            raise PreflightError("unexpected nvidia-smi inventory format")
        name, uuid, memory, driver, addressing = (value.strip() for value in row)
        driver_version = driver_version or driver
        gpus.append(
            {
                "name": name,
                "uuid": uuid,
                "memory.total": float(memory),
                "addressing_mode": addressing,
            }
        )
    if not driver_version:
        raise PreflightError("nvidia-smi returned no GPUs")

    params = Path("/proc/driver/nvidia/params").read_text(encoding="utf-8")
    match = re.search(r"^CoherentGPUMemoryMode:\s*(.*)$", params, re.MULTILINE)
    if not match:
        raise PreflightError("CoherentGPUMemoryMode is unavailable")
    coherency_parameter = match.group(1).strip()
    meminfo = parse_meminfo(Path("/proc/meminfo").read_text(encoding="utf-8"))
    existing_parent = _existing_parent(core_cache)

    try:
        inspected = runner(
            ["docker", "inspect", "--type", "container", container_name],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        raise PreflightError("docker inspect failed") from None
    if inspected.returncode == 0:
        container_exists = True
    elif "no such" in (inspected.stderr or "").lower():
        container_exists = False
    else:
        raise PreflightError("docker inspect failed")

    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "page_size": _page_size(),
        "driver_version": driver_version,
        "coherency_parameter": coherency_parameter,
        "gpus": gpus,
        "meminfo": meminfo,
        "disk_free_bytes": shutil.disk_usage(existing_parent).free,
        "port_in_use": not port_available(port),
        "container_exists": container_exists,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-cache", type=Path, required=True)
    parser.add_argument("--core-rel")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "core-manifest.json",
    )
    parser.add_argument("--port", type=int, default=30006)
    parser.add_argument("--container-name", default="mistral5-flare")
    parser.add_argument("--gpu-uuid", default=os.environ.get("FLARE_GPU_DEV"))
    parser.add_argument("--min-available-gib", type=float, default=256)
    parser.add_argument("--min-free-disk-gib", type=float)
    parser.add_argument("--allow-unvalidated", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if not args.gpu_uuid:
        print("ERROR: GPU UUID is required; set --gpu-uuid or FLARE_GPU_DEV", file=sys.stderr)
        return 2

    try:
        recipe = load_recipe(RECIPE_DIR / "recipe.yaml").data
        manifest = manifest_package_bytes(args.manifest, recipe["model"]["files"])
        core_rel = args.core_rel or manifest.get("core_rel")
        if not isinstance(core_rel, str) or not core_rel:
            raise PreflightError("core relative path is required")
        core_file = args.core_cache / core_rel
        core_present = core_file.is_file()
        min_disk = args.min_free_disk_gib
        if min_disk is None:
            min_disk = 24 if core_present else 240
        snapshot = collect_snapshot(args.core_cache, args.port, args.container_name)
        report = evaluate_preflight(
            snapshot,
            recipe,
            checkpoint_bytes=manifest["package_bytes"],
            gpu_selector=select_flare_gpu,
            required_uuid=args.gpu_uuid,
            min_available_gib=args.min_available_gib,
            min_free_disk_gib=min_disk,
            allow_unvalidated=args.allow_unvalidated,
            allow_existing=args.allow_existing,
            port=args.port,
        )
        report["core_present"] = core_present
    except (OSError, RecipeError, PreflightError, StrictJsonError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    for warning in report["warnings"]:
        print(f"WARNING {warning}", file=sys.stderr)
    for error in report["errors"]:
        print(f"ERROR {error}", file=sys.stderr)
    if report["ok"]:
        print(f"OK preflight profile={report['profile']} core_present={str(report['core_present']).lower()}")
    if args.json_out:
        try:
            rendered = strict_json_dumps(report, indent=2) + "\n"
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(rendered, encoding="utf-8")
        except (OSError, StrictJsonError) as exc:
            print(f"ERROR could not write evidence: {type(exc).__name__}", file=sys.stderr)
            return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
