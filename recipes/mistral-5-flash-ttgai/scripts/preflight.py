#!/usr/bin/env python3
"""Collect GB300 host state and evaluate the TTGAI Mistral recipe preflight."""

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
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-ttgai"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.preflight import (
    PreflightError,
    evaluate_preflight,
    parse_meminfo,
    port_available,
)
from shared.python.checkpoint import CheckpointError, validate_manifest
from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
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


def select_mistral_gpu(
    gpus: list[dict[str, Any]],
    required_uuid: str | None,
) -> dict[str, Any]:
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


def checkpoint_size(path: Path, expected_file_count: int) -> int:
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = strict_json_loads(stream.read())
        validate_manifest(manifest, expected_file_count)
    except (OSError, json.JSONDecodeError, StrictJsonError) as exc:
        raise PreflightError("invalid checkpoint manifest") from exc
    total = sum(entry["size"] for entry in manifest["entries"])
    if total <= 0:
        raise PreflightError("checkpoint manifest has no positive file sizes")
    return total


def collect_snapshot(
    checkpoint_root: Path,
    port: int,
    container_name: str,
    *,
    runner=subprocess.run,
) -> dict:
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
        "disk_free_bytes": shutil.disk_usage(checkpoint_root).free,
        "port_in_use": not port_available(port),
        "container_exists": container_exists,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "checkpoint-manifest.json",
    )
    parser.add_argument("--port", type=int, default=30006)
    parser.add_argument("--container-name", default="mistral5-vllm-ttgai")
    parser.add_argument("--gpu-uuid", default=os.environ.get("MISTRAL5_GPU_DEV"))
    parser.add_argument("--min-available-gib", type=float, default=320)
    parser.add_argument("--min-free-disk-gib", type=float, default=220)
    parser.add_argument("--allow-unvalidated", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    if not args.gpu_uuid:
        print("ERROR: GPU UUID is required; set --gpu-uuid or MISTRAL5_GPU_DEV", file=sys.stderr)
        return 2

    try:
        recipe = load_recipe(RECIPE_DIR / "recipe.yaml").data
        snapshot = collect_snapshot(args.checkpoint_root, args.port, args.container_name)
        report = evaluate_preflight(
            snapshot,
            recipe,
            checkpoint_bytes=checkpoint_size(args.manifest, recipe["model"]["files"]),
            gpu_selector=select_mistral_gpu,
            required_uuid=args.gpu_uuid,
            min_available_gib=args.min_available_gib,
            min_free_disk_gib=args.min_free_disk_gib,
            allow_unvalidated=args.allow_unvalidated,
            allow_existing=args.allow_existing,
            port=args.port,
        )
    except (OSError, RecipeError, CheckpointError, PreflightError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    for warning in report["warnings"]:
        print(f"WARNING {warning}", file=sys.stderr)
    for error in report["errors"]:
        print(f"ERROR {error}", file=sys.stderr)
    if report["ok"]:
        print(f"OK preflight profile={report['profile']}")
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
