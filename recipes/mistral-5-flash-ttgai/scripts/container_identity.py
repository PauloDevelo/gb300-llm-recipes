#!/usr/bin/env python3
"""Verify the complete identity of a Mistral container before using it."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_loads


class IdentityError(RuntimeError):
    """Raised when container identity is missing or inconsistent."""


def _mounts(model: Path, cache_dir: Path) -> list[dict[str, Any]]:
    mounts = [
        (model, "/model", False),
        (cache_dir / "flashinfer", "/root/.cache/flashinfer", True),
        (cache_dir / "triton", "/root/.triton", True),
        (cache_dir / "torch", "/root/.cache/torch", True),
        (cache_dir / "vllm", "/root/.cache/vllm", True),
    ]
    return sorted(
        [
            {
                "type": "bind",
                "source": os.path.realpath(source),
                "destination": destination,
                "rw": rw,
            }
            for source, destination, rw in mounts
        ],
        key=lambda mount: mount["destination"],
    )


def expected_identity(
    *,
    model: Path,
    cache_dir: Path,
    gpu_uuid: str,
    image_digest: str,
    port: int,
    launch_args: list[str],
) -> dict[str, Any]:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_digest):
        raise IdentityError("invalid expected image digest")
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise IdentityError("invalid expected port")
    if not launch_args or any(not isinstance(argument, str) for argument in launch_args):
        raise IdentityError("invalid expected launch arguments")
    return {
        "image_digest": image_digest,
        "launch_args": list(launch_args),
        "entrypoint": ["/opt/venv/bin/vllm"],
        "network_mode": "host",
        "port": str(port),
        "gpu_uuid": gpu_uuid,
        "environment": {
            "NVIDIA_VISIBLE_DEVICES": gpu_uuid,
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "VLLM_LOGGING_LEVEL": "INFO",
        },
        "mounts": _mounts(Path(model), Path(cache_dir)),
        "restart_policy": "no",
        "stop_timeout": 120,
        "memlock": {"soft": -1, "hard": -1},
    }


def _option_value(arguments: list[str], option: str) -> str:
    positions = [index for index, value in enumerate(arguments) if value == option]
    if len(positions) != 1 or positions[0] + 1 >= len(arguments):
        raise IdentityError(f"container {option} configuration is ambiguous")
    return arguments[positions[0] + 1]


def _actual_mounts(mounts: Any) -> list[dict[str, Any]]:
    if not isinstance(mounts, list):
        raise IdentityError("container mounts are incomplete")
    normalized = [
        {
            "type": mount["Type"],
            "source": os.path.realpath(mount["Source"]),
            "destination": mount["Destination"],
            "rw": mount["RW"],
        }
        for mount in mounts
    ]
    return sorted(normalized, key=lambda mount: mount["destination"])


def _memlock(ulimits: Any) -> dict[str, int]:
    if not isinstance(ulimits, list):
        raise IdentityError("container memlock configuration is incomplete")
    matches = [item for item in ulimits if item.get("Name") == "memlock"]
    if len(matches) != 1:
        raise IdentityError("container memlock configuration is ambiguous")
    return {"soft": matches[0]["Soft"], "hard": matches[0]["Hard"]}


def _normalize_actual(inspection: Any, expected: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(inspection, list) or len(inspection) != 1:
        raise IdentityError("expected exactly one container inspection record")
    record = inspection[0]
    config = record["Config"]
    host = record["HostConfig"]
    arguments = config["Cmd"]
    if not isinstance(arguments, list) or any(
        not isinstance(argument, str) for argument in arguments
    ):
        raise IdentityError("container launch arguments are invalid")
    requests = host["DeviceRequests"]
    if not isinstance(requests, list) or len(requests) != 1:
        raise IdentityError("container GPU request is ambiguous")
    device_ids = requests[0]["DeviceIDs"]
    if not isinstance(device_ids, list) or len(device_ids) != 1:
        raise IdentityError("container GPU UUID is ambiguous")
    capabilities = requests[0].get("Capabilities", [])
    if not any(
        "gpu" in group
        for group in capabilities
        if isinstance(group, list)
    ):
        raise IdentityError("container GPU capabilities do not match the recipe")
    environment = {}
    for item in config.get("Env", []):
        if isinstance(item, str) and "=" in item:
            key, value = item.split("=", 1)
            environment[key] = value
    return {
        "image_digest": record["Image"],
        "launch_args": arguments,
        "entrypoint": config["Entrypoint"],
        "network_mode": host["NetworkMode"],
        "port": _option_value(arguments, "--port"),
        "gpu_uuid": device_ids[0],
        "environment": {
            key: environment.get(key)
            for key in expected["environment"]
        },
        "mounts": _actual_mounts(record["Mounts"]),
        "restart_policy": host["RestartPolicy"]["Name"],
        "stop_timeout": config["StopTimeout"],
        "memlock": _memlock(host["Ulimits"]),
    }


def verify_container_identity(inspection: Any, expected: dict[str, Any]) -> None:
    """Compare normalized Docker identity with the expected recipe identity."""

    try:
        actual = _normalize_actual(inspection, expected)
    except (KeyError, TypeError, IndexError):
        raise IdentityError("container identity is incomplete") from None
    for key, expected_value in expected.items():
        actual_value = actual[key]
        if type(actual_value) is not type(expected_value) or actual_value != expected_value:
            raise IdentityError(f"container {key} does not match the recipe")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", default="docker")
    parser.add_argument("--container-name", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--launch-arg", action="append", required=True)
    args = parser.parse_args(argv)
    try:
        expected = expected_identity(
            model=args.model,
            cache_dir=args.cache_dir,
            gpu_uuid=args.gpu_uuid,
            image_digest=args.image_digest,
            port=args.port,
            launch_args=args.launch_arg,
        )
        result = subprocess.run(
            [args.docker, "inspect", "--type", "container", args.container_name],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if result.returncode != 0:
            raise IdentityError("docker inspect failed")
        inspection = strict_json_loads(result.stdout)
        verify_container_identity(inspection, expected)
    except (OSError, subprocess.SubprocessError):
        print("ERROR docker inspect failed", file=sys.stderr)
        return 2
    except (IdentityError, StrictJsonError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2
    print("OK container identity verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
