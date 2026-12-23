#!/usr/bin/env python3
"""Plan and download the pinned signed Mistral 5 Flash Flare core."""

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-flare"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.recipes import RecipeError, load_recipe
from shared.python.sanitize import sanitize_json
from shared.python.security import SecurityError, scan_text


class DownloadError(ValueError):
    """Raised when the Flare core plan or transfer cannot be validated."""


def _api_files(repository: str, revision: str, *, opener=urllib.request.urlopen) -> dict[str, dict[str, Any]]:
    url = f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true"
    try:
        with opener(url, timeout=60) as response:
            payload = strict_json_loads(response.read())
    except (OSError, urllib.error.URLError, json.JSONDecodeError, StrictJsonError) as exc:
        raise DownloadError("cannot read the Hub revision metadata") from exc
    if not isinstance(payload, dict):
        raise DownloadError("Hub revision metadata is not an object")
    actual_sha = payload.get("sha")
    if actual_sha != revision:
        raise DownloadError("Hub revision does not resolve to the pinned commit")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list) or not siblings:
        raise DownloadError("Hub revision contains no files")
    files: dict[str, dict[str, Any]] = {}
    for entry in siblings:
        if not isinstance(entry, dict):
            raise DownloadError("Hub file entry is not an object")
        name = entry.get("rfilename")
        size = entry.get("size")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            or name in files
        ):
            raise DownloadError("Hub file entry has invalid name or size")
        lfs = entry.get("lfs")
        sha256 = lfs.get("sha256") if isinstance(lfs, dict) else None
        if sha256 is not None and (
            not isinstance(sha256, str) or len(sha256) != 64
        ):
            raise DownloadError("Hub file has invalid LFS sha256")
        files[name] = {"size": size, "sha256": sha256}
    return files


def build_plan(
    manifest: dict[str, Any],
    *,
    repository: str,
    revision: str,
    opener=urllib.request.urlopen,
) -> dict[str, Any]:
    if manifest.get("schema_version") != 1:
        raise DownloadError("unsupported core manifest schema")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise DownloadError("core manifest has no files")
    expected: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise DownloadError("core manifest entry is not an object")
        name = entry.get("path")
        size = entry.get("size")
        sha256 = entry.get("sha256")
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size <= 0
            or name in expected
        ):
            raise DownloadError("core manifest entry has invalid path or size")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise DownloadError("core manifest entry has invalid sha256")
        expected[name] = entry
    remote = _api_files(repository, revision, opener=opener)
    if len(remote) != len(expected):
        raise DownloadError(
            f"planned file count {len(remote)} does not match manifest {len(expected)}"
        )
    if set(remote) != set(expected):
        raise DownloadError("Hub file list differs from the pinned manifest")
    for name, remote_entry in remote.items():
        local_entry = expected[name]
        if remote_entry["size"] != local_entry["size"]:
            raise DownloadError(f"Hub size mismatch for {name}")
        if (
            remote_entry["sha256"] is not None
            and remote_entry["sha256"] != local_entry["sha256"]
        ):
            raise DownloadError(f"Hub sha256 mismatch for {name}")
    return {
        "ok": True,
        "repository": repository,
        "revision": revision,
        "planned_files": len(remote),
        "package_bytes": sum(item["size"] for item in expected.values()),
        "manifest_files": len(expected),
    }


def download_core(
    *,
    image_digest: str,
    repository: str,
    revision: str,
    core_cache: Path,
    transport_cache: Path,
    trust_dir: Path,
    filename: str = "model.safetensors",
    runner=subprocess.run,
) -> dict[str, Any]:
    if not image_digest.startswith("sha256:") or len(image_digest) != 71:
        raise DownloadError("image_digest must be an exact sha256 image ID")
    core_cache.mkdir(parents=True, exist_ok=True)
    transport_cache.mkdir(parents=True, exist_ok=True)
    if not (trust_dir / "publisher.json").is_file() or not (trust_dir / "trust.toml").is_file():
        raise DownloadError("Flare trust store files are missing")
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "host",
        "--entrypoint",
        "/usr/bin/flare",
        "--mount",
        f"type=bind,src={core_cache},dst=/cores",
        "--mount",
        f"type=bind,src={transport_cache},dst=/hf",
        "--mount",
        f"type=bind,src={trust_dir},dst=/trust,readonly",
        image_digest,
        "download",
        repository,
        "--revision",
        revision,
        "--filename",
        filename,
        "--core-cache",
        "/cores",
        "--cache-dir",
        "/hf",
        "--publisher-keys",
        "/trust/publisher.json",
        "--trust-store",
        "/trust/trust.toml",
    ]
    try:
        result = runner(command, capture_output=True, text=True, check=False, timeout=43200)
    except (subprocess.SubprocessError, OSError) as exc:
        raise DownloadError("flare download command could not run") from exc
    if result.returncode != 0:
        detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()
        if detail:
            print(detail[-2000:], file=sys.stderr)
        raise DownloadError(f"flare download failed with status {result.returncode}")
    return {"ok": True, "downloaded": True, "repository": repository, "revision": revision}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--repository")
    parser.add_argument("--revision")
    parser.add_argument("--image-digest")
    parser.add_argument("--core-cache", type=Path)
    parser.add_argument("--transport-cache", type=Path)
    parser.add_argument("--trust-dir", type=Path, default=Path("/var/lib/flare/trust"))
    parser.add_argument("--filename", default="model.safetensors")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "core-manifest.json",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        recipe = load_recipe(RECIPE_DIR / "recipe.yaml").data
        manifest = strict_json_loads(args.manifest.read_text(encoding="utf-8"))
        repository = args.repository or recipe["model"]["id"]
        revision = args.revision or recipe["model"]["revision"]
        plan = build_plan(
            manifest,
            repository=repository,
            revision=revision,
        )
        report = dict(plan)
        if args.plan_only:
            report["downloaded"] = False
        else:
            if args.core_cache is None or args.transport_cache is None:
                raise DownloadError("--core-cache and --transport-cache are required for download")
            if args.image_digest is None:
                raise DownloadError("--image-digest is required for download")
            result = download_core(
                image_digest=args.image_digest,
                repository=repository,
                revision=revision,
                core_cache=args.core_cache,
                transport_cache=args.transport_cache,
                trust_dir=args.trust_dir,
                filename=args.filename,
            )
            report.update(result)
    except (OSError, RecipeError, DownloadError, json.JSONDecodeError, StrictJsonError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    try:
        report = sanitize_json(report)
        rendered = strict_json_dumps(report, indent=2) + "\n"
        findings = scan_text(rendered, path="<download-report>")
    except (TypeError, ValueError, SecurityError):
        print("ERROR invalid download report", file=sys.stderr)
        return 2
    if findings:
        print("ERROR download report contains residual sensitive data", file=sys.stderr)
        return 2
    if args.plan_only:
        print(f"PLANNED files={report['planned_files']}")
    else:
        print(f"RESULT ok={report['ok']} files={report['planned_files']}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
