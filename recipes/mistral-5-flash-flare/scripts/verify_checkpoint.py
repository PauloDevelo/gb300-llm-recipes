#!/usr/bin/env python3
"""Verify a downloaded Mistral 5 Flash Flare core against its pinned manifest."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
RECIPE_DIR = ROOT / "recipes" / "mistral-5-flash-flare"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads
from shared.python.sanitize import sanitize_json
from shared.python.security import SecurityError, scan_text


class VerifyError(ValueError):
    """Raised when the downloaded core or its signature metadata is invalid."""


def _require_manifest(manifest: Any) -> dict[str, Any]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise VerifyError("unsupported core manifest schema")
    for key in (
        "core_id",
        "publisher_namespace",
        "publisher_fingerprint",
        "core_rel",
    ):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise VerifyError(f"core manifest is missing {key}")
    return manifest


def inspect_core(
    *,
    image_digest: str,
    core_cache: Path,
    core_rel: str,
    trust_dir: Path,
    runner=subprocess.run,
) -> dict[str, Any]:
    if not image_digest.startswith("sha256:") or len(image_digest) != 71:
        raise VerifyError("image_digest must be an exact sha256 image ID")
    if not (core_cache / core_rel).is_file():
        raise VerifyError("core model.safetensors is missing under core cache")
    if not (trust_dir / "publisher.json").is_file() or not (trust_dir / "trust.toml").is_file():
        raise VerifyError("Flare trust store files are missing")
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "/usr/bin/flare",
        "--mount",
        f"type=bind,src={core_cache},dst=/cores,readonly",
        "--mount",
        f"type=bind,src={trust_dir},dst=/trust,readonly",
        image_digest,
        "inspect",
        f"/cores/{core_rel}",
        "--publisher-keys",
        "/trust/publisher.json",
        "--trust-store",
        "/trust/trust.toml",
        "--json",
    ]
    try:
        result = runner(command, capture_output=True, text=True, check=False, timeout=600)
    except (subprocess.SubprocessError, OSError) as exc:
        raise VerifyError("flare inspect could not run") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        if detail:
            print(detail[-2000:], file=sys.stderr)
        raise VerifyError(f"flare inspect failed with status {result.returncode}")
    try:
        document = strict_json_loads(result.stdout or "")
    except (json.JSONDecodeError, StrictJsonError) as exc:
        raise VerifyError("flare inspect returned invalid JSON") from exc
    if not isinstance(document, dict):
        raise VerifyError("flare inspect output is not an object")
    return document


def validate_inspect(document: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    core = document.get("core")
    model = document.get("model")
    if not isinstance(core, dict) or not isinstance(model, dict):
        raise VerifyError("inspect output is missing core/model sections")
    if core.get("signatures_verified") is not True:
        raise VerifyError("core signatures were not verified")
    if core.get("core_id") != manifest["core_id"]:
        raise VerifyError("core ID does not match the pinned manifest")
    publisher = core.get("publisher")
    if not isinstance(publisher, dict):
        raise VerifyError("inspect output has no publisher")
    if publisher.get("namespace") != manifest["publisher_namespace"]:
        raise VerifyError("publisher namespace does not match the pinned manifest")
    if publisher.get("fingerprint") != manifest["publisher_fingerprint"]:
        raise VerifyError("publisher fingerprint does not match the pinned manifest")
    if model.get("max_sequence_tokens") != 1048576:
        raise VerifyError("core does not advertise the 1,048,576-token context")
    return {
        "ok": True,
        "core_id": core.get("core_id"),
        "signatures_verified": True,
        "publisher": {
            "name": publisher.get("name"),
            "namespace": publisher.get("namespace"),
            "fingerprint": publisher.get("fingerprint"),
        },
        "model": {
            "model_id": model.get("model_id"),
            "identity": model.get("identity"),
            "max_sequence_tokens": model.get("max_sequence_tokens"),
            "max_active": model.get("max_active"),
            "prefill_chunk_size": model.get("prefill_chunk_size"),
        },
        "cache": document.get("cache"),
        "speculation": document.get("speculation"),
        "core_bytes": core.get("bytes"),
        "companion_count": len(core.get("companions") or []),
    }


def verify_checkpoint(
    *,
    image_digest: str,
    core_cache: Path,
    core_rel: str,
    trust_dir: Path,
    manifest: dict[str, Any],
    runner=subprocess.run,
) -> dict[str, Any]:
    manifest = _require_manifest(manifest)
    document = inspect_core(
        image_digest=image_digest,
        core_cache=core_cache,
        core_rel=core_rel,
        trust_dir=trust_dir,
        runner=runner,
    )
    report = validate_inspect(document, manifest)
    report["repository"] = manifest.get("repository")
    report["revision"] = manifest.get("revision")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-digest", required=True)
    parser.add_argument("--core-cache", type=Path, required=True)
    parser.add_argument("--core-rel")
    parser.add_argument("--trust-dir", type=Path, default=Path("/var/lib/flare/trust"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RECIPE_DIR / "evidence" / "core-manifest.json",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = _require_manifest(
            strict_json_loads(args.manifest.read_text(encoding="utf-8"))
        )
        core_rel = args.core_rel or manifest["core_rel"]
        report = verify_checkpoint(
            image_digest=args.image_digest,
            core_cache=args.core_cache,
            core_rel=core_rel,
            trust_dir=args.trust_dir,
            manifest=manifest,
        )
    except (OSError, json.JSONDecodeError, StrictJsonError, VerifyError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    try:
        report = sanitize_json(report)
        rendered = strict_json_dumps(report, indent=2) + "\n"
        findings = scan_text(rendered, path="<verify-report>")
    except (TypeError, ValueError, SecurityError):
        print("ERROR invalid verify report", file=sys.stderr)
        return 2
    if findings:
        print("ERROR verify report contains residual sensitive data", file=sys.stderr)
        return 2
    print(f"RESULT ok=true core_id={report['core_id']} signatures_verified=true")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
