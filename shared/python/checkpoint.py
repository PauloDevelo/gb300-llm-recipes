"""Checkpoint verification with mandatory hashes and strict containment."""

import hashlib
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any


class CheckpointError(ValueError):
    """Raised when a checkpoint manifest or directory is invalid."""


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    """Hash a file without loading it all into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _contained_file(root: Path, relative: str) -> Path | None:
    if not relative or "\\" in relative or re.match(r"^[A-Za-z]:", relative):
        return None
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts:
        return None
    candidate = root.joinpath(*pure.parts)
    try:
        candidate.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return None
    return candidate


def _validate_entry(entry: Any) -> tuple[str, int, str]:
    if not isinstance(entry, dict):
        raise CheckpointError("every checkpoint entry must be an object")
    path = entry.get("path")
    size = entry.get("size")
    verification = entry.get("verification")
    sha256 = entry.get("sha256")
    if not isinstance(path, str) or not path:
        raise CheckpointError("checkpoint entry requires a path")
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise CheckpointError(f"checkpoint entry {path} requires a non-negative size")
    if verification != "sha256":
        raise CheckpointError(f"checkpoint entry {path} requires SHA256 verification")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise CheckpointError(f"checkpoint entry {path} requires a SHA256 digest")
    return path, size, sha256


def validate_manifest(
    manifest: dict[str, Any],
    expected_file_count: int | None = None,
) -> list[tuple[str, int, str]]:
    """Validate manifest counts, entries, and unique paths."""

    if not isinstance(manifest, dict):
        raise CheckpointError("checkpoint manifest must be an object")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise CheckpointError("checkpoint manifest is empty or has no entries array")
    count = manifest.get("file_count")
    if count is not None and (
        not isinstance(count, int) or isinstance(count, bool) or count <= 0
    ):
        raise CheckpointError("file_count must be a positive integer")
    if count is not None and count != len(entries):
        raise CheckpointError("file_count does not match the manifest entries")
    if expected_file_count is not None:
        if (
            not isinstance(expected_file_count, int)
            or isinstance(expected_file_count, bool)
            or expected_file_count <= 0
        ):
            raise CheckpointError("recipe model file count must be a positive integer")
        if count != expected_file_count:
            raise CheckpointError("file_count does not match the recipe model files")
    validated = [_validate_entry(entry) for entry in entries]
    expected_paths = {entry[0] for entry in validated}
    if len(expected_paths) != len(validated):
        raise CheckpointError("checkpoint manifest contains duplicate paths")
    return validated


def _error_path(root: Path, filename: str | None) -> str:
    if not filename:
        return "<unknown>"
    try:
        return Path(filename).relative_to(root).as_posix()
    except (OSError, ValueError):
        return "<unknown>"


def _walk(root: Path) -> tuple[list[str], list[str], list[dict[str, str]]]:
    files: list[str] = []
    symlinks: list[str] = []
    errors: list[dict[str, str]] = []

    def onerror(exc: OSError) -> None:
        errors.append(
            {
                "path": _error_path(root, getattr(exc, "filename", None)),
                "error_type": type(exc).__name__,
            }
        )

    for directory, dirnames, filenames in os.walk(
        root,
        followlinks=False,
        onerror=onerror,
    ):
        for name in [*dirnames, *filenames]:
            path = Path(directory) / name
            if path.is_symlink():
                symlinks.append(path.relative_to(root).as_posix())
        for filename in filenames:
            path = Path(directory) / filename
            if not path.is_symlink():
                files.append(path.relative_to(root).as_posix())
    return sorted(files), sorted(symlinks), errors


def validate_checkpoint_destination(root: Path, manifest: dict[str, Any]) -> None:
    """Reject unsafe destination components and existing content before transfer."""

    validated = validate_manifest(manifest)
    root = Path(root)
    if ".." in root.parts:
        raise CheckpointError("checkpoint destination must not contain traversal")
    absolute = Path(os.path.abspath(root))
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise CheckpointError(
                "checkpoint destination must not contain symlink components"
            )
    if root.exists() and not root.is_dir():
        raise CheckpointError("checkpoint destination must be a directory")
    if not root.exists():
        return

    files, symlinks, errors = _walk(root)
    if symlinks:
        raise CheckpointError("checkpoint destination contains symlinks")
    if errors:
        raise CheckpointError("checkpoint destination could not be scanned")
    expected_paths = {entry[0] for entry in validated}
    if any(relative not in expected_paths for relative in files):
        raise CheckpointError("checkpoint destination contains unexpected files")
    for relative in expected_paths:
        if _contained_file(root, relative) is None:
            raise CheckpointError("checkpoint destination contains an unsafe entry path")


def verify_checkpoint(
    root: Path,
    manifest: dict[str, Any],
    expected_file_count: int | None = None,
) -> dict[str, Any]:
    """Verify every file by size and SHA256 and reject unscannable content."""

    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise CheckpointError("checkpoint root must be a real directory, not a symlink")
    validated = validate_manifest(manifest, expected_file_count)
    expected_paths = {entry[0] for entry in validated}

    results = []
    for relative, expected_size, expected_sha in sorted(validated):
        record: dict[str, Any] = {
            "path": relative,
            "expected_size": expected_size,
            "expected_sha256": expected_sha,
        }
        candidate = _contained_file(root, relative)
        if candidate is None or candidate.is_symlink():
            record["status"] = "UNSAFE_PATH"
            results.append(record)
            continue
        if not candidate.is_file():
            record["status"] = "MISSING"
            results.append(record)
            continue
        try:
            actual_size = candidate.stat().st_size
        except OSError:
            record["status"] = "UNSCANNABLE"
            results.append(record)
            continue
        record["size"] = actual_size
        if actual_size != expected_size:
            record["status"] = "SIZE_MISMATCH"
            results.append(record)
            continue
        try:
            actual_sha = sha256_file(candidate)
        except OSError:
            record["status"] = "UNSCANNABLE"
            results.append(record)
            continue
        record["sha256"] = actual_sha
        record["status"] = "OK_SHA256" if actual_sha == expected_sha else "SHA_MISMATCH"
        results.append(record)

    files, symlinks, walk_errors = _walk(root)
    extras = [relative for relative in files if relative not in expected_paths]
    ok = (
        all(record["status"] == "OK_SHA256" for record in results)
        and not extras
        and not symlinks
        and not walk_errors
    )
    return {
        "ok": ok,
        "file_count": len(validated),
        "hash_verification": True,
        "extras": extras,
        "symlinks": symlinks,
        "errors": walk_errors,
        "results": results,
    }
