"""Secret and private-identifier scanning for worktrees and git history."""

import ipaddress
import os
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from shared.python.detection import (
    ASSIGNMENT_PATTERNS,
    MAC_PATTERNS,
    TOKEN_PATTERNS,
    WINDOWS_HOME_PATTERN,
)
from shared.python.sanitize import sanitize_path


class SecurityError(RuntimeError):
    """Raised when a repository cannot be scanned safely."""


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    shape: str
    commit: str | None = None

    def __str__(self) -> str:
        prefix = f"{self.commit}: " if self.commit else ""
        return f"{prefix}{_safe_path(self.path)}:{self.line}: {self.shape}"


_CREDENTIAL_PATTERNS = (*TOKEN_PATTERNS, *ASSIGNMENT_PATTERNS)
_IPV4 = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
_IPV6 = re.compile(r"(?<![0-9A-Fa-f:])[0-9A-Fa-f]{0,4}(?::[0-9A-Fa-f]{0,4}){2,7}(?![0-9A-Fa-f:])")
_GPU_UUID = re.compile(
    r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_LOCAL_PATTERNS = (
    re.compile(r"(?<![\w])/home/[A-Za-z0-9._-]+"),
    re.compile(r"(?<![\w])/mnt/[A-Za-z0-9._-]+"),
    WINDOWS_HOME_PATTERN,
)
_ALLOWED_NETWORKS = tuple(
    ipaddress.ip_network(network)
    for network in (
        "127.0.0.0/8",
        "0.0.0.0/32",
        "::1/128",
        "::/128",
        "192.0.2.0/24",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "2001:db8::/32",
    )
)
_BINARY_SUFFIXES = {
    ".safetensors",
    ".pt",
    ".pth",
    ".pyc",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".zip",
    ".gz",
    ".so",
    ".dll",
    ".exe",
}
_SKIPPED_DIRECTORIES = {
    ".git",
    ".superpowers",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
}
_MAX_SCAN_BYTES = 20_000_000


def _safe_path(path: str) -> str:
    cleaned = sanitize_path(path)
    return re.sub(r"[\x00-\x1f\x7f]", "<control>", cleaned)


def _allowed_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    return any(address in network for network in _ALLOWED_NETWORKS)


def _decode(data: bytes, *, message: str) -> str:
    try:
        return data.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise SecurityError(message) from exc


def scan_text(
    text: str,
    *,
    path: str = "<memory>",
    extra_literals: Iterable[str] = (),
    commit: str | None = None,
) -> list[Finding]:
    """Return finding locations and shapes, never the matched values."""

    path = _safe_path(path)
    literals = tuple(item for item in extra_literals if item)
    findings = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for pattern in _CREDENTIAL_PATTERNS:
            if pattern.search(line):
                findings.append(Finding(path, line_number, "credential", commit))
                break
        for pattern in (_IPV4, _IPV6):
            for match in pattern.finditer(line):
                value = match.group(0)
                try:
                    ipaddress.ip_address(value)
                except ValueError:
                    continue
                if not _allowed_ip(value):
                    findings.append(Finding(path, line_number, "ipv4" if pattern is _IPV4 else "ipv6", commit))
        if any(pattern.search(line) for pattern in MAC_PATTERNS):
            findings.append(Finding(path, line_number, "mac", commit))
        if _GPU_UUID.search(line):
            findings.append(Finding(path, line_number, "gpu-uuid", commit))
        for pattern in _LOCAL_PATTERNS:
            if pattern.search(line):
                findings.append(Finding(path, line_number, "local-path", commit))
                break
        for literal in literals:
            if literal in line:
                findings.append(Finding(path, line_number, "denylist", commit))
    return findings


def scan_worktree(root: Path, *, extra_literals: Iterable[str] = ()) -> list[Finding]:
    root = Path(root)
    if root.is_symlink():
        return [Finding("<root>", 0, "unscannable-symlink")]
    if not root.is_dir():
        raise SecurityError("scan root is unavailable")
    findings = []

    def onerror(exc: OSError) -> None:
        filename = getattr(exc, "filename", None)
        try:
            relative = Path(filename).relative_to(root).as_posix() if filename else "<root>"
        except (OSError, ValueError):
            relative = "<unknown>"
        findings.append(Finding(_safe_path(relative), 0, "scan-error"))

    for directory, dirnames, filenames in os.walk(
        root,
        followlinks=False,
        onerror=onerror,
    ):
        current = Path(directory)
        retained = []
        for name in dirnames:
            path = current / name
            relative_path = path.relative_to(root)
            if any(part in _SKIPPED_DIRECTORIES for part in relative_path.parts):
                continue
            relative = relative_path.as_posix()
            if path.is_symlink():
                findings.append(Finding(_safe_path(relative), 0, "unscannable-symlink"))
                continue
            retained.append(name)
        dirnames[:] = retained

        for name in filenames:
            path = current / name
            relative_path = path.relative_to(root)
            if any(part in _SKIPPED_DIRECTORIES for part in relative_path.parts):
                continue
            relative = relative_path.as_posix()
            if path.is_symlink():
                findings.append(Finding(_safe_path(relative), 0, "unscannable-symlink"))
                continue
            if not path.is_file():
                continue
            if path.suffix.lower() in _BINARY_SUFFIXES:
                findings.append(Finding(_safe_path(relative), 0, "unscannable-binary"))
                continue
            if path.stat().st_size > _MAX_SCAN_BYTES:
                findings.append(Finding(_safe_path(relative), 0, "unscannable-large"))
                continue
            data = path.read_bytes()
            if b"\0" in data:
                findings.append(Finding(_safe_path(relative), 0, "unscannable-binary"))
                continue
            try:
                text = data.decode("utf-8", "strict")
            except UnicodeDecodeError:
                findings.append(Finding(_safe_path(relative), 0, "invalid-utf8"))
                continue
            findings.extend(
                scan_text(
                    text,
                    path=relative,
                    extra_literals=extra_literals,
                )
            )
    return sorted(findings, key=lambda finding: (finding.path, finding.line, finding.shape))


def _run_git(root: Path, arguments: list[str], *, runner) -> str:
    result = runner(
        ["git", "-C", str(root), *arguments],
        capture_output=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise SecurityError("git history scan failed")
    output = result.stdout or b""
    if isinstance(output, bytes):
        return _decode(output, message="git history is not valid UTF-8")
    return output


def _discard(stream, size: int) -> None:
    remaining = size
    while remaining:
        chunk = stream.read(min(1024 * 1024, remaining))
        if not chunk:
            raise SecurityError("unexpected end of git blob data")
        remaining -= len(chunk)


def _finish_object(stream) -> None:
    if stream.read(1) != b"\n":
        raise SecurityError("invalid git blob terminator")


def scan_blobs(root: Path, *, extra_literals: Iterable[str] = ()) -> list[Finding]:
    """Scan every blob from every ref and flag content that cannot be scanned."""

    root = Path(root)
    output = _run_git(
        root,
        ["-c", "core.quotePath=false", "rev-list", "--objects", "-z", "--all"],
        runner=subprocess.run,
    )
    objects = []
    for record in output.split("\0"):
        if not record:
            continue
        if record.startswith("path="):
            if not objects:
                raise SecurityError("git path record has no preceding object")
            object_id, _ = objects[-1]
            objects[-1] = (object_id, record[5:])
        else:
            objects.append((record, ""))

    findings = []
    process = subprocess.Popen(
        ["git", "-C", str(root), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        for object_id, path in objects:
            process.stdin.write(object_id.encode("ascii") + b"\n")
            process.stdin.flush()
            header = process.stdout.readline()
            if not header:
                raise SecurityError("missing git blob header")
            try:
                fields = header.decode("ascii", "strict").rstrip("\n").split(" ")
            except UnicodeDecodeError as exc:
                raise SecurityError("invalid git blob header encoding") from exc
            if len(fields) != 3 or fields[0] != object_id:
                raise SecurityError(f"invalid git blob header for {object_id}: {header!r}")
            object_type, size_text = fields[1], fields[2]
            try:
                size = int(size_text)
            except ValueError as exc:
                raise SecurityError("invalid git blob size") from exc
            if object_type != "blob":
                _discard(process.stdout, size)
                _finish_object(process.stdout)
                continue
            if size > _MAX_SCAN_BYTES:
                findings.append(Finding(_safe_path(path), 0, "unscannable-large", "all-refs"))
                _discard(process.stdout, size)
                _finish_object(process.stdout)
                continue
            data = process.stdout.read(size)
            if len(data) != size:
                raise SecurityError("truncated git blob data")
            _finish_object(process.stdout)
            if Path(path).suffix.lower() in _BINARY_SUFFIXES or b"\0" in data:
                findings.append(Finding(_safe_path(path), 0, "unscannable-binary", "all-refs"))
                continue
            try:
                text = data.decode("utf-8", "strict")
            except UnicodeDecodeError:
                findings.append(Finding(_safe_path(path), 0, "invalid-utf8", "all-refs"))
                continue
            findings.extend(
                scan_text(
                    text,
                    path=path,
                    extra_literals=extra_literals,
                    commit="all-refs",
                )
            )
        process.stdin.close()
        return_code = process.wait(timeout=120)
        process.stdout.close()
        process.stderr.close()
        if return_code != 0:
            raise SecurityError("git blob scan failed")
    except Exception:
        if not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        process.stdout.close()
        process.stderr.close()
        raise
    return findings


def scan_history(root: Path, *, extra_literals: Iterable[str] = (), runner=subprocess.run) -> list[Finding]:
    """Scan added lines, commit messages, and every blob across all refs."""

    root = Path(root)
    output = _run_git(root, ["log", "-p", "--all", "--no-color", "--no-ext-diff"], runner=runner)
    findings = []
    commit = None
    path = "<history>"
    new_line = 0
    in_diff = False
    for line in output.splitlines():
        if line.startswith("commit "):
            commit = line.split(maxsplit=1)[1]
            in_diff = False
            continue
        if line.startswith("diff --git "):
            match = re.match(r"diff --git a/(.*?) b/(.*)$", line)
            path = match.group(2) if match else "<history>"
            in_diff = True
            new_line = 0
            continue
        hunk = re.match(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if hunk:
            new_line = int(hunk.group(1)) - 1
            continue
        if not in_diff:
            continue
        if line.startswith("+") and not line.startswith("+++"):
            new_line += 1
            for finding in scan_text(
                line[1:],
                path=path,
                extra_literals=extra_literals,
                commit=commit,
            ):
                findings.append(replace(finding, line=new_line))
        elif line.startswith(" "):
            new_line += 1

    messages = _run_git(root, ["log", "--all", "--format=%H%n%B"], runner=runner)
    commit = None
    for line in messages.splitlines():
        if re.fullmatch(r"[0-9a-f]{40}", line):
            commit = line
            continue
        if commit and line.strip():
            findings.extend(
                scan_text(
                    line,
                    path=f"{commit}:message",
                    extra_literals=extra_literals,
                    commit=commit,
                )
            )
    findings.extend(scan_blobs(root, extra_literals=extra_literals))
    return sorted(
        findings,
        key=lambda finding: (finding.commit or "", finding.path, finding.line, finding.shape),
    )
