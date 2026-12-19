"""Small OpenAI-compatible HTTP client with credential-safe errors."""

import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from shared.python.evidence import StrictJsonError, strict_json_dumps, strict_json_loads


@dataclass(frozen=True)
class Chunk:
    data: str
    elapsed_s: float


@dataclass(frozen=True)
class Response:
    status: int
    elapsed_s: float
    body: Any = None
    chunks: tuple[Chunk, ...] = ()
    content_type: str = ""
    done: bool = False


class APIError(RuntimeError):
    """An HTTP failure that deliberately excludes response bodies and URLs."""

    def __init__(self, status: int, path: str):
        self.status = status
        self.path = path
        message = f"HTTP {status} for {path}" if status else f"request failed for {path}"
        super().__init__(message)


def _validated_url(base_url: str, path: str) -> tuple[str, str]:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise ValueError("URL must use HTTP(S) and must not contain userinfo")
    if parts.query or parts.fragment:
        raise ValueError("URL must not contain a query or fragment")
    return url, parts.path


def request_json(
    base_url: str,
    path: str,
    payload: Any = None,
    *,
    timeout: float = 60,
    stream: bool = False,
    api_key: str | None = None,
    method: str | None = None,
) -> Response:
    """Make one JSON or SSE request without logging credentials."""

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be finite and positive")

    url, safe_path = _validated_url(base_url, path)
    data = None if payload is None else strict_json_dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
    }
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method or ("POST" if data is not None else "GET"),
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            if stream:
                chunks = []
                done = False
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        done = True
                        break
                    if data_text:
                        chunks.append(Chunk(data_text, time.perf_counter() - started))
                return Response(
                    status=status,
                    elapsed_s=time.perf_counter() - started,
                    chunks=tuple(chunks),
                    content_type=content_type,
                    done=done,
                )

            raw = response.read()
            body = strict_json_loads(raw) if raw else None
            return Response(
                status=status,
                elapsed_s=time.perf_counter() - started,
                body=body,
                content_type=content_type,
            )
    except urllib.error.HTTPError as exc:
        status = exc.code
        exc.close()
        raise APIError(status, safe_path) from None
    except urllib.error.URLError:
        raise APIError(0, safe_path) from None
    except (json.JSONDecodeError, StrictJsonError):
        raise APIError(status, safe_path) from None
