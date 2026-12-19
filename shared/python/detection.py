"""Shared credential and private-identifier detection patterns."""

import re

TOKEN_REPLACEMENTS = (
    (
        re.compile(
            r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9_]{3,}|"
            r"github_pat_[A-Za-z0-9_]{3,}|sk-[A-Za-z0-9_-]{3,}|"
            r"vbc_[A-Za-z0-9_-]{3,}|tk_[A-Za-z0-9_-]{3,})"
        ),
        "<redacted-token>",
    ),
    (re.compile(r"Bearer\s+[A-Za-z0-9._~-]{4,}"), "Bearer <redacted>"),
    (re.compile(r"https?://[^\s/:@]+:[^\s/@]+@[^\s]+"), "<redacted-url>"),
)
TOKEN_PATTERNS = tuple(pattern for pattern, _ in TOKEN_REPLACEMENTS)

_ASSIGNMENT_KEY = (
    r"(?:[a-z0-9]+(?:_[a-z0-9]+)*_(?:key|token|secret)|"
    r"api_?key|client_?secret|refresh_?token|access_?token|auth_?token|"
    r"password|secret|token|authorization)"
)
ASSIGNMENT_PATTERNS = (
    re.compile(
        rf"(?P<prefix>\b{_ASSIGNMENT_KEY}\b[\"']?\s*[:=]\s*)"
        r"(?P<value>\"(?!(?:none|null|true|false)\b)[A-Za-z0-9._+/-]{4,}\"|'(?!(?:none|null|true|false)\b)[A-Za-z0-9._+/-]{4,}')",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<prefix>\b{_ASSIGNMENT_KEY}\b=)(?P<value>(?!(?:none|null|true|false)\b)[A-Za-z0-9._+/-]{{4,}})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<prefix>\b{_ASSIGNMENT_KEY}\b:\s+)(?P<value>(?!(?:none|null|true|false)\b)[A-Za-z0-9._+/-]{{4,}})",
        re.IGNORECASE,
    ),
)

MAC_PATTERNS = (
    re.compile(r"\b[0-9a-f]{2}(?::[0-9a-f]{2}){5}\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{2}(?:-[0-9a-f]{2}){5}\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{4}(?:\.[0-9a-f]{4}){2}\b", re.IGNORECASE),
)
WINDOWS_HOME_PATTERN = re.compile(
    r"\b[A-Za-z]:\\(?:Users|workspaces)\\[^\\\s]+",
    re.IGNORECASE,
)
