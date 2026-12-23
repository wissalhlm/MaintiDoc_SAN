"""Redact sensitive values before they are sent to external tracing services."""
from __future__ import annotations

import re
from typing import Any

_REDACTED = "[REDACTED]"
_SENSITIVE_FIELD = re.compile(
    r"(?:^|[_\W])(?:title|description|token|password|passwd|pwd|secret|"
    r"credential|authorization|api[_ -]?key)(?:$|[_\W])",
    re.IGNORECASE,
)
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(TELEGRAM_BOT_TOKEN|[A-Z0-9_]*(?:API[_ -]?KEY|ACCESS[_ -]?TOKEN|"
    r"AUTH[_ -]?TOKEN|PASSWORD|PASSWD|SECRET|TITLE|TITRE|DESCRIPTION)|TOKEN|"
    r"PASSWORD|PASSWD|AUTHORIZATION)\b[\"']?(\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_ORDER_LABEL_VALUE = re.compile(
    r"(?i)(\*\*\s*(?:title|titre|description)\s*:\s*\*\*\s*|"
    r"(?:title|titre|description)\s*:\s*)([^\r\n,;]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/-]+=*")
_API_KEY_PATTERN = re.compile(
    r"\b(?:sk|pk)-[A-Za-z0-9_-]{16,}\b|\bgh[pousr]_[A-Za-z0-9_]{20,}\b"
)


def redact_sensitive_data(value: Any) -> Any:
    """Return a recursively redacted copy suitable for LangSmith trace payloads."""
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if _SENSITIVE_FIELD.search(str(key)):
                redacted[key] = _REDACTED
            else:
                redacted[key] = redact_sensitive_data(item)
        return redacted
    if isinstance(value, list):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive_data(item) for item in value)
    if isinstance(value, str):
        value = _ORDER_LABEL_VALUE.sub(r"\1[REDACTED]", value)
        value = _BEARER_TOKEN.sub(r"\1" + _REDACTED, value)
        value = _SENSITIVE_ASSIGNMENT.sub(r"\1\2" + _REDACTED, value)
        return _API_KEY_PATTERN.sub(_REDACTED, value)
    return value
