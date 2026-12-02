"""Secret redaction and bounded byte truncation for sandbox command output."""

from __future__ import annotations

import math
import re
from collections import Counter

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)(authorization:\s*bearer\s+)[A-Za-z0-9._\-]{16,}")),
    (
        "env_secret_assign",
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:SECRET|TOKEN|API_KEY|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*\s*[=:]\s*)([^\s'\"`]{8,})"
        ),
    ),
]

_HIGH_ENTROPY_TOKEN_RE = re.compile(r"\b[A-Za-z0-9+/=_-]{36,}\b")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


class OutputSanitizer:
    """Redacts leaked secrets and truncates oversized stdout/stderr streams."""

    def __init__(self, max_output_bytes: int = 65536, entropy_threshold: float = 4.6) -> None:
        self.max_output_bytes = max_output_bytes
        self.entropy_threshold = entropy_threshold

    def sanitize(self, text: str) -> tuple[str, bool, int]:
        """Return (sanitized_text, was_truncated, redaction_count)."""
        redacted_count = 0
        cleaned = text

        for label, pattern in _SECRET_PATTERNS:
            if label in {"bearer_token", "env_secret_assign"}:
                cleaned, n = pattern.subn(r"\1[REDACTED]", cleaned)
            else:
                cleaned, n = pattern.subn(f"[REDACTED:{label}]", cleaned)
            redacted_count += n

        def _entropy_replace(match: re.Match[str]) -> str:
            nonlocal redacted_count
            token = match.group(0)
            # Skip hex commit hashes and URL-like path segments with low character diversity.
            if re.fullmatch(r"[0-9a-fA-F]{40,64}", token):
                return token
            if _shannon_entropy(token) >= self.entropy_threshold:
                redacted_count += 1
                return "[REDACTED:high_entropy]"
            return token

        cleaned = _HIGH_ENTROPY_TOKEN_RE.sub(_entropy_replace, cleaned)

        encoded = cleaned.encode("utf-8", errors="replace")
        truncated = False
        if len(encoded) > self.max_output_bytes:
            truncated = True
            head_budget = int(self.max_output_bytes * 0.65)
            tail_budget = self.max_output_bytes - head_budget
            head = encoded[:head_budget].decode("utf-8", errors="ignore")
            tail = encoded[-tail_budget:].decode("utf-8", errors="ignore")
            dropped = len(encoded) - self.max_output_bytes
            cleaned = f"{head}\n\n... [TRUNCATED {dropped} bytes] ...\n\n{tail}"

        return cleaned, truncated, redacted_count
