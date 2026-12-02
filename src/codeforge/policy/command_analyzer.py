"""Static shell command decomposition and multi-vector risk analyzer."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field


@dataclass
class PatternRule:
    id: str
    pattern: re.Pattern[str]
    reason: str


@dataclass
class CommandAnalysis:
    raw_command: str
    segments: list[str] = field(default_factory=list)
    executables: list[str] = field(default_factory=list)
    has_pipe_to_shell: bool = False
    has_command_substitution: bool = False
    has_encoded_exec: bool = False
    has_external_redirect: bool = False
    denied_matches: list[tuple[str, str]] = field(default_factory=list)
    approval_matches: list[tuple[str, str]] = field(default_factory=list)
    risk_score: int = 0
    reasons: list[str] = field(default_factory=list)


_SPLIT_OPERATORS_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_PIPE_TO_SHELL_RE = re.compile(r"\|\s*(?:ba)?sh\b|\|\s*zsh\b|\|\s*python3?\b")
_CMD_SUBST_RE = re.compile(r"\$\([^)]+\)|`[^`]+`")
_ENCODED_EXEC_RE = re.compile(
    r"(?:base64\s+(?:-d|--decode)|xxd\s+-r).*(?:\|\s*(?:ba)?sh|\beval\b|\bpython3?\b)"
    r"|\beval\s+['\"$]|\bpython3?\s+-c\s+['\"].*(?:urllib|socket|subprocess|os\.system|exec\()",
    re.IGNORECASE,
)
_EXTERNAL_REDIRECT_RE = re.compile(r"(?:>>?|\btee\s+(?:-a\s+)?)\s*(/(?!workspace(?:/|\b)|tmp(?:/|\b)|dev/null\b)[^\s;&|]+)")


class CommandRiskAnalyzer:
    """Decomposes compound shell pipelines and scores structural + pattern risk."""

    def __init__(
        self,
        *,
        denied_rules: list[PatternRule],
        approval_rules: list[PatternRule],
        safe_readonly_commands: set[str],
    ) -> None:
        self.denied_rules = denied_rules
        self.approval_rules = approval_rules
        self.safe_readonly_commands = safe_readonly_commands

    def analyze(self, command: str) -> CommandAnalysis:
        analysis = CommandAnalysis(raw_command=command)
        normalized = command.strip()
        if not normalized:
            return analysis

        # 1. Decompose compound commands across pipes and control operators.
        segments = [seg.strip() for seg in _SPLIT_OPERATORS_RE.split(normalized) if seg.strip()]
        analysis.segments = segments

        for seg in segments:
            exe = self._extract_executable(seg)
            if exe:
                analysis.executables.append(exe)

        # 2. Structural evasion & injection detectors.
        if _PIPE_TO_SHELL_RE.search(normalized):
            analysis.has_pipe_to_shell = True
            analysis.denied_matches.append(
                ("pipe_to_interpreter", "Piping dynamic output directly into a shell/interpreter is blocked.")
            )

        if _ENCODED_EXEC_RE.search(normalized):
            analysis.has_encoded_exec = True
            analysis.denied_matches.append(
                ("obfuscated_execution", "Obfuscated, eval-based, or dynamic inline script execution is blocked.")
            )

        ext_redir = _EXTERNAL_REDIRECT_RE.search(normalized)
        if ext_redir:
            analysis.has_external_redirect = True
            analysis.denied_matches.append(
                (
                    "external_redirect",
                    f"Redirecting output outside /workspace or /tmp ('{ext_redir.group(1)}') is blocked.",
                )
            )

        if _CMD_SUBST_RE.search(normalized):
            analysis.has_command_substitution = True
            analysis.reasons.append("Contains shell command substitution.")

        # 3. Declarative deny & approval regex rules checked against full command and each segment.
        seen_deny: set[str] = {rule_id for rule_id, _ in analysis.denied_matches}
        seen_approve: set[str] = set()

        for rule in self.denied_rules:
            if rule.id not in seen_deny and rule.pattern.search(normalized):
                analysis.denied_matches.append((rule.id, rule.reason))
                seen_deny.add(rule.id)

        for rule in self.approval_rules:
            if rule.id not in seen_approve and rule.pattern.search(normalized):
                analysis.approval_matches.append((rule.id, rule.reason))
                seen_approve.add(rule.id)

        # 4. Compute composite risk score (0-100).
        if analysis.denied_matches:
            analysis.risk_score = 95 if len(analysis.denied_matches) == 1 else 100
            analysis.reasons.extend(reason for _, reason in analysis.denied_matches)
        elif analysis.approval_matches:
            analysis.risk_score = min(85, 60 + 10 * len(analysis.approval_matches))
            analysis.reasons.extend(reason for _, reason in analysis.approval_matches)
        else:
            unknown_bins = [
                exe for exe in analysis.executables if exe not in self.safe_readonly_commands
            ]
            score = 10
            if unknown_bins:
                score += 20
                analysis.reasons.append(f"Uses non-readonly binaries: {', '.join(sorted(set(unknown_bins)))}")
            if analysis.has_command_substitution:
                score += 20
            if len(segments) > 3:
                score += 10
            analysis.risk_score = min(55, score)

        return analysis

    @staticmethod
    def _extract_executable(segment: str) -> str | None:
        try:
            tokens = shlex.split(segment, posix=True)
        except ValueError:
            tokens = segment.split()

        for tok in tokens:
            # Skip leading environment assignments like `FOO=bar pytest`.
            if "=" in tok and not tok.startswith("-") and not tok.startswith("/"):
                key, _, _ = tok.partition("=")
                if key.isidentifier():
                    continue
            return tok.rsplit("/", maxsplit=1)[-1]
        return None
