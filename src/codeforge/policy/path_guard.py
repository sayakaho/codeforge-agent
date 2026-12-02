"""Workspace path canonicalization, symlink-escape prevention, and glob ACL guard."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

from codeforge.types import PolicyDecision, PolicyEvaluation


def _strip_dot_slash(value: str) -> str:
    while value.startswith("./"):
        value = value[2:]
    return value.lstrip("/")


def _match_glob(rel_posix: str, pattern: str) -> bool:
    """Match relative POSIX paths against glob patterns including `**/` prefixes."""
    normalized = _strip_dot_slash(rel_posix)
    pat = _strip_dot_slash(pattern)
    if fnmatch(normalized, pat):
        return True
    if pat.startswith("**/"):
        suffix = pat[3:]
        if fnmatch(normalized, suffix):
            return True
        if fnmatch(PurePosixPath(normalized).name, suffix):
            return True
    if pat.endswith("/**"):
        prefix = pat[:-3].rstrip("/")
        if normalized == prefix or normalized.startswith(prefix + "/"):
            return True
    return False


class PathGuard:
    """Resolves and validates workspace paths against traversal and symlink escape."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        protected_write_globs: list[str] | None = None,
        denied_read_globs: list[str] | None = None,
        approval_write_globs: list[str] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.protected_write_globs = protected_write_globs or []
        self.denied_read_globs = denied_read_globs or []
        self.approval_write_globs = approval_write_globs or []

    def resolve_safe_path(self, raw_path: str) -> tuple[Path | None, str | None]:
        """Return (resolved_path, error_reason). Rejects null bytes, traversal, and symlink escape."""
        if not raw_path or "\x00" in raw_path:
            return None, "Empty path or embedded null byte."

        candidate = Path(raw_path)
        if candidate.is_absolute():
            # Map container mount `/workspace/...` onto host workspace transparently.
            raw_str = str(candidate)
            if raw_str == "/workspace" or raw_str.startswith("/workspace/"):
                rel = raw_str.removeprefix("/workspace").lstrip("/")
                joined = self.workspace_root / rel
            else:
                joined = candidate
        else:
            joined = self.workspace_root / candidate

        # Walk existing ancestors to detect symlinks escaping the workspace before target exists.
        probe = joined
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        resolved_probe = probe.resolve()
        if resolved_probe != self.workspace_root and self.workspace_root not in resolved_probe.parents:
            return None, f"Symlink or ancestor escapes workspace boundary: {raw_path}"

        resolved = joined.resolve()
        if resolved != self.workspace_root and self.workspace_root not in resolved.parents:
            return None, f"Resolved path escapes workspace root: {raw_path}"

        return resolved, None

    def evaluate_read(self, raw_path: str) -> PolicyEvaluation:
        resolved, err = self.resolve_safe_path(raw_path)
        if err is not None or resolved is None:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                rule_id="path_escape_read",
                reason=err or "Invalid read path",
                risk_score=95,
                action_type="read_file",
                target=raw_path,
            )

        rel = resolved.relative_to(self.workspace_root).as_posix()
        for glob in self.denied_read_globs:
            if _match_glob(rel, glob):
                return PolicyEvaluation(
                    decision=PolicyDecision.DENY,
                    rule_id="sensitive_file_read",
                    reason=f"Reading sensitive path '{rel}' is blocked by rule '{glob}'.",
                    risk_score=90,
                    action_type="read_file",
                    target=rel,
                )

        return PolicyEvaluation(
            decision=PolicyDecision.ALLOW,
            rule_id="path_read_allow",
            reason="Read path is inside workspace and permitted.",
            risk_score=5,
            action_type="read_file",
            target=rel,
        )

    def evaluate_write(self, raw_path: str, *, action_type: str = "write_file") -> PolicyEvaluation:
        resolved, err = self.resolve_safe_path(raw_path)
        if err is not None or resolved is None:
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                rule_id="path_escape_write",
                reason=err or "Invalid write path",
                risk_score=100,
                action_type=action_type,
                target=raw_path,
            )

        rel = resolved.relative_to(self.workspace_root).as_posix()
        for glob in self.protected_write_globs:
            if _match_glob(rel, glob):
                return PolicyEvaluation(
                    decision=PolicyDecision.DENY,
                    rule_id="protected_path_write",
                    reason=f"Modifying protected path '{rel}' is denied by rule '{glob}'.",
                    risk_score=95,
                    action_type=action_type,
                    target=rel,
                )

        for glob in self.approval_write_globs:
            if _match_glob(rel, glob):
                return PolicyEvaluation(
                    decision=PolicyDecision.REQUIRE_APPROVAL,
                    rule_id="sensitive_manifest_write",
                    reason=f"Modifying build/dependency manifest '{rel}' requires approval.",
                    risk_score=60,
                    action_type=action_type,
                    target=rel,
                )

        return PolicyEvaluation(
            decision=PolicyDecision.ALLOW,
            rule_id="path_write_allow",
            reason="Write path is inside workspace and permitted.",
            risk_score=15,
            action_type=action_type,
            target=rel,
        )
