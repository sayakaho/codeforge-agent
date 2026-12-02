"""Domain exception hierarchy for CodeForge runtime."""

from __future__ import annotations


class CodeForgeError(Exception):
    """Base exception for all CodeForge runtime errors."""


class ConfigError(CodeForgeError):
    """Invalid or missing configuration."""


class SandboxError(CodeForgeError):
    """Container lifecycle or sandbox execution failure."""


class SandboxTimeoutError(SandboxError):
    """Command execution inside the sandbox exceeded its deadline."""


class SnapshotError(SandboxError):
    """Workspace shadow-git snapshot creation, diff, or rollback failed."""


class PolicyViolationError(CodeForgeError):
    """Action blocked by deterministic security policy."""

    def __init__(self, rule_id: str, reason: str, risk_score: int = 100) -> None:
        self.rule_id = rule_id
        self.reason = reason
        self.risk_score = risk_score
        super().__init__(f"[{rule_id}] {reason} (risk={risk_score})")


class ApprovalDeniedError(CodeForgeError):
    """Human-in-the-loop approval was denied or timed out."""

    def __init__(self, request_id: str, reason: str) -> None:
        self.request_id = request_id
        self.reason = reason
        super().__init__(f"Approval {request_id} denied: {reason}")


class BudgetExceededError(CodeForgeError):
    """Execution exceeded configured step, token, cost, or diff-size guardrails."""

    def __init__(self, dimension: str, current: float, limit: float) -> None:
        self.dimension = dimension
        self.current = current
        self.limit = limit
        super().__init__(f"Budget exceeded on {dimension}: {current} > {limit}")


class PatchApplicationError(CodeForgeError):
    """Incremental patch or syntax pre-check failed."""


class ToolSchemaError(CodeForgeError):
    """Tool arguments failed strict JSON Schema validation before dispatch."""

    def __init__(self, tool_name: str, details: str) -> None:
        self.tool_name = tool_name
        self.details = details
        super().__init__(f"Schema validation failed for '{tool_name}': {details}")


class ToolExecutionError(CodeForgeError):
    """Tool execution failed after passing policy and schema gates."""


class InvalidStateTransitionError(CodeForgeError):
    """Attempted illegal FSM transition."""


class LLMClientError(CodeForgeError):
    """Upstream model API failure after retries."""
