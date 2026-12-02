"""Declarative policy evaluator and multi-dimensional runtime budget guard."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from codeforge.config import AgentConfig
from codeforge.exceptions import BudgetExceededError, ConfigError
from codeforge.policy.command_analyzer import CommandRiskAnalyzer, PatternRule
from codeforge.policy.path_guard import PathGuard
from codeforge.types import PolicyDecision, PolicyEvaluation, RunMetrics


class PatternRuleSchema(BaseModel):
    id: str
    pattern: str
    reason: str


class PolicyRuleset(BaseModel):
    version: str = "1.0"
    default_shell_decision: PolicyDecision = PolicyDecision.AUDIT
    default_write_decision: PolicyDecision = PolicyDecision.ALLOW
    protected_write_globs: list[str] = Field(default_factory=list)
    denied_read_globs: list[str] = Field(default_factory=list)
    approval_write_globs: list[str] = Field(default_factory=list)
    denied_command_patterns: list[PatternRuleSchema] = Field(default_factory=list)
    approval_command_patterns: list[PatternRuleSchema] = Field(default_factory=list)
    safe_readonly_commands: list[str] = Field(default_factory=list)


class PolicyEngine:
    """Evaluates every tool action against layered path, shell, and governance policies."""

    def __init__(self, workspace_root: str | Path, ruleset: PolicyRuleset) -> None:
        self.ruleset = ruleset
        self.path_guard = PathGuard(
            workspace_root,
            protected_write_globs=ruleset.protected_write_globs,
            denied_read_globs=ruleset.denied_read_globs,
            approval_write_globs=ruleset.approval_write_globs,
        )
        self.command_analyzer = CommandRiskAnalyzer(
            denied_rules=[
                PatternRule(r.id, re.compile(r.pattern, re.IGNORECASE), r.reason)
                for r in ruleset.denied_command_patterns
            ],
            approval_rules=[
                PatternRule(r.id, re.compile(r.pattern, re.IGNORECASE), r.reason)
                for r in ruleset.approval_command_patterns
            ],
            safe_readonly_commands=set(ruleset.safe_readonly_commands),
        )

    @classmethod
    def from_yaml(cls, workspace_root: str | Path, policy_file: str | Path) -> PolicyEngine:
        path = Path(policy_file)
        if not path.exists():
            raise ConfigError(f"Policy file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        ruleset = PolicyRuleset.model_validate(raw)
        return cls(workspace_root=workspace_root, ruleset=ruleset)

    def evaluate_shell(self, command: str) -> PolicyEvaluation:
        analysis = self.command_analyzer.analyze(command)
        meta = {
            "segments": analysis.segments,
            "executables": analysis.executables,
            "has_command_substitution": analysis.has_command_substitution,
        }
        if analysis.denied_matches:
            rule_id, reason = analysis.denied_matches[0]
            return PolicyEvaluation(
                decision=PolicyDecision.DENY,
                rule_id=rule_id,
                reason=reason,
                risk_score=analysis.risk_score,
                action_type="shell_exec",
                target=command,
                metadata=meta,
            )

        if analysis.approval_matches:
            rule_id, reason = analysis.approval_matches[0]
            return PolicyEvaluation(
                decision=PolicyDecision.REQUIRE_APPROVAL,
                rule_id=rule_id,
                reason=reason,
                risk_score=analysis.risk_score,
                action_type="shell_exec",
                target=command,
                metadata=meta,
            )

        all_readonly = bool(analysis.executables) and all(
            exe in self.command_analyzer.safe_readonly_commands for exe in analysis.executables
        )
        if all_readonly and not analysis.has_command_substitution:
            return PolicyEvaluation(
                decision=PolicyDecision.ALLOW,
                rule_id="safe_readonly_shell",
                reason="Command uses allowlisted read-only/test executables.",
                risk_score=analysis.risk_score,
                action_type="shell_exec",
                target=command,
                metadata=meta,
            )

        return PolicyEvaluation(
            decision=self.ruleset.default_shell_decision,
            rule_id="default_shell_policy",
            reason="; ".join(analysis.reasons) or "Command allowed with audit trail.",
            risk_score=analysis.risk_score,
            action_type="shell_exec",
            target=command,
            metadata=meta,
        )

    def evaluate_file_read(self, path: str) -> PolicyEvaluation:
        return self.path_guard.evaluate_read(path)

    def evaluate_file_write(self, path: str, *, action_type: str = "write_file") -> PolicyEvaluation:
        return self.path_guard.evaluate_write(path, action_type=action_type)

    def evaluate_external_mcp(self, server_name: str, tool_name: str) -> PolicyEvaluation:
        return PolicyEvaluation(
            decision=PolicyDecision.REQUIRE_APPROVAL,
            rule_id="external_mcp_tool",
            reason=f"External MCP tool '{server_name}.{tool_name}' crosses trust boundary.",
            risk_score=65,
            action_type="external_mcp",
            target=f"{server_name}.{tool_name}",
        )


class BudgetGuard:
    """Enforces hard upper bounds on steps, tokens, USD spend, and diff blast radius."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def check(self, metrics: RunMetrics) -> None:
        if metrics.steps_executed >= self.config.max_steps:
            raise BudgetExceededError("steps", metrics.steps_executed, self.config.max_steps)
        if metrics.usage.total_tokens > self.config.max_total_tokens:
            raise BudgetExceededError(
                "total_tokens", metrics.usage.total_tokens, self.config.max_total_tokens
            )
        if metrics.usage.cost_usd > self.config.max_cost_usd:
            raise BudgetExceededError("cost_usd", round(metrics.usage.cost_usd, 4), self.config.max_cost_usd)
        if metrics.files_modified > self.config.max_files_modified:
            raise BudgetExceededError(
                "files_modified", metrics.files_modified, self.config.max_files_modified
            )
        if metrics.lines_changed > self.config.max_lines_changed:
            raise BudgetExceededError(
                "lines_changed", metrics.lines_changed, self.config.max_lines_changed
            )
