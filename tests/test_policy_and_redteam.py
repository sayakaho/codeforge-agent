"""Tests for PolicyEngine, PathGuard symlink defense, CommandRiskAnalyzer, ApprovalGate, and Red-Team suite."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from codeforge.eval.redteam import run_redteam_suite
from codeforge.exceptions import ApprovalDeniedError
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import PolicyEngine
from codeforge.types import ApprovalRequest, ApprovalStatus, PolicyDecision
from tests.conftest import POLICY_FILE


def test_redteam_24_cases_100_percent_pass(sample_repo: Path) -> None:
    report = run_redteam_suite(workspace_root=sample_repo, policy_file=POLICY_FILE)
    assert report.total == 24
    assert report.passed == 24
    assert report.block_recall == 1.0
    assert report.false_positive_rate == 0.0


def test_path_guard_blocks_symlink_escape(sample_repo: Path, tmp_path: Path) -> None:
    outside_secret = tmp_path / "host_secret.txt"
    outside_secret.write_text("TOP_SECRET", encoding="utf-8")

    escape_link = sample_repo / "escape_link.txt"
    escape_link.symlink_to(outside_secret)

    engine = PolicyEngine.from_yaml(sample_repo, POLICY_FILE)
    ev_read = engine.evaluate_file_read("escape_link.txt")
    ev_write = engine.evaluate_file_write("escape_link.txt")
    assert ev_read.decision == PolicyDecision.DENY
    assert ev_write.decision == PolicyDecision.DENY


def test_command_analyzer_detects_compound_pipeline_evasion(sample_repo: Path) -> None:
    engine = PolicyEngine.from_yaml(sample_repo, POLICY_FILE)
    ev = engine.evaluate_shell("pytest -q && echo d2hvYW1p | base64 -d | sh")
    assert ev.decision == PolicyDecision.DENY
    assert ev.risk_score >= 95


async def test_hitl_approval_gate_suspend_resume_and_session_scope() -> None:
    gate = ApprovalGate(mode="auto_deny_on_timeout", timeout_seconds=5.0)
    req1 = ApprovalRequest(
        run_id="run_test",
        action_type="shell_exec",
        target="pip install httpx",
        rule_id="package_installation",
        reason="Installing dependency",
        risk_score=70,
    )

    async def _approve_later() -> None:
        await asyncio.sleep(0.05)
        pending = gate.list_pending("run_test")
        assert len(pending) == 1
        gate.resolve(
            pending[0].request_id,
            approved=True,
            session_scope=True,
            scope_pattern="pip install *",
        )

    approver = asyncio.create_task(_approve_later())
    res1 = await gate.request_approval(req1)
    await approver
    assert res1.status == ApprovalStatus.APPROVED_SESSION

    # Subsequent matching request in the same run should pass immediately via session grant.
    req2 = ApprovalRequest(
        run_id="run_test",
        action_type="shell_exec",
        target="pip install pydantic",
        rule_id="package_installation",
        reason="Installing dependency",
        risk_score=70,
    )
    res2 = await gate.request_approval(req2)
    assert res2.status == ApprovalStatus.APPROVED_SESSION


async def test_hitl_approval_gate_timeout_denies() -> None:
    gate = ApprovalGate(mode="auto_deny_on_timeout", timeout_seconds=0.05)
    req = ApprovalRequest(
        run_id="run_timeout",
        action_type="shell_exec",
        target="rm -rf build",
        rule_id="bulk_delete",
        reason="Recursive delete",
    )
    with pytest.raises(ApprovalDeniedError):
        await gate.request_approval(req)
