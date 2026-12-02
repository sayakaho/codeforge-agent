"""Automated multi-stage verification and regression comparison runner."""

from __future__ import annotations

from pathlib import Path

from codeforge.mcp_server.tools import parse_test_output
from codeforge.sandbox.backend import SandboxBackend, SandboxHandle
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager
from codeforge.types import VerificationCheck, VerificationReport


class VerificationRunner:
    """Executes syntax, lint, and unit test gates inside the sandbox and detects regressions."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        backend: SandboxBackend,
        handle: SandboxHandle,
        snapshots: WorkspaceSnapshotManager,
        timeout_seconds: int = 60,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.backend = backend
        self.handle = handle
        self.snapshots = snapshots
        self.timeout_seconds = timeout_seconds

    def infer_default_commands(self) -> list[tuple[str, str]]:
        """Auto-detect verification commands when the caller does not provide explicit ones."""
        commands: list[tuple[str, str]] = []
        has_py = any(self.workspace_root.rglob("*.py"))
        if has_py:
            commands.append(("py_compile", "python3 -m compileall -q ."))
            if (self.workspace_root / "tests").exists() or list(self.workspace_root.glob("test_*.py")):
                commands.append(("pytest", "pytest -q"))
        return commands

    async def verify(
        self,
        verify_commands: list[str] | None = None,
        *,
        previous_report: VerificationReport | None = None,
    ) -> VerificationReport:
        plan_cmds: list[tuple[str, str]] = (
            [(f"check_{i}", cmd) for i, cmd in enumerate(verify_commands, start=1)]
            if verify_commands
            else self.infer_default_commands()
        )

        checks: list[VerificationCheck] = []
        all_passed = True

        for name, cmd in plan_cmds:
            res = await self.backend.exec(
                self.handle,
                cmd,
                timeout_seconds=self.timeout_seconds,
            )
            parsed = parse_test_output(res.stdout, res.stderr, res.exit_code)
            passed = bool(parsed["passed"]) and not res.timed_out
            if not passed:
                all_passed = False
            checks.append(
                VerificationCheck(
                    name=name,
                    command=cmd,
                    passed=passed,
                    exit_code=res.exit_code,
                    passed_count=int(parsed["passed_count"]),
                    failed_count=int(parsed["failed_count"]),
                    failed_tests=list(parsed["failed_tests"]),
                    summary=str(parsed["summary"])[:1500],
                    duration_ms=res.duration_ms,
                )
            )

        regression = False
        if previous_report is not None:
            prev_failed = sum(c.failed_count for c in previous_report.checks)
            curr_failed = sum(c.failed_count for c in checks)
            if (previous_report.passed and not all_passed) or curr_failed > prev_failed:
                regression = True

        diff = await self.snapshots.diff_against_baseline()
        return VerificationReport(
            passed=all_passed,
            checks=checks,
            regression_detected=regression,
            diff_summary=diff,
        )
