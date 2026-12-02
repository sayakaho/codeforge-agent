"""Controlled coding tool suite enforcing policy, HITL approval, syntax checks, and snapshots."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from codeforge.codeintel.patch_engine import PatchEngine, SearchReplaceBlock
from codeforge.codeintel.repo_map import RepoIndexer
from codeforge.exceptions import (
    ApprovalDeniedError,
    PatchApplicationError,
    PolicyViolationError,
    ToolExecutionError,
)
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import PolicyEngine
from codeforge.sandbox.backend import SandboxBackend, SandboxHandle
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager
from codeforge.types import (
    ApprovalRequest,
    PolicyDecision,
    PolicyEvaluation,
    ToolSpec,
)

PolicyAuditCallback = Callable[[PolicyEvaluation], Awaitable[None]]
ApprovalNotifyCallback = Callable[[ApprovalRequest, str], Awaitable[None]]


def parse_test_output(stdout: str, stderr: str, exit_code: int) -> dict[str, Any]:
    """Extract structured pass/fail counts and failing test IDs from pytest/unittest output."""
    combined = f"{stdout}\n{stderr}"
    passed = 0
    failed = 0

    m_pass = re.search(r"(\d+)\s+passed", combined)
    if m_pass:
        passed = int(m_pass.group(1))
    m_fail = re.search(r"(\d+)\s+failed", combined)
    if m_fail:
        failed = int(m_fail.group(1))
    m_err = re.search(r"(\d+)\s+errors?", combined)
    if m_err:
        failed += int(m_err.group(1))

    failed_tests = re.findall(r"^FAILED\s+([^\s]+)", combined, flags=re.MULTILINE)
    if not failed_tests:
        failed_tests = re.findall(r"^ERROR\s+([^\s]+)", combined, flags=re.MULTILINE)

    summary_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if any(k in ln for k in ("FAILED", "ERROR", "AssertionError", "passed", "failed"))
    ][-12:]

    return {
        "passed": exit_code == 0,
        "exit_code": exit_code,
        "passed_count": passed,
        "failed_count": failed,
        "failed_tests": failed_tests[:25],
        "summary": "\n".join(summary_lines) or combined.strip()[-800:],
    }


class SandboxToolkit:
    """High-level controlled coding tools bound to one isolated sandbox session."""

    def __init__(
        self,
        *,
        run_id: str,
        workspace_root: Path,
        backend: SandboxBackend,
        handle: SandboxHandle,
        policy: PolicyEngine,
        approval_gate: ApprovalGate,
        snapshots: WorkspaceSnapshotManager,
        indexer: RepoIndexer,
        patch_engine: PatchEngine | None = None,
        auto_approve: bool = False,
        default_exec_timeout: int = 45,
        on_policy_evaluated: PolicyAuditCallback | None = None,
        on_approval_event: ApprovalNotifyCallback | None = None,
    ) -> None:
        self.run_id = run_id
        self.workspace_root = workspace_root.resolve()
        self.backend = backend
        self.handle = handle
        self.policy = policy
        self.approval_gate = approval_gate
        self.snapshots = snapshots
        self.indexer = indexer
        self.patch_engine = patch_engine or PatchEngine()
        self.auto_approve = auto_approve
        self.default_exec_timeout = default_exec_timeout
        self.on_policy_evaluated = on_policy_evaluated
        self.on_approval_event = on_approval_event

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="get_repo_map",
                description="Generate a PageRank-ranked repository symbol map within a token budget.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Optional search keywords to bias ranking."},
                        "focus_files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Relative file paths to boost in ranking.",
                        },
                        "max_tokens": {"type": "integer", "minimum": 256, "maximum": 8192},
                    },
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="search_symbols",
                description="Search AST-indexed classes, functions, and methods by name or signature.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 1},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="find_references",
                description="Find cross-file references to a symbol across indexed source files.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "symbol_name": {"type": "string", "minLength": 1},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["symbol_name"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="read_file_range",
                description="Read a numbered line slice of a workspace file under path policy control.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "start_line": {"type": "integer", "minimum": 1},
                        "end_line": {"type": "integer", "minimum": 1},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="grep_code",
                description="Search text or regex patterns across workspace source files.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "minLength": 1},
                        "subdir": {"type": "string"},
                        "max_matches": {"type": "integer", "minimum": 1, "maximum": 200},
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="apply_search_replace",
                description="Apply exact or indent-aligned SEARCH/REPLACE blocks with pre-write syntax validation.",
                mutating=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "blocks": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "search": {"type": "string", "minLength": 1},
                                    "replace": {"type": "string"},
                                },
                                "required": ["search", "replace"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["path", "blocks"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="apply_unified_diff",
                description="Apply a unified diff patch to a file with pre-write syntax validation.",
                mutating=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "unified_diff": {"type": "string", "minLength": 1},
                    },
                    "required": ["path", "unified_diff"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="write_file",
                description="Create or replace a workspace file after policy check and syntax pre-check.",
                mutating=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="sandbox_exec",
                description="Execute a shell command inside the hardened Docker sandbox after policy and approval checks.",
                mutating=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "minLength": 1},
                        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="run_tests",
                description="Run a test command in the sandbox and return structured pass/fail diagnostics.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "minLength": 1},
                        "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 300},
                    },
                    "required": ["command"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name="checkpoint_manage",
                description="Manage zero-invasion shadow-git checkpoints: list, create, diff, or rollback.",
                mutating=True,
                input_schema={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["list", "create", "diff", "rollback"]},
                        "label": {"type": "string"},
                        "checkpoint_id": {"type": "string"},
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            ),
        ]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        dispatch = {
            "get_repo_map": self._get_repo_map,
            "search_symbols": self._search_symbols,
            "find_references": self._find_references,
            "read_file_range": self._read_file_range,
            "grep_code": self._grep_code,
            "apply_search_replace": self._apply_search_replace,
            "apply_unified_diff": self._apply_unified_diff,
            "write_file": self._write_file,
            "sandbox_exec": self._sandbox_exec,
            "run_tests": self._run_tests,
            "checkpoint_manage": self._checkpoint_manage,
        }
        handler = dispatch.get(name)
        if handler is None:
            raise ToolExecutionError(f"Unknown builtin tool: {name}")
        return await handler(arguments)

    async def _enforce_policy(self, evaluation: PolicyEvaluation, context: dict[str, Any] | None = None) -> None:
        if self.on_policy_evaluated is not None:
            await self.on_policy_evaluated(evaluation)

        if evaluation.decision == PolicyDecision.DENY:
            raise PolicyViolationError(
                rule_id=evaluation.rule_id,
                reason=evaluation.reason,
                risk_score=evaluation.risk_score,
            )

        if evaluation.decision == PolicyDecision.REQUIRE_APPROVAL:
            req = ApprovalRequest(
                run_id=self.run_id,
                action_type=evaluation.action_type,
                target=evaluation.target,
                rule_id=evaluation.rule_id,
                reason=evaluation.reason,
                risk_score=evaluation.risk_score,
                context=context or {},
            )
            if self.on_approval_event is not None:
                await self.on_approval_event(req, "requested")
            try:
                res = await self.approval_gate.request_approval(req, auto_approve=self.auto_approve)
            except ApprovalDeniedError:
                if self.on_approval_event is not None:
                    await self.on_approval_event(req, "denied")
                raise
            if self.on_approval_event is not None:
                await self.on_approval_event(req, f"resolved:{res.status}")

    async def _get_repo_map(self, args: dict[str, Any]) -> str:
        return self.indexer.render_repo_map(
            max_tokens=int(args.get("max_tokens", 2000)),
            focus_files=args.get("focus_files"),
            query=args.get("query"),
        )

    async def _search_symbols(self, args: dict[str, Any]) -> str:
        matches = self.indexer.search_symbols(args["query"], limit=int(args.get("limit", 30)))
        if not matches:
            return f"No symbols matched '{args['query']}'."
        return "\n".join(
            f"{m.file_path}:{m.line}-{m.end_line} [{m.kind}] {m.signature}" for m in matches
        )

    async def _find_references(self, args: dict[str, Any]) -> str:
        refs = self.indexer.find_references(args["symbol_name"], limit=int(args.get("limit", 40)))
        if not refs:
            return f"No references found for '{args['symbol_name']}'."
        return "\n".join(f"{r.file_path}:{r.line}: {r.snippet}" for r in refs)

    async def _read_file_range(self, args: dict[str, Any]) -> str:
        raw_path = args["path"]
        ev = self.policy.evaluate_file_read(raw_path)
        await self._enforce_policy(ev)
        resolved, _ = self.policy.path_guard.resolve_safe_path(raw_path)
        assert resolved is not None
        if not resolved.exists() or not resolved.is_file():
            raise ToolExecutionError(f"File not found: {raw_path}")

        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = min(len(lines), int(args.get("end_line", start + 199)))
        if start > len(lines) and lines:
            return f"File '{ev.target}' has only {len(lines)} lines."
        sliced = [f"{i:>4} | {lines[i - 1]}" for i in range(start, end + 1)]
        header = f"File: {ev.target} (lines {start}-{end} of {len(lines)})"
        return header + "\n" + "\n".join(sliced)

    async def _grep_code(self, args: dict[str, Any]) -> str:
        pattern_str = args["pattern"]
        subdir = args.get("subdir", ".")
        max_matches = int(args.get("max_matches", 60))

        ev = self.policy.evaluate_file_read(subdir)
        await self._enforce_policy(ev)
        root, _ = self.policy.path_guard.resolve_safe_path(subdir)
        assert root is not None

        try:
            regex = re.compile(pattern_str)
        except re.error as exc:
            raise ToolExecutionError(f"Invalid regex '{pattern_str}': {exc}") from exc

        hits: list[str] = []
        skip_dirs = {".git", ".venv", "__pycache__", "node_modules", ".codeforge_data"}
        for path in sorted(root.rglob("*")):
            if any(part in skip_dirs for part in path.parts) or not path.is_file():
                continue
            rel = path.relative_to(self.workspace_root).as_posix()
            if self.policy.evaluate_file_read(rel).decision == PolicyDecision.DENY:
                continue
            try:
                if path.stat().st_size > 512_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                    if len(hits) >= max_matches:
                        return "\n".join(hits) + "\n... [match limit reached]"

        return "\n".join(hits) if hits else f"No matches for /{pattern_str}/."

    async def _apply_search_replace(self, args: dict[str, Any]) -> str:
        raw_path = args["path"]
        ev = self.policy.evaluate_file_write(raw_path, action_type="apply_search_replace")
        await self._enforce_policy(ev, context={"block_count": len(args["blocks"])})
        resolved, _ = self.policy.path_guard.resolve_safe_path(raw_path)
        assert resolved is not None

        blocks = [SearchReplaceBlock(search=b["search"], replace=b["replace"]) for b in args["blocks"]]
        try:
            res = self.patch_engine.apply_search_replace(resolved, blocks, display_path=ev.target)
        except PatchApplicationError as exc:
            raise ToolExecutionError(str(exc)) from exc

        self.indexer.build_index()
        return json.dumps(
            {
                "file": res.file_path,
                "hunks_applied": res.hunks_applied,
                "lines_added": res.lines_added,
                "lines_deleted": res.lines_deleted,
                "diff": res.unified_diff[:4000],
            },
            ensure_ascii=False,
        )

    async def _apply_unified_diff(self, args: dict[str, Any]) -> str:
        raw_path = args["path"]
        ev = self.policy.evaluate_file_write(raw_path, action_type="apply_unified_diff")
        await self._enforce_policy(ev)
        resolved, _ = self.policy.path_guard.resolve_safe_path(raw_path)
        assert resolved is not None

        try:
            res = self.patch_engine.apply_unified_diff(
                resolved, args["unified_diff"], display_path=ev.target
            )
        except PatchApplicationError as exc:
            raise ToolExecutionError(str(exc)) from exc

        self.indexer.build_index()
        return json.dumps(
            {
                "file": res.file_path,
                "hunks_applied": res.hunks_applied,
                "lines_added": res.lines_added,
                "lines_deleted": res.lines_deleted,
            },
            ensure_ascii=False,
        )

    async def _write_file(self, args: dict[str, Any]) -> str:
        raw_path = args["path"]
        ev = self.policy.evaluate_file_write(raw_path, action_type="write_file")
        await self._enforce_policy(ev, context={"bytes": len(args["content"].encode("utf-8"))})
        resolved, _ = self.policy.path_guard.resolve_safe_path(raw_path)
        assert resolved is not None

        try:
            res = self.patch_engine.write_file_checked(
                resolved, args["content"], display_path=ev.target
            )
        except PatchApplicationError as exc:
            raise ToolExecutionError(str(exc)) from exc

        self.indexer.build_index()
        return json.dumps(
            {
                "file": res.file_path,
                "lines_added": res.lines_added,
                "lines_deleted": res.lines_deleted,
            },
            ensure_ascii=False,
        )

    async def _sandbox_exec(self, args: dict[str, Any]) -> str:
        command = args["command"]
        timeout = int(args.get("timeout_seconds", self.default_exec_timeout))
        ev = self.policy.evaluate_shell(command)
        await self._enforce_policy(ev, context={"timeout_seconds": timeout})

        result = await self.backend.exec(
            self.handle,
            command,
            timeout_seconds=timeout,
        )
        return json.dumps(result.model_dump(), ensure_ascii=False)

    async def _run_tests(self, args: dict[str, Any]) -> str:
        command = args["command"]
        timeout = int(args.get("timeout_seconds", self.default_exec_timeout))
        ev = self.policy.evaluate_shell(command)
        await self._enforce_policy(ev, context={"test_runner": True})

        result = await self.backend.exec(
            self.handle,
            command,
            timeout_seconds=timeout,
        )
        parsed = parse_test_output(result.stdout, result.stderr, result.exit_code)
        parsed["duration_ms"] = result.duration_ms
        parsed["timed_out"] = result.timed_out
        return json.dumps(parsed, ensure_ascii=False)

    async def _checkpoint_manage(self, args: dict[str, Any]) -> str:
        action = args["action"]
        if action == "list":
            items = [c.model_dump(mode="json") for c in self.snapshots.list_checkpoints()]
            return json.dumps({"checkpoints": items}, ensure_ascii=False)
        if action == "create":
            label = args.get("label") or "manual_checkpoint"
            info = await self.snapshots.create_checkpoint(label)
            return json.dumps(info.model_dump(mode="json"), ensure_ascii=False)
        if action == "diff":
            diff = await self.snapshots.diff_against_baseline()
            return json.dumps(diff.model_dump(mode="json"), ensure_ascii=False)
        if action == "rollback":
            chk_id = args.get("checkpoint_id")
            if not chk_id:
                raise ToolExecutionError("checkpoint_id is required for rollback.")
            info = await self.snapshots.rollback(chk_id)
            self.indexer.build_index()
            return json.dumps(
                {"rolled_back_to": info.checkpoint_id, "label": info.label},
                ensure_ascii=False,
            )
        raise ToolExecutionError(f"Unsupported checkpoint action: {action}")
