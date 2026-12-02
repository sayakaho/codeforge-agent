"""Main Plan-Act-Verify-Reflect-Rollback Coding Agent FSM orchestrator."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from codeforge.agent.prompts import (
    CODER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_reflection_prompt,
)
from codeforge.agent.state_machine import AgentStateMachine
from codeforge.agent.stuck_detector import StuckDetector
from codeforge.agent.verifier import VerificationRunner
from codeforge.codeintel.repo_map import RepoIndexer
from codeforge.config import CodeForgeConfig
from codeforge.exceptions import BudgetExceededError
from codeforge.llm.client import LLMClient
from codeforge.mcp_server.router import MCPToolRouter
from codeforge.mcp_server.tools import SandboxToolkit
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import BudgetGuard, PolicyEngine
from codeforge.runtime.event_store import EventStore
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager
from codeforge.types import (
    AgentState,
    ApprovalRequest,
    EventType,
    LLMMessage,
    PlanDAG,
    PlanStep,
    PolicyDecision,
    PolicyEvaluation,
    RunRecord,
    RunRequest,
    SandboxSpec,
    VerificationReport,
)


class CodingAgentOrchestrator:
    """Coordinates isolated sandbox execution, policy governance, and closed-loop verification."""

    def __init__(
        self,
        *,
        config: CodeForgeConfig,
        llm_client: LLMClient,
        sandbox_pool: WarmContainerPool,
        event_store: EventStore,
        approval_gate: ApprovalGate,
        policy_engine: PolicyEngine | None = None,
    ) -> None:
        self.config = config
        self.llm = llm_client
        self.sandbox_pool = sandbox_pool
        self.event_store = event_store
        self.approval_gate = approval_gate
        self._explicit_policy = policy_engine

    async def execute_run(
        self,
        request: RunRequest,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> RunRecord:
        started = time.perf_counter()
        workspace = Path(request.workspace_path).resolve()
        fsm = AgentStateMachine(AgentState.INIT)
        record = RunRecord(
            run_id=request.run_id,
            task=request.task,
            workspace_path=str(workspace),
            state=fsm.state,
        )
        self.event_store.save_run(record)
        await self.event_store.append_event(
            request.run_id,
            EventType.RUN_CREATED,
            fsm.state,
            {"task": request.task, "workspace": str(workspace)},
        )

        async def _transition(target: AgentState, reason: str) -> None:
            tr = fsm.transition(target, reason)
            record.state = fsm.state
            self.event_store.save_run(record)
            await self.event_store.append_event(
                request.run_id,
                EventType.STATE_TRANSITION,
                fsm.state,
                {"from": tr.source.value, "to": tr.target.value, "reason": reason},
            )

        policy = self._explicit_policy or PolicyEngine.from_yaml(
            workspace, self.config.policy.policy_file
        )
        budget_guard = BudgetGuard(self.config.agent)
        stuck_detector = StuckDetector(repeat_threshold=self.config.agent.stuck_repeat_threshold)
        shadow_root = Path(self.config.runtime.data_dir).resolve() / "shadows" / request.run_id
        snapshots = WorkspaceSnapshotManager(workspace, shadow_root)
        indexer = RepoIndexer(workspace)

        spec = SandboxSpec(
            image=self.config.sandbox.image,
            workspace_host_path=str(workspace),
            workspace_mount_path=self.config.sandbox.workspace_mount_path,
            network_mode=self.config.sandbox.network_mode,
            read_only_rootfs=self.config.sandbox.read_only_rootfs,
            drop_all_caps=self.config.sandbox.drop_all_caps,
            no_new_privileges=self.config.sandbox.no_new_privileges,
            seccomp_profile_path=self.config.sandbox.seccomp_profile,
            cpu_cores=self.config.sandbox.cpu_cores,
            memory_mb=self.config.sandbox.memory_mb,
            pids_limit=self.config.sandbox.pids_limit,
            tmpfs_size_mb=self.config.sandbox.tmpfs_size_mb,
        )

        router: MCPToolRouter | None = None
        try:
            async with self.sandbox_pool.lease(spec) as handle:
                # 1. REPO_INDEXING: initialize shadow-git baseline and AST symbol graph.
                await _transition(AgentState.REPO_INDEXING, "Index repository and capture baseline")
                baseline_chk = await snapshots.initialize()
                record.last_green_checkpoint = baseline_chk
                record.metrics.checkpoints_created += 1
                await self.event_store.append_event(
                    request.run_id,
                    EventType.CHECKPOINT_CREATED,
                    fsm.state,
                    baseline_chk.model_dump(mode="json"),
                )

                index_stats = indexer.build_index()
                repo_map = indexer.render_repo_map(
                    max_tokens=self.config.agent.repo_map_max_tokens,
                    query=request.task,
                )
                await self.event_store.append_event(
                    request.run_id,
                    EventType.REPO_INDEXED,
                    fsm.state,
                    index_stats,
                )

                async def _on_policy_eval(ev: PolicyEvaluation) -> None:
                    if ev.decision == PolicyDecision.DENY:
                        record.metrics.policy_denials += 1
                    await self.event_store.append_event(
                        request.run_id,
                        EventType.POLICY_EVALUATED,
                        fsm.state,
                        ev.model_dump(mode="json"),
                    )

                async def _on_approval_event(req: ApprovalRequest, stage: str) -> None:
                    if stage == "requested":
                        record.metrics.approvals_requested += 1
                        await _transition(
                            AgentState.AWAITING_APPROVAL,
                            f"Awaiting approval for {req.action_type}:{req.target}",
                        )
                        await self.event_store.append_event(
                            request.run_id,
                            EventType.APPROVAL_REQUESTED,
                            fsm.state,
                            req.model_dump(mode="json"),
                        )
                    else:
                        if stage.startswith("resolved:approved"):
                            record.metrics.approvals_granted += 1
                        await self.event_store.append_event(
                            request.run_id,
                            EventType.APPROVAL_RESOLVED,
                            fsm.state,
                            {"request_id": req.request_id, "stage": stage},
                        )
                        if fsm.state == AgentState.AWAITING_APPROVAL:
                            await _transition(AgentState.EXECUTING, f"Approval {stage}")

                toolkit = SandboxToolkit(
                    run_id=request.run_id,
                    workspace_root=workspace,
                    backend=self.sandbox_pool.backend,
                    handle=handle,
                    policy=policy,
                    approval_gate=self.approval_gate,
                    snapshots=snapshots,
                    indexer=indexer,
                    auto_approve=request.auto_approve,
                    default_exec_timeout=self.config.sandbox.default_exec_timeout_seconds,
                    on_policy_evaluated=_on_policy_eval,
                    on_approval_event=_on_approval_event,
                )
                router = MCPToolRouter(toolkit)
                if self.config.mcp.external_servers:
                    await router.connect_external_servers(self.config.mcp.external_servers)

                verifier = VerificationRunner(
                    workspace_root=workspace,
                    backend=self.sandbox_pool.backend,
                    handle=handle,
                    snapshots=snapshots,
                    timeout_seconds=self.config.sandbox.default_exec_timeout_seconds,
                )

                # 2. PLANNING: build structured execution DAG from RepoMap.
                await _transition(AgentState.PLANNING, "Synthesize structured PlanDAG")
                resume_digest = (
                    self.event_store.reconstruct_resume_summary(request.resume_from_run_id)
                    if request.resume_from_run_id
                    else ""
                )
                plan = await self._generate_plan(request.task, repo_map, resume_digest, record)
                record.plan = plan
                await self.event_store.append_event(
                    request.run_id,
                    EventType.PLAN_CREATED,
                    fsm.state,
                    plan.model_dump(mode="json"),
                )

                # 3. EXECUTING <-> VERIFYING <-> ROLLING_BACK <-> REFLECTING closed loop.
                await _transition(AgentState.EXECUTING, "Begin controlled tool execution loop")
                messages: list[LLMMessage] = [
                    LLMMessage(role="system", content=CODER_SYSTEM_PROMPT),
                    LLMMessage(
                        role="user",
                        content=self._build_initial_coder_prompt(
                            request.task, repo_map, plan, resume_digest
                        ),
                    ),
                ]
                tool_schemas = router.openai_tool_schemas()
                last_verification: VerificationReport | None = None

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        await _transition(AgentState.ABORTED, "Run cancelled by operator")
                        break

                    budget_guard.check(record.metrics)
                    record.metrics.steps_executed += 1

                    llm_resp = await self.llm.generate(messages, tools=tool_schemas)
                    record.metrics.usage.add(llm_resp.usage)
                    await self.event_store.append_event(
                        request.run_id,
                        EventType.LLM_CALL,
                        fsm.state,
                        {
                            "step": record.metrics.steps_executed,
                            "model": llm_resp.model,
                            "latency_ms": llm_resp.latency_ms,
                            "tool_call_count": len(llm_resp.tool_calls),
                            "usage": llm_resp.usage.model_dump(),
                        },
                    )
                    messages.append(
                        LLMMessage(
                            role="assistant",
                            content=llm_resp.content,
                            tool_calls=llm_resp.tool_calls,
                        )
                    )

                    # No tool calls signals the model believes implementation is ready for verification.
                    if not llm_resp.tool_calls:
                        await _transition(AgentState.VERIFYING, "Run closed-loop verification suite")
                        ver_report = await verifier.verify(
                            request.verify_commands or None,
                            previous_report=last_verification,
                        )
                        last_verification = ver_report
                        record.last_verification = ver_report
                        record.metrics.files_modified = len(ver_report.diff_summary.files_changed)
                        record.metrics.lines_changed = (
                            ver_report.diff_summary.lines_added + ver_report.diff_summary.lines_deleted
                        )
                        await self.event_store.append_event(
                            request.run_id,
                            EventType.VERIFICATION_COMPLETED,
                            fsm.state,
                            ver_report.model_dump(mode="json"),
                        )

                        if ver_report.passed:
                            green_chk = await snapshots.create_checkpoint(
                                f"verified_step_{record.metrics.steps_executed}",
                                verified_green=True,
                            )
                            record.last_green_checkpoint = green_chk
                            record.metrics.checkpoints_created += 1
                            record.final_summary = llm_resp.content or "Task verified and completed."
                            record.final_diff = ver_report.diff_summary
                            await self.event_store.append_event(
                                request.run_id,
                                EventType.CHECKPOINT_CREATED,
                                fsm.state,
                                green_chk.model_dump(mode="json"),
                            )
                            await _transition(AgentState.COMPLETED, "All verification gates passed")
                            break

                        # Verification failed -> optional rollback + reflection recovery.
                        if record.metrics.replans_triggered >= self.config.agent.max_replans:
                            record.error = "Verification failed after exhausting reflection retries."
                            record.final_diff = ver_report.diff_summary
                            await _transition(AgentState.FAILED, record.error)
                            break

                        rolled_to = await self._maybe_rollback_and_reflect(
                            fsm_transition=_transition,
                            snapshots=snapshots,
                            indexer=indexer,
                            stuck_detector=stuck_detector,
                            record=record,
                            trigger_reason=(
                                "Regression detected in verification suite"
                                if ver_report.regression_detected
                                else "Verification checks failed"
                            ),
                            diagnostics=self._format_verification_diagnostics(ver_report),
                            should_rollback=(
                                self.config.agent.auto_rollback_on_regression
                                and ver_report.regression_detected
                            ),
                            messages=messages,
                        )
                        _ = rolled_to
                        continue

                    # Dispatch tool calls sequentially to preserve deterministic sandbox state.
                    triggered_stuck = None
                    for call in llm_resp.tool_calls:
                        record.metrics.tool_calls_total += 1
                        await self.event_store.append_event(
                            request.run_id,
                            EventType.TOOL_CALLED,
                            fsm.state,
                            call.model_dump(mode="json"),
                        )
                        tool_result = await router.dispatch(call)
                        if not tool_result.ok:
                            record.metrics.tool_calls_failed += 1

                        await self.event_store.append_event(
                            request.run_id,
                            EventType.TOOL_RESULT,
                            fsm.state,
                            {
                                "call_id": tool_result.call_id,
                                "name": tool_result.name,
                                "ok": tool_result.ok,
                                "error_category": tool_result.error_category,
                                "duration_ms": tool_result.duration_ms,
                                "output_preview": tool_result.output[:1200],
                            },
                        )
                        messages.append(
                            LLMMessage(
                                role="tool",
                                tool_call_id=call.call_id,
                                name=call.name,
                                content=tool_result.output,
                            )
                        )

                        file_content_after = self._read_mutated_file_if_applicable(workspace, call)
                        stuck_sig = stuck_detector.record_tool_step(
                            call, tool_result, file_content_after=file_content_after
                        )
                        if stuck_sig is not None:
                            triggered_stuck = stuck_sig
                            break

                    # Refresh diff metrics for blast-radius budget enforcement.
                    diff_now = await snapshots.diff_against_baseline()
                    record.metrics.files_modified = len(diff_now.files_changed)
                    record.metrics.lines_changed = diff_now.lines_added + diff_now.lines_deleted
                    budget_guard.check(record.metrics)

                    if triggered_stuck is not None:
                        await self.event_store.append_event(
                            request.run_id,
                            EventType.STUCK_DETECTED,
                            fsm.state,
                            {
                                "kind": triggered_stuck.kind,
                                "reason": triggered_stuck.reason,
                                "signature": triggered_stuck.signature,
                            },
                        )
                        if record.metrics.replans_triggered >= self.config.agent.max_replans:
                            record.error = f"Agent stuck ({triggered_stuck.kind}) with no retries left."
                            await _transition(AgentState.FAILED, record.error)
                            break

                        await self._maybe_rollback_and_reflect(
                            fsm_transition=_transition,
                            snapshots=snapshots,
                            indexer=indexer,
                            stuck_detector=stuck_detector,
                            record=record,
                            trigger_reason=triggered_stuck.reason,
                            diagnostics="Stuck detector interrupted repetitive or oscillating actions.",
                            should_rollback=True,
                            messages=messages,
                        )

        except BudgetExceededError as exc:
            record.error = str(exc)
            await self.event_store.append_event(
                request.run_id,
                EventType.ERROR,
                fsm.state,
                {"error": str(exc), "type": "budget_exceeded"},
            )
            if not fsm.is_terminal:
                await _transition(AgentState.FAILED, str(exc))
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            await self.event_store.append_event(
                request.run_id,
                EventType.ERROR,
                fsm.state,
                {"error": record.error, "type": type(exc).__name__},
            )
            if not fsm.is_terminal:
                await _transition(AgentState.FAILED, record.error)
        finally:
            if router is not None:
                await router.close()
            record.metrics.wall_time_ms = round((time.perf_counter() - started) * 1000.0, 2)
            record.state = fsm.state
            self.event_store.save_run(record)
            await self.event_store.append_event(
                request.run_id,
                EventType.RUN_FINISHED,
                fsm.state,
                {
                    "state": record.state.value,
                    "error": record.error,
                    "metrics": record.metrics.model_dump(mode="json"),
                },
            )

        return record

    async def _generate_plan(
        self,
        task: str,
        repo_map: str,
        resume_digest: str,
        record: RunRecord,
    ) -> PlanDAG:
        user_msg = f"Task:\n{task}\n\n{repo_map}"
        if resume_digest:
            user_msg += f"\n\n{resume_digest}"

        resp = await self.llm.generate(
            [
                LLMMessage(role="system", content=PLANNER_SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_msg),
            ],
            response_format_json=True,
        )
        record.metrics.usage.add(resp.usage)

        try:
            raw = resp.content.strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            parsed = json.loads(raw)
            return PlanDAG.model_validate(parsed)
        except Exception:
            return PlanDAG(
                summary=f"Inspect codebase, implement fix for: {task[:120]}, and verify tests.",
                steps=[
                    PlanStep(step_id="s1", title="Inspect relevant symbols and failing tests"),
                    PlanStep(step_id="s2", title="Apply targeted incremental patch", depends_on=["s1"]),
                    PlanStep(step_id="s3", title="Run verification test suite", depends_on=["s2"]),
                ],
            )

    async def _maybe_rollback_and_reflect(
        self,
        *,
        fsm_transition,
        snapshots: WorkspaceSnapshotManager,
        indexer: RepoIndexer,
        stuck_detector: StuckDetector,
        record: RunRecord,
        trigger_reason: str,
        diagnostics: str,
        should_rollback: bool,
        messages: list[LLMMessage],
    ) -> str | None:
        rolled_back_id: str | None = None
        green = snapshots.latest_green_checkpoint()
        if should_rollback and green is not None:
            await fsm_transition(AgentState.ROLLING_BACK, f"Rollback to {green.checkpoint_id}")
            await snapshots.rollback(green.checkpoint_id)
            indexer.build_index()
            rolled_back_id = green.checkpoint_id
            record.metrics.rollbacks_executed += 1
            await self.event_store.append_event(
                record.run_id,
                EventType.ROLLBACK_EXECUTED,
                AgentState.ROLLING_BACK,
                {"checkpoint_id": green.checkpoint_id, "reason": trigger_reason},
            )

        await fsm_transition(AgentState.REFLECTING, trigger_reason)
        record.metrics.replans_triggered += 1
        stuck_detector.reset_after_recovery()

        reflection_msg = build_reflection_prompt(
            trigger_reason=trigger_reason,
            verification_summary=diagnostics,
            rolled_back_to=rolled_back_id,
        )
        await self.event_store.append_event(
            record.run_id,
            EventType.REFLECTION_GENERATED,
            AgentState.REFLECTING,
            {
                "trigger_reason": trigger_reason,
                "rolled_back_to": rolled_back_id,
                "replan_index": record.metrics.replans_triggered,
            },
        )
        messages.append(LLMMessage(role="user", content=reflection_msg))
        await fsm_transition(AgentState.EXECUTING, "Resume execution with reflection guidance")
        return rolled_back_id

    @staticmethod
    def _build_initial_coder_prompt(
        task: str,
        repo_map: str,
        plan: PlanDAG,
        resume_digest: str,
    ) -> str:
        plan_lines = "\n".join(
            f"  - [{s.step_id}] {s.title} (files={s.target_files}, verify={s.verify_command})"
            for s in plan.steps
        )
        parts = [
            f"## Coding Task\n{task}",
            f"## Execution Plan\nSummary: {plan.summary}\n{plan_lines}",
            f"## Repository Map\n{repo_map}",
        ]
        if resume_digest:
            parts.append(f"## Prior Run Context\n{resume_digest}")
        return "\n\n".join(parts)

    @staticmethod
    def _format_verification_diagnostics(report: VerificationReport) -> str:
        blocks: list[str] = []
        for chk in report.checks:
            status = "PASS" if chk.passed else "FAIL"
            blocks.append(
                f"[{status}] {chk.name} (`{chk.command}`, exit={chk.exit_code}, "
                f"passed={chk.passed_count}, failed={chk.failed_count})\n"
                f"Failed tests: {chk.failed_tests}\n{chk.summary}"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _read_mutated_file_if_applicable(workspace: Path, call) -> str | None:
        if call.name not in {"apply_search_replace", "apply_unified_diff", "write_file"}:
            return None
        rel = call.arguments.get("path")
        if not isinstance(rel, str):
            return None
        target = (workspace / rel).resolve()
        if workspace != target and workspace not in target.parents:
            return None
        if target.exists() and target.is_file():
            try:
                return target.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return None
        return None
