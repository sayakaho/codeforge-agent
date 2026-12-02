"""End-to-end FSM orchestrator tests: policy denial recovery, regression rollback, and replay."""

from __future__ import annotations

import json
from pathlib import Path

from codeforge.agent.orchestrator import CodingAgentOrchestrator
from codeforge.config import CodeForgeConfig
from codeforge.llm.client import ScriptedMockLLMClient
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import PolicyEngine
from codeforge.runtime.event_store import EventStore
from codeforge.sandbox.backend import LocalMockSandboxBackend
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.types import (
    AgentState,
    EventType,
    LLMResponse,
    RunRequest,
    TokenUsage,
    ToolCallRequest,
)
from tests.conftest import POLICY_FILE


def _usage() -> TokenUsage:
    return TokenUsage(prompt_tokens=200, completion_tokens=60, cost_usd=0.0009)


async def test_orchestrator_end_to_end_bugfix_with_policy_block_and_replay(
    sample_repo: Path,
    tmp_path: Path,
) -> None:
    cfg = CodeForgeConfig()
    cfg.runtime.data_dir = str(tmp_path / "data")
    cfg.sandbox.backend = "local_mock"
    cfg.sandbox.warm_pool_size = 1

    # Scripted trajectory:
    # 1. Planner returns structured PlanDAG JSON
    # 2. Coder attempts a blocked command (`sudo id`) -> PolicyEngine denies it cleanly
    # 3. Coder inspects calculator.py and applies surgical SEARCH/REPLACE fix
    # 4. Coder declares completion -> Orchestrator runs pytest -> green checkpoint -> COMPLETED
    scripted = ScriptedMockLLMClient(
        [
            LLMResponse(
                content=json.dumps(
                    {
                        "summary": "Fix sign error in DiscountCalculator.apply and verify with pytest.",
                        "steps": [
                            {
                                "step_id": "s1",
                                "title": "Inspect and patch app/calculator.py",
                                "target_files": ["app/calculator.py"],
                                "verify_command": "pytest -q",
                            }
                        ],
                    }
                ),
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c1",
                        name="sandbox_exec",
                        arguments={"command": "sudo id"},
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c2",
                        name="apply_search_replace",
                        arguments={
                            "path": "app/calculator.py",
                            "blocks": [
                                {
                                    "search": "return round(subtotal * (1.0 + self.rate), 2)",
                                    "replace": "return round(subtotal * (1.0 - self.rate), 2)",
                                }
                            ],
                        },
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                content="Fixed discount sign bug in DiscountCalculator.apply; all tests pass.",
                usage=_usage(),
                model="scripted-mock",
            ),
        ]
    )

    backend = LocalMockSandboxBackend()
    pool = WarmContainerPool(backend, max_pool_size=1)
    store = EventStore(tmp_path / "data")
    gate = ApprovalGate(mode="auto_approve")
    policy = PolicyEngine.from_yaml(sample_repo, POLICY_FILE)

    orchestrator = CodingAgentOrchestrator(
        config=cfg,
        llm_client=scripted,
        sandbox_pool=pool,
        event_store=store,
        approval_gate=gate,
        policy_engine=policy,
    )

    try:
        record = await orchestrator.execute_run(
            RunRequest(
                run_id="run_e2e_ok",
                task="Fix discount calculation bug so tests pass.",
                workspace_path=str(sample_repo),
                verify_commands=["pytest -q"],
                auto_approve=True,
            )
        )
    finally:
        await pool.close_all()

    assert record.state == AgentState.COMPLETED
    assert record.metrics.policy_denials == 1
    assert record.metrics.tool_calls_total == 2
    assert record.metrics.tool_calls_failed == 1
    assert record.last_verification is not None and record.last_verification.passed is True
    assert "app/calculator.py" in record.final_diff.files_changed

    events = store.load_events("run_e2e_ok")
    event_types = [e.event_type for e in events]
    assert EventType.REPO_INDEXED in event_types
    assert EventType.PLAN_CREATED in event_types
    assert EventType.POLICY_EVALUATED in event_types
    assert EventType.VERIFICATION_COMPLETED in event_types
    assert EventType.RUN_FINISHED in event_types


async def test_orchestrator_stuck_detector_triggers_rollback_and_recovers(
    sample_repo: Path,
    tmp_path: Path,
) -> None:
    cfg = CodeForgeConfig()
    cfg.runtime.data_dir = str(tmp_path / "data_stuck")
    cfg.sandbox.backend = "local_mock"
    cfg.agent.stuck_repeat_threshold = 2

    # Scripted trajectory:
    # 1. Planner JSON
    # 2. Coder makes a bad edit introducing wrong math
    # 3-4. Coder repeats identical failing read twice -> StuckDetector fires -> atomic rollback to baseline + reflect
    # 5. Coder applies correct fix after rollback
    # 6. Finishes -> pytest green -> COMPLETED
    scripted = ScriptedMockLLMClient(
        [
            LLMResponse(
                content=json.dumps({"summary": "Fix calculator", "steps": []}),
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c1",
                        name="apply_search_replace",
                        arguments={
                            "path": "app/calculator.py",
                            "blocks": [
                                {
                                    "search": "return round(subtotal * (1.0 + self.rate), 2)",
                                    "replace": "return round(subtotal * 99.0, 2)",
                                }
                            ],
                        },
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c2",
                        name="read_file_range",
                        arguments={"path": "nonexistent.py"},
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c3",
                        name="read_file_range",
                        arguments={"path": "nonexistent.py"},
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            # After rollback to baseline, `1.0 + self.rate` is restored so this patch succeeds!
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        call_id="c4",
                        name="apply_search_replace",
                        arguments={
                            "path": "app/calculator.py",
                            "blocks": [
                                {
                                    "search": "return round(subtotal * (1.0 + self.rate), 2)",
                                    "replace": "return round(subtotal * (1.0 - self.rate), 2)",
                                }
                            ],
                        },
                    )
                ],
                usage=_usage(),
                model="scripted-mock",
            ),
            LLMResponse(
                content="Recovered via rollback and applied verified fix.",
                usage=_usage(),
                model="scripted-mock",
            ),
        ]
    )

    backend = LocalMockSandboxBackend()
    pool = WarmContainerPool(backend, max_pool_size=1)
    store = EventStore(tmp_path / "data_stuck")
    gate = ApprovalGate(mode="auto_approve")
    policy = PolicyEngine.from_yaml(sample_repo, POLICY_FILE)

    orchestrator = CodingAgentOrchestrator(
        config=cfg,
        llm_client=scripted,
        sandbox_pool=pool,
        event_store=store,
        approval_gate=gate,
        policy_engine=policy,
    )

    try:
        record = await orchestrator.execute_run(
            RunRequest(
                run_id="run_e2e_rollback",
                task="Fix discount calculation bug.",
                workspace_path=str(sample_repo),
                verify_commands=["pytest -q"],
                auto_approve=True,
            )
        )
    finally:
        await pool.close_all()

    assert record.state == AgentState.COMPLETED
    assert record.metrics.rollbacks_executed == 1
    assert record.metrics.replans_triggered == 1
    assert "1.0 - self.rate" in (sample_repo / "app" / "calculator.py").read_text(encoding="utf-8")
