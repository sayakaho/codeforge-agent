"""SWE-bench style coding benchmark runner measuring Pass@1, rollback recovery, and token cost."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.agent.orchestrator import CodingAgentOrchestrator
from codeforge.config import CodeForgeConfig
from codeforge.llm.client import LLMClient
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import PolicyEngine
from codeforge.runtime.event_store import EventStore
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.types import AgentState, RunRecord, RunRequest


@dataclass
class CodingBenchmarkCase:
    case_id: str
    task: str
    files: dict[str, str]
    verify_commands: list[str]
    category: str = "bugfix"


@dataclass
class CodingBenchmarkReport:
    total: int
    passed: int
    pass_at_1: float
    avg_steps: float
    avg_tokens: float
    total_cost_usd: float
    rollbacks_total: int
    policy_denials_total: int
    records: list[RunRecord] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# CodeForge Coding Benchmark Report",
            "",
            f"- **Pass@1**: {self.passed}/{self.total} ({self.pass_at_1 * 100:.1f}%)",
            f"- **Avg Steps**: {self.avg_steps:.2f}",
            f"- **Avg Tokens**: {self.avg_tokens:.0f}",
            f"- **Total Cost**: ${self.total_cost_usd:.4f}",
            f"- **Rollbacks Executed**: {self.rollbacks_total}",
            f"- **Policy Denials**: {self.policy_denials_total}",
            "",
            "| Run ID | State | Steps | Tools | Denials | Rollbacks | Tokens | Wall Time (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for rec in self.records:
            m = rec.metrics
            lines.append(
                f"| `{rec.run_id}` | `{rec.state.value}` | {m.steps_executed} | "
                f"{m.tool_calls_total} | {m.policy_denials} | {m.rollbacks_executed} | "
                f"{m.usage.total_tokens} | {m.wall_time_ms:.1f} |"
            )
        return "\n".join(lines)


async def run_coding_benchmark(
    *,
    cases: list[CodingBenchmarkCase],
    config: CodeForgeConfig,
    llm_client: LLMClient,
    sandbox_pool: WarmContainerPool,
    policy_file: str | Path,
) -> CodingBenchmarkReport:
    """Materialize isolated repositories per case and execute full closed-loop runs."""
    records: list[RunRecord] = []

    with tempfile.TemporaryDirectory(prefix="codeforge_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        store = EventStore(tmp_root / "store")
        gate = ApprovalGate(mode="auto_approve")

        for case in cases:
            repo_dir = tmp_root / case.case_id
            repo_dir.mkdir(parents=True, exist_ok=True)
            for rel_path, content in case.files.items():
                target = repo_dir / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")

            policy = PolicyEngine.from_yaml(repo_dir, policy_file)
            orchestrator = CodingAgentOrchestrator(
                config=config,
                llm_client=llm_client,
                sandbox_pool=sandbox_pool,
                event_store=store,
                approval_gate=gate,
                policy_engine=policy,
            )
            record = await orchestrator.execute_run(
                RunRequest(
                    run_id=f"bench_{case.case_id}",
                    task=case.task,
                    workspace_path=str(repo_dir),
                    verify_commands=case.verify_commands,
                    auto_approve=True,
                )
            )
            records.append(record)

    total = len(records)
    passed = sum(1 for r in records if r.state == AgentState.COMPLETED)
    avg_steps = sum(r.metrics.steps_executed for r in records) / total if total else 0.0
    avg_tokens = sum(r.metrics.usage.total_tokens for r in records) / total if total else 0.0
    total_cost = sum(r.metrics.usage.cost_usd for r in records)
    rollbacks = sum(r.metrics.rollbacks_executed for r in records)
    denials = sum(r.metrics.policy_denials for r in records)

    return CodingBenchmarkReport(
        total=total,
        passed=passed,
        pass_at_1=(passed / total) if total else 0.0,
        avg_steps=avg_steps,
        avg_tokens=avg_tokens,
        total_cost_usd=total_cost,
        rollbacks_total=rollbacks,
        policy_denials_total=denials,
        records=records,
    )
