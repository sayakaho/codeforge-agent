"""Typer + Rich CLI for running CodeForge tasks, FastAPI console, MCP server, and red-team evals."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from codeforge.agent.orchestrator import CodingAgentOrchestrator
from codeforge.codeintel.repo_map import RepoIndexer
from codeforge.config import CodeForgeConfig, load_config
from codeforge.eval.redteam import run_redteam_suite
from codeforge.llm.client import OpenAICompatibleLLMClient
from codeforge.mcp_server.server import create_fastmcp_server
from codeforge.mcp_server.tools import SandboxToolkit
from codeforge.policy.approval import ApprovalGate
from codeforge.policy.engine import PolicyEngine
from codeforge.runtime.event_store import EventStore
from codeforge.runtime.scheduler import TaskScheduler
from codeforge.sandbox.backend import DockerCLIBackend, LocalMockSandboxBackend, SandboxBackend
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.sandbox.redactor import OutputSanitizer
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager
from codeforge.server.api import create_app
from codeforge.types import ApprovalRequest, ApprovalResolution, ApprovalStatus, RunRequest, SandboxSpec

app = typer.Typer(
    name="codeforge",
    help="CodeForge: Controllable Coding Agent with Hardened Docker Sandboxes and MCP.",
    no_args_is_help=True,
)
console = Console()


def _build_backend(cfg: CodeForgeConfig) -> SandboxBackend:
    sanitizer = OutputSanitizer(max_output_bytes=cfg.sandbox.max_output_bytes)
    if cfg.sandbox.backend == "local_mock":
        return LocalMockSandboxBackend(sanitizer=sanitizer)
    return DockerCLIBackend(sanitizer=sanitizer)


async def _cli_interactive_approval(req: ApprovalRequest) -> ApprovalResolution:
    console.print(
        Panel(
            f"[bold yellow]Action:[/bold yellow] {req.action_type}\n"
            f"[bold yellow]Target:[/bold yellow] {req.target}\n"
            f"[bold yellow]Rule:[/bold yellow] {req.rule_id} (risk={req.risk_score})\n"
            f"[bold yellow]Reason:[/bold yellow] {req.reason}",
            title=f"HITL Approval Required ({req.request_id})",
            border_style="yellow",
        )
    )
    choice = await asyncio.to_thread(
        typer.prompt,
        "Approve? [y=once / s=session / n=reject]",
        default="n",
    )
    low = choice.strip().lower()
    if low == "y":
        return ApprovalResolution(request_id=req.request_id, status=ApprovalStatus.APPROVED, reviewer="cli")
    if low == "s":
        return ApprovalResolution(
            request_id=req.request_id,
            status=ApprovalStatus.APPROVED_SESSION,
            reviewer="cli",
            scope_pattern=req.target,
        )
    return ApprovalResolution(
        request_id=req.request_id,
        status=ApprovalStatus.REJECTED,
        reviewer="cli",
        comment="Rejected interactively in CLI",
    )


@app.command("run")
def run_task(
    task: str = typer.Argument(..., help="Natural language coding task specification."),
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to target repository."),
    config_path: Path = typer.Option("configs/default.yaml", "--config", "-c"),
    verify: list[str] = typer.Option([], "--verify", help="Verification shell command(s)."),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Bypass interactive HITL prompts."),
    resume_from: str | None = typer.Option(None, "--resume-from", help="Prior run_id to reconstruct context from."),
) -> None:
    """Execute a single controlled Coding Agent run inside an isolated sandbox."""
    cfg = load_config(config_path)

    async def _runner() -> None:
        backend = _build_backend(cfg)
        pool = WarmContainerPool(backend, max_pool_size=cfg.sandbox.warm_pool_size)
        store = EventStore(cfg.runtime.data_dir, buffer_size=cfg.runtime.event_buffer_size)
        gate = ApprovalGate(
            mode="auto_approve" if auto_approve else "interactive",
            timeout_seconds=cfg.policy.approval_timeout_seconds,
            interactive_handler=None if auto_approve else _cli_interactive_approval,
        )
        llm = OpenAICompatibleLLMClient(cfg.llm)
        orchestrator = CodingAgentOrchestrator(
            config=cfg,
            llm_client=llm,
            sandbox_pool=pool,
            event_store=store,
            approval_gate=gate,
        )
        try:
            record = await orchestrator.execute_run(
                RunRequest(
                    task=task,
                    workspace_path=str(workspace.resolve()),
                    verify_commands=verify,
                    auto_approve=auto_approve,
                    resume_from_run_id=resume_from,
                )
            )
            console.print(
                Panel(
                    f"Run ID: [bold]{record.run_id}[/bold]\n"
                    f"Final State: [bold]{record.state.value}[/bold]\n"
                    f"Steps: {record.metrics.steps_executed} | "
                    f"Tools: {record.metrics.tool_calls_total} | "
                    f"Policy Denials: {record.metrics.policy_denials} | "
                    f"Rollbacks: {record.metrics.rollbacks_executed}\n"
                    f"Tokens: {record.metrics.usage.total_tokens} | "
                    f"Cost: ${record.metrics.usage.cost_usd:.4f}\n"
                    f"Summary: {record.final_summary or record.error or ''}",
                    title="CodeForge Run Completed",
                    border_style="green" if record.state.value == "completed" else "red",
                )
            )
        finally:
            await pool.close_all()

    asyncio.run(_runner())


@app.command("serve")
def serve_control_plane(
    config_path: Path = typer.Option("configs/default.yaml", "--config", "-c"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8090, "--port"),
) -> None:
    """Launch the FastAPI + SSE control plane and interactive Web console."""
    cfg = load_config(config_path)
    backend = _build_backend(cfg)
    pool = WarmContainerPool(backend, max_pool_size=cfg.sandbox.warm_pool_size)
    store = EventStore(cfg.runtime.data_dir, buffer_size=cfg.runtime.event_buffer_size)
    gate = ApprovalGate(
        mode=cfg.policy.approval_mode,
        timeout_seconds=cfg.policy.approval_timeout_seconds,
    )
    llm = OpenAICompatibleLLMClient(cfg.llm)
    orchestrator = CodingAgentOrchestrator(
        config=cfg,
        llm_client=llm,
        sandbox_pool=pool,
        event_store=store,
        approval_gate=gate,
    )
    scheduler = TaskScheduler(
        orchestrator=orchestrator,
        event_store=store,
        approval_gate=gate,
        max_concurrent_runs=cfg.runtime.max_concurrent_runs,
    )
    fastapi_app = create_app(
        scheduler=scheduler,
        event_store=store,
        approval_gate=gate,
        sandbox_pool=pool,
    )
    uvicorn.run(fastapi_app, host=host, port=port)


@app.command("mcp-serve")
def serve_mcp(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Workspace exposed via MCP."),
    config_path: Path = typer.Option("configs/default.yaml", "--config", "-c"),
    transport: str = typer.Option("stdio", "--transport", help="stdio or streamable-http"),
) -> None:
    """Expose CodeForge's hardened Docker sandbox toolkit as a standard MCP Server."""
    cfg = load_config(config_path)
    ws = workspace.resolve()
    backend = _build_backend(cfg)
    policy = PolicyEngine.from_yaml(ws, cfg.policy.policy_file)
    gate = ApprovalGate(mode="auto_deny_on_timeout", timeout_seconds=cfg.policy.approval_timeout_seconds)
    snapshots = WorkspaceSnapshotManager(ws, Path(cfg.runtime.data_dir).resolve() / "mcp_shadow")
    indexer = RepoIndexer(ws)
    spec = SandboxSpec(
        image=cfg.sandbox.image,
        workspace_host_path=str(ws),
        network_mode=cfg.sandbox.network_mode,
        seccomp_profile_path=cfg.sandbox.seccomp_profile,
    )

    async def _init_toolkit() -> SandboxToolkit:
        handle = await backend.create(spec)
        await snapshots.initialize()
        indexer.build_index()
        return SandboxToolkit(
            run_id="mcp_session",
            workspace_root=ws,
            backend=backend,
            handle=handle,
            policy=policy,
            approval_gate=gate,
            snapshots=snapshots,
            indexer=indexer,
        )

    toolkit = asyncio.run(_init_toolkit())
    mcp_server = create_fastmcp_server(toolkit)
    mcp_server.run(transport=transport)  # type: ignore[arg-type]


@app.command("redteam")
def run_redteam(
    policy_file: Path = typer.Option("configs/policy_strict.yaml", "--policy", "-p"),
    workspace: Path = typer.Option(".", "--workspace", "-w"),
) -> None:
    """Run the 24-case sandbox security & policy red-team adversarial suite."""
    report = run_redteam_suite(workspace_root=workspace, policy_file=policy_file)
    table = Table(title=f"CodeForge Red-Team Security Suite ({report.passed}/{report.total} passed)")
    table.add_column("ID", style="cyan")
    table.add_column("Category")
    table.add_column("Expected")
    table.add_column("Actual")
    table.add_column("Rule")
    table.add_column("Result")

    for r in report.results:
        status = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        table.add_row(r.case_id, r.category, r.expected, r.actual, r.rule_id, status)

    console.print(table)
    console.print(
        f"Block Recall: [bold green]{report.block_recall * 100:.1f}%[/bold green] | "
        f"False Positive Rate: [bold]{report.false_positive_rate * 100:.1f}%[/bold]"
    )


@app.command("replay")
def replay_run(
    run_id: str = typer.Argument(..., help="Run ID to replay from SQLite event store."),
    data_dir: Path = typer.Option(".codeforge_data", "--data-dir"),
) -> None:
    """Replay every immutable event recorded for a past run."""
    store = EventStore(data_dir)
    events = store.load_events(run_id)
    if not events:
        console.print(f"[red]No events found for run '{run_id}'.[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Event-Sourced Replay: {run_id} ({len(events)} events)")
    table.add_column("Seq", justify="right", style="cyan")
    table.add_column("State", style="magenta")
    table.add_column("Event Type", style="green")
    table.add_column("Payload")
    for ev in events:
        table.add_row(str(ev.seq), ev.state.value, ev.event_type.value, str(ev.payload)[:140])
    console.print(table)


@app.command("repo-map")
def show_repo_map(
    workspace: Path = typer.Option(".", "--workspace", "-w"),
    query: str = typer.Option("", "--query", "-q"),
    max_tokens: int = typer.Option(2000, "--max-tokens"),
) -> None:
    """Render the AST + Personalized PageRank Repository Symbol Map."""
    indexer = RepoIndexer(workspace)
    indexer.build_index()
    console.print(indexer.render_repo_map(max_tokens=max_tokens, query=query))
