"""FastAPI control plane exposing run submission, SSE telemetry streaming, and HITL approvals."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from codeforge.policy.approval import ApprovalGate
from codeforge.runtime.event_store import EventStore
from codeforge.runtime.scheduler import TaskScheduler
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.types import AgentState, RunRequest

_CONSOLE_HTML_PATH = Path(__file__).parent / "console.html"


class CreateRunBody(BaseModel):
    task: str = Field(..., min_length=1)
    workspace_path: str = Field(..., min_length=1)
    verify_commands: list[str] = Field(default_factory=list)
    priority: int = Field(default=5, ge=1, le=10)
    auto_approve: bool = False
    resume_from_run_id: str | None = None


class ApprovalDecisionBody(BaseModel):
    approved: bool
    session_scope: bool = False
    scope_pattern: str | None = None
    reviewer: str = "console_operator"
    comment: str = ""


def create_app(
    *,
    scheduler: TaskScheduler,
    event_store: EventStore,
    approval_gate: ApprovalGate,
    sandbox_pool: WarmContainerPool,
) -> FastAPI:
    """Create the CodeForge FastAPI control-plane application."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            await sandbox_pool.close_all()

    app = FastAPI(
        title="CodeForge Controllable Coding Agent Control Plane",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/", response_class=HTMLResponse)
    async def console_index() -> HTMLResponse:
        if not _CONSOLE_HTML_PATH.exists():
            return HTMLResponse("<h1>CodeForge Control Plane</h1>")
        return HTMLResponse(_CONSOLE_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "sandbox_pool": sandbox_pool.stats(),
            "pending_approvals": len(approval_gate.list_pending()),
        }

    @app.post("/api/runs")
    async def submit_run(body: CreateRunBody) -> dict[str, Any]:
        req = RunRequest(
            task=body.task,
            workspace_path=body.workspace_path,
            verify_commands=body.verify_commands,
            priority=body.priority,
            auto_approve=body.auto_approve,
            resume_from_run_id=body.resume_from_run_id,
        )
        record = await scheduler.submit(req)
        return record.model_dump(mode="json")

    @app.get("/api/runs")
    async def list_runs(limit: int = 30) -> list[dict[str, Any]]:
        return [r.model_dump(mode="json") for r in event_store.list_runs(limit=limit)]

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        record = event_store.get_run(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return record.model_dump(mode="json")

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(run_id: str, after_seq: int = 0) -> StreamingResponse:
        if event_store.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

        async def _sse_generator() -> AsyncIterator[str]:
            last_seq = after_seq
            for ev in event_store.load_events(run_id, after_seq=last_seq):
                last_seq = ev.seq
                yield f"id: {ev.seq}\nevent: {ev.event_type.value}\ndata: {ev.model_dump_json()}\n\n"

            current = event_store.get_run(run_id)
            if current and current.state in {
                AgentState.COMPLETED,
                AgentState.FAILED,
                AgentState.ABORTED,
            }:
                return

            async with event_store.subscribe(run_id) as queue:
                while True:
                    try:
                        ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                        if ev.seq <= last_seq:
                            continue
                        last_seq = ev.seq
                        yield f"id: {ev.seq}\nevent: {ev.event_type.value}\ndata: {ev.model_dump_json()}\n\n"
                        if ev.event_type.value == "run_finished":
                            break
                    except TimeoutError:
                        yield ": keep-alive\n\n"

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        cancelled = scheduler.cancel(run_id)
        return {"run_id": run_id, "cancelled": cancelled}

    @app.get("/api/approvals")
    async def list_approvals(run_id: str | None = None) -> list[dict[str, Any]]:
        return [req.model_dump(mode="json") for req in approval_gate.list_pending(run_id=run_id)]

    @app.post("/api/approvals/{request_id}")
    async def resolve_approval(request_id: str, body: ApprovalDecisionBody) -> dict[str, Any]:
        try:
            res = approval_gate.resolve(
                request_id,
                approved=body.approved,
                session_scope=body.session_scope,
                scope_pattern=body.scope_pattern,
                reviewer=body.reviewer,
                comment=body.comment,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return res.model_dump(mode="json")

    return app
