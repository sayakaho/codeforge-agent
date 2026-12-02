"""Dual-sink SQLite WAL + JSONL event store with pub/sub SSE streaming and replay."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from codeforge.types import AgentEvent, AgentState, EventType, RunRecord, utc_now


class EventStore:
    """Persists immutable AgentEvents and RunRecords to SQLite (WAL) and JSONL.

    Supports live in-process subscriptions for SSE streaming as well as deterministic
    time-travel replay and crash-recovery context reconstruction.
    """

    def __init__(self, data_dir: str | Path, buffer_size: int = 256) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "codeforge.db"
        self.runs_dir = self.data_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_size = buffer_size

        self._seq_counters: dict[str, int] = defaultdict(int)
        self._subscribers: dict[str, set[asyncio.Queue[AgentEvent]]] = defaultdict(set)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    task TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    state TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq);
                """
            )

    def save_run(self, record: RunRecord) -> None:
        record.updated_at = utc_now()
        payload = record.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, task, workspace_path, state, created_at, updated_at, record_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    state = excluded.state,
                    updated_at = excluded.updated_at,
                    record_json = excluded.record_json
                """,
                (
                    record.run_id,
                    record.task,
                    record.workspace_path,
                    record.state.value,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    payload,
                ),
            )

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT record_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return RunRecord.model_validate_json(row["record_json"])

    def list_runs(self, limit: int = 50) -> list[RunRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT record_json FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunRecord.model_validate_json(r["record_json"]) for r in rows]

    async def append_event(
        self,
        run_id: str,
        event_type: EventType,
        state: AgentState,
        payload: dict[str, Any] | None = None,
    ) -> AgentEvent:
        self._seq_counters[run_id] += 1
        event = AgentEvent(
            seq=self._seq_counters[run_id],
            run_id=run_id,
            event_type=event_type,
            state=state,
            payload=payload or {},
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (event_id, run_id, seq, event_type, state, timestamp, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.run_id,
                    event.seq,
                    event.event_type.value,
                    event.state.value,
                    event.timestamp.isoformat(),
                    json.dumps(event.payload, ensure_ascii=False, default=str),
                ),
            )

        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = run_dir / "events.jsonl"
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

        for queue in list(self._subscribers.get(run_id, ())):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(event)

        return event

    def load_events(self, run_id: str, *, after_seq: int = 0) -> list[AgentEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, run_id, seq, event_type, state, timestamp, payload_json
                FROM events
                WHERE run_id = ? AND seq > ?
                ORDER BY seq ASC
                """,
                (run_id, after_seq),
            ).fetchall()

        events: list[AgentEvent] = []
        for r in rows:
            events.append(
                AgentEvent(
                    event_id=r["event_id"],
                    run_id=r["run_id"],
                    seq=int(r["seq"]),
                    event_type=EventType(r["event_type"]),
                    state=AgentState(r["state"]),
                    timestamp=r["timestamp"],
                    payload=json.loads(r["payload_json"]),
                )
            )
        return events

    def reconstruct_resume_summary(self, run_id: str) -> str:
        """Build a concise replay digest from a prior run's event stream for checkpoint resume."""
        events = self.load_events(run_id)
        if not events:
            return ""
        lines = [f"Resumed context from prior run `{run_id}` ({len(events)} recorded events):"]
        for ev in events:
            if ev.event_type == EventType.PLAN_CREATED:
                lines.append(f"- Prior plan: {ev.payload.get('summary', '')}")
            elif ev.event_type == EventType.TOOL_RESULT:
                status = "OK" if ev.payload.get("ok") else f"ERR({ev.payload.get('error_category')})"
                lines.append(f"- Step #{ev.seq} tool `{ev.payload.get('name')}` -> {status}")
            elif ev.event_type == EventType.VERIFICATION_COMPLETED:
                lines.append(f"- Verification passed={ev.payload.get('passed')}")
            elif ev.event_type == EventType.ROLLBACK_EXECUTED:
                lines.append(f"- Rolled back to checkpoint `{ev.payload.get('checkpoint_id')}`")
            elif ev.event_type == EventType.ERROR:
                lines.append(f"- Failure: {ev.payload.get('error', '')}")
        return "\n".join(lines[-30:])

    @asynccontextmanager
    async def subscribe(self, run_id: str) -> AsyncIterator[asyncio.Queue[AgentEvent]]:
        queue: asyncio.Queue[AgentEvent] = asyncio.Queue(maxsize=self.buffer_size)
        self._subscribers[run_id].add(queue)
        try:
            yield queue
        finally:
            self._subscribers[run_id].discard(queue)
            if not self._subscribers[run_id]:
                self._subscribers.pop(run_id, None)
