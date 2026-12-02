"""Priority-aware asyncio multi-run task scheduler with bounded concurrency and cancellation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from codeforge.policy.approval import ApprovalGate
from codeforge.runtime.event_store import EventStore
from codeforge.types import AgentState, RunRecord, RunRequest

if TYPE_CHECKING:
    from codeforge.agent.orchestrator import CodingAgentOrchestrator


@dataclass(order=True)
class _ScheduledItem:
    priority: int
    seq: int
    request: RunRequest = field(compare=False)
    cancel_event: asyncio.Event = field(compare=False)
    done_future: asyncio.Future[RunRecord] = field(compare=False)


class TaskScheduler:
    """Schedules concurrent coding runs behind a bounded semaphore and priority queue."""

    def __init__(
        self,
        *,
        orchestrator: CodingAgentOrchestrator,
        event_store: EventStore,
        approval_gate: ApprovalGate,
        max_concurrent_runs: int = 4,
    ) -> None:
        self.orchestrator = orchestrator
        self.event_store = event_store
        self.approval_gate = approval_gate
        self.max_concurrent_runs = max_concurrent_runs

        self._queue: asyncio.PriorityQueue[_ScheduledItem] = asyncio.PriorityQueue()
        self._workers: list[asyncio.Task[None]] = []
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._futures: dict[str, asyncio.Future[RunRecord]] = {}
        self._submit_seq = 0
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for idx in range(self.max_concurrent_runs):
            worker = asyncio.create_task(self._worker_loop(idx), name=f"codeforge-worker-{idx}")
            self._workers.append(worker)

    async def stop(self) -> None:
        for ev in self._cancel_events.values():
            ev.set()
        for worker in self._workers:
            worker.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False

    async def submit(self, request: RunRequest) -> RunRecord:
        """Enqueue a coding run and return its initial RunRecord immediately."""
        if not self._started:
            await self.start()

        loop = asyncio.get_running_loop()
        cancel_ev = asyncio.Event()
        fut: asyncio.Future[RunRecord] = loop.create_future()
        self._submit_seq += 1

        initial = RunRecord(
            run_id=request.run_id,
            task=request.task,
            workspace_path=request.workspace_path,
            state=AgentState.INIT,
        )
        self.event_store.save_run(initial)
        self._cancel_events[request.run_id] = cancel_ev
        self._futures[request.run_id] = fut

        # Higher `request.priority` (1..10) runs first -> negate for min-heap PriorityQueue.
        await self._queue.put(
            _ScheduledItem(
                priority=-request.priority,
                seq=self._submit_seq,
                request=request,
                cancel_event=cancel_ev,
                done_future=fut,
            )
        )
        return initial

    async def wait_for(self, run_id: str) -> RunRecord:
        fut = self._futures.get(run_id)
        if fut is not None:
            return await fut
        rec = self.event_store.get_run(run_id)
        if rec is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return rec

    def cancel(self, run_id: str) -> bool:
        ev = self._cancel_events.get(run_id)
        if ev is None:
            return False
        ev.set()
        self.approval_gate.cancel_run_approvals(run_id, reason="Cancelled via TaskScheduler")
        return True

    async def _worker_loop(self, worker_id: int) -> None:
        _ = worker_id
        while True:
            item = await self._queue.get()
            try:
                record = await self.orchestrator.execute_run(
                    item.request,
                    cancel_event=item.cancel_event,
                )
                if not item.done_future.done():
                    item.done_future.set_result(record)
            except Exception as exc:
                if not item.done_future.done():
                    item.done_future.set_exception(exc)
            finally:
                self._cancel_events.pop(item.request.run_id, None)
                self._queue.task_done()
