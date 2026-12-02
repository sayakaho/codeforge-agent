"""Asynchronous Human-in-the-Loop (HITL) approval gate with session scoping."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from fnmatch import fnmatch

from codeforge.exceptions import ApprovalDeniedError
from codeforge.types import ApprovalRequest, ApprovalResolution, ApprovalStatus

ApprovalHandler = Callable[[ApprovalRequest], Awaitable[ApprovalResolution]]


class ApprovalGate:
    """Coordinates synchronous CLI prompts and asynchronous HTTP/SSE remote approvals.

    When an operator approves a request with `ApprovalStatus.APPROVED_SESSION`, matching
    `(action_type, scope_pattern)` requests within the same run bypass future interrupts
    while remaining recorded in the audit stream.
    """

    def __init__(
        self,
        *,
        mode: str = "auto_deny_on_timeout",
        timeout_seconds: float = 300.0,
        interactive_handler: ApprovalHandler | None = None,
    ) -> None:
        self.mode = mode
        self.timeout_seconds = timeout_seconds
        self.interactive_handler = interactive_handler
        self._pending: dict[str, tuple[ApprovalRequest, asyncio.Future[ApprovalResolution]]] = {}
        self._session_grants: dict[str, list[tuple[str, str]]] = {}

    def has_session_grant(self, run_id: str, action_type: str, target: str) -> bool:
        for granted_action, pattern in self._session_grants.get(run_id, []):
            if granted_action == action_type and fnmatch(target, pattern):
                return True
        return False

    def list_pending(self, run_id: str | None = None) -> list[ApprovalRequest]:
        items = [req for req, _ in self._pending.values()]
        if run_id is not None:
            return [req for req in items if req.run_id == run_id]
        return items

    async def request_approval(
        self,
        request: ApprovalRequest,
        *,
        auto_approve: bool = False,
    ) -> ApprovalResolution:
        if auto_approve or self.mode == "auto_approve":
            return ApprovalResolution(
                request_id=request.request_id,
                status=ApprovalStatus.APPROVED,
                reviewer="policy:auto_approve",
                comment="Auto-approved by run configuration.",
            )

        if self.has_session_grant(request.run_id, request.action_type, request.target):
            return ApprovalResolution(
                request_id=request.request_id,
                status=ApprovalStatus.APPROVED_SESSION,
                reviewer="policy:session_grant",
                comment="Matched prior session-scoped operator grant.",
            )

        if self.interactive_handler is not None:
            resolution = await self.interactive_handler(request)
            self._record_session_grant(request, resolution)
            self._enforce(resolution)
            return resolution

        loop = asyncio.get_running_loop()
        future: asyncio.Future[ApprovalResolution] = loop.create_future()
        self._pending[request.request_id] = (request, future)

        try:
            resolution = await asyncio.wait_for(future, timeout=self.timeout_seconds)
        except TimeoutError as exc:
            self._pending.pop(request.request_id, None)
            raise ApprovalDeniedError(
                request.request_id,
                f"Timed out after {self.timeout_seconds:.1f}s without operator decision.",
            ) from exc
        finally:
            self._pending.pop(request.request_id, None)

        self._record_session_grant(request, resolution)
        self._enforce(resolution)
        return resolution

    def resolve(
        self,
        request_id: str,
        *,
        approved: bool,
        session_scope: bool = False,
        scope_pattern: str | None = None,
        reviewer: str = "operator",
        comment: str = "",
    ) -> ApprovalResolution:
        entry = self._pending.get(request_id)
        if entry is None:
            raise KeyError(f"No pending approval request with id '{request_id}'.")

        request, future = entry
        if approved:
            status = ApprovalStatus.APPROVED_SESSION if session_scope else ApprovalStatus.APPROVED
        else:
            status = ApprovalStatus.REJECTED

        resolution = ApprovalResolution(
            request_id=request_id,
            status=status,
            reviewer=reviewer,
            comment=comment,
            scope_pattern=scope_pattern or (request.target if session_scope else None),
        )
        if not future.done():
            future.set_result(resolution)
        return resolution

    def cancel_run_approvals(self, run_id: str, reason: str = "Run cancelled") -> None:
        for req_id, (req, fut) in list(self._pending.items()):
            if req.run_id == run_id and not fut.done():
                fut.set_result(
                    ApprovalResolution(
                        request_id=req_id,
                        status=ApprovalStatus.REJECTED,
                        reviewer="system",
                        comment=reason,
                    )
                )

    def _record_session_grant(
        self,
        request: ApprovalRequest,
        resolution: ApprovalResolution,
    ) -> None:
        if resolution.status == ApprovalStatus.APPROVED_SESSION:
            pattern = resolution.scope_pattern or request.target
            self._session_grants.setdefault(request.run_id, []).append(
                (request.action_type, pattern)
            )

    @staticmethod
    def _enforce(resolution: ApprovalResolution) -> None:
        if resolution.status not in {ApprovalStatus.APPROVED, ApprovalStatus.APPROVED_SESSION}:
            raise ApprovalDeniedError(
                resolution.request_id,
                resolution.comment or f"Status={resolution.status}",
            )
