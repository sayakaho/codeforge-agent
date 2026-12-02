"""Asynchronous warm container pool to eliminate sandbox cold-start latency."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from codeforge.sandbox.backend import SandboxBackend, SandboxHandle
from codeforge.types import SandboxSpec


class WarmContainerPool:
    """Maintains pre-warmed sandboxes keyed by canonical workspace path and image.

    Containers whose execution count exceeds `max_execs_before_recycle` or fail
    healthchecks are transparently replaced to prevent state drift.
    """

    def __init__(
        self,
        backend: SandboxBackend,
        max_pool_size: int = 2,
        max_execs_before_recycle: int = 64,
    ) -> None:
        self.backend = backend
        self.max_pool_size = max_pool_size
        self.max_execs_before_recycle = max_execs_before_recycle
        self._idle: dict[tuple[str, str], list[SandboxHandle]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _pool_key(spec: SandboxSpec) -> tuple[str, str]:
        return (spec.image, str(Path(spec.workspace_host_path).resolve()))

    async def prewarm(self, spec: SandboxSpec, count: int | None = None) -> int:
        """Provision up to `count` idle sandboxes ahead of incoming tasks."""
        target = self.max_pool_size if count is None else min(count, self.max_pool_size)
        key = self._pool_key(spec)
        created = 0
        async with self._lock:
            bucket = self._idle.setdefault(key, [])
            needed = max(0, target - len(bucket))

        for _ in range(needed):
            handle = await self.backend.create(spec)
            async with self._lock:
                self._idle.setdefault(key, []).append(handle)
            created += 1
        return created

    async def acquire(self, spec: SandboxSpec) -> SandboxHandle:
        """Lease a healthy warm sandbox or spin up a fresh one on cache miss."""
        key = self._pool_key(spec)
        candidate: SandboxHandle | None = None

        async with self._lock:
            bucket = self._idle.get(key)
            if bucket:
                candidate = bucket.pop()

        if candidate is not None:
            healthy = await self.backend.healthcheck(candidate)
            if healthy and candidate.exec_count < self.max_execs_before_recycle:
                candidate.in_use = True
                return candidate
            await self.backend.destroy(candidate)

        handle = await self.backend.create(spec)
        handle.in_use = True
        return handle

    async def release(self, handle: SandboxHandle, *, taint: bool = False) -> None:
        """Return a sandbox to the warm pool or destroy it if tainted/over-capacity."""
        handle.in_use = False
        should_destroy = taint or handle.exec_count >= self.max_execs_before_recycle
        if not should_destroy and not await self.backend.healthcheck(handle):
            should_destroy = True

        if should_destroy or self.max_pool_size == 0:
            await self.backend.destroy(handle)
            return

        key = self._pool_key(handle.spec)
        async with self._lock:
            bucket = self._idle.setdefault(key, [])
            if len(bucket) < self.max_pool_size:
                bucket.append(handle)
                return

        await self.backend.destroy(handle)

    @asynccontextmanager
    async def lease(self, spec: SandboxSpec) -> AsyncIterator[SandboxHandle]:
        handle = await self.acquire(spec)
        tainted = False
        try:
            yield handle
        except Exception:
            tainted = True
            raise
        finally:
            await self.release(handle, taint=tainted)

    async def close_all(self) -> None:
        """Tear down every idle sandbox managed by this pool."""
        async with self._lock:
            handles = [h for bucket in self._idle.values() for h in bucket]
            self._idle.clear()
        await asyncio.gather(*(self.backend.destroy(h) for h in handles), return_exceptions=True)

    def stats(self) -> dict[str, int]:
        idle_total = sum(len(v) for v in self._idle.values())
        return {
            "max_pool_size": self.max_pool_size,
            "idle_containers": idle_total,
            "workspace_buckets": len(self._idle),
        }
