"""Hardened container sandbox, warm pool, shadow-git snapshots, and secret redaction."""

from codeforge.sandbox.backend import (
    DockerCLIBackend,
    LocalMockSandboxBackend,
    SandboxBackend,
    SandboxHandle,
)
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.sandbox.redactor import OutputSanitizer
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager

__all__ = [
    "DockerCLIBackend",
    "LocalMockSandboxBackend",
    "OutputSanitizer",
    "SandboxBackend",
    "SandboxHandle",
    "WarmContainerPool",
    "WorkspaceSnapshotManager",
]
