"""Hardened Docker CLI sandbox backend and deterministic local fallback backend."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from codeforge.exceptions import SandboxError
from codeforge.sandbox.redactor import OutputSanitizer
from codeforge.types import ExecResult, SandboxSpec, new_id


@dataclass
class SandboxHandle:
    sandbox_id: str
    container_name: str
    spec: SandboxSpec
    created_at: float = field(default_factory=time.monotonic)
    in_use: bool = False
    exec_count: int = 0


class SandboxBackend(ABC):
    """Abstract runtime contract for isolated command execution."""

    @abstractmethod
    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        """Provision a new isolated sandbox container."""

    @abstractmethod
    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        workdir: str | None = None,
        timeout_seconds: int = 45,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Execute a command inside the sandbox with strict timeout and output bounds."""

    @abstractmethod
    async def healthcheck(self, handle: SandboxHandle) -> bool:
        """Return True if the sandbox container is healthy and responsive."""

    @abstractmethod
    async def destroy(self, handle: SandboxHandle) -> None:
        """Force-terminate and remove all sandbox resources."""


class DockerCLIBackend(SandboxBackend):
    """Production Docker sandbox backend with kernel-level defense-in-depth flags.

    Hardening guarantees applied on every container:
    - Non-root UID/GID execution (default 10001:10001)
    - Read-only root filesystem with bounded `noexec,nosuid` tmpfs mounts
    - `--cap-drop=ALL` and `--security-opt=no-new-privileges:true`
    - Optional custom Seccomp syscall allowlist profile
    - Network isolation (`--network=none` by default)
    - Cgroup limits on CPU, memory (swap disabled), and PIDs (anti-fork-bomb)
    """

    def __init__(
        self,
        docker_bin: str = "docker",
        sanitizer: OutputSanitizer | None = None,
    ) -> None:
        self.docker_bin = docker_bin
        self.sanitizer = sanitizer or OutputSanitizer()

    def build_run_args(self, container_name: str, spec: SandboxSpec) -> list[str]:
        """Construct the hardened `docker run` CLI argument vector."""
        workspace_host = str(Path(spec.workspace_host_path).resolve())
        args: list[str] = [
            self.docker_bin,
            "run",
            "-d",
            "--rm",
            "--init",
            "--name",
            container_name,
            "--label",
            "managed-by=codeforge",
            "--user",
            f"{spec.uid}:{spec.gid}",
            "--network",
            spec.network_mode,
            "--cpus",
            f"{spec.cpu_cores:.2f}",
            "--memory",
            f"{spec.memory_mb}m",
            "--memory-swap",
            f"{spec.memory_mb}m",
            "--pids-limit",
            str(spec.pids_limit),
            "--workdir",
            spec.workspace_mount_path,
            "--volume",
            f"{workspace_host}:{spec.workspace_mount_path}:rw",
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,size={spec.tmpfs_size_mb}m",
            "--tmpfs",
            f"/var/tmp:rw,noexec,nosuid,size={max(32, spec.tmpfs_size_mb // 2)}m",
            "--tmpfs",
            "/home/sandbox/.cache:rw,noexec,nosuid,size=128m",
        ]

        if spec.read_only_rootfs:
            args.append("--read-only")
        if spec.drop_all_caps:
            args.extend(["--cap-drop", "ALL"])
        if spec.no_new_privileges:
            args.extend(["--security-opt", "no-new-privileges:true"])
        if spec.seccomp_profile_path:
            profile_path = Path(spec.seccomp_profile_path).resolve()
            if profile_path.exists():
                args.extend(["--security-opt", f"seccomp={profile_path}"])

        for key, value in spec.env.items():
            args.extend(["-e", f"{key}={value}"])

        args.extend([spec.image, "sleep", "infinity"])
        return args

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        sandbox_id = new_id("sbx")
        container_name = f"codeforge-{sandbox_id}"
        cmd = self.build_run_args(container_name, spec)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"Failed to launch hardened container '{container_name}': {err}")

        return SandboxHandle(
            sandbox_id=sandbox_id,
            container_name=container_name,
            spec=spec,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        workdir: str | None = None,
        timeout_seconds: int = 45,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        target_dir = workdir or handle.spec.workspace_mount_path
        args: list[str] = [
            self.docker_bin,
            "exec",
            "-i",
            "--user",
            f"{handle.spec.uid}:{handle.spec.gid}",
            "--workdir",
            target_dir,
        ]
        for key, value in (env or {}).items():
            args.extend(["-e", f"{key}={value}"])
        # Wrap with `timeout` inside the container as well so orphaned child trees are reaped.
        inner_cmd = f"timeout -k 2 {timeout_seconds} bash -lc {shlex.quote(command)}"
        args.extend([handle.container_name, "bash", "-c", inner_cmd])

        started = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_seconds + 3,
            )
            exit_code = proc.returncode if proc.returncode is not None else -1
            if exit_code == 124:
                timed_out = True
        except TimeoutError:
            timed_out = True
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            exit_code = 124

        duration_ms = (time.perf_counter() - started) * 1000.0
        handle.exec_count += 1

        stdout_clean, out_trunc, out_red = self.sanitizer.sanitize(
            stdout_b.decode("utf-8", errors="replace")
        )
        stderr_clean, err_trunc, err_red = self.sanitizer.sanitize(
            stderr_b.decode("utf-8", errors="replace")
        )
        return ExecResult(
            command=command,
            exit_code=exit_code,
            stdout=stdout_clean,
            stderr=stderr_clean,
            duration_ms=round(duration_ms, 2),
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            redacted_count=out_red + err_red,
        )

    async def healthcheck(self, handle: SandboxHandle) -> bool:
        proc = await asyncio.create_subprocess_exec(
            self.docker_bin,
            "inspect",
            "-f",
            "{{.State.Running}}",
            handle.container_name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, _ = await proc.communicate()
        return proc.returncode == 0 and stdout_b.decode("utf-8", errors="ignore").strip() == "true"

    async def destroy(self, handle: SandboxHandle) -> None:
        proc = await asyncio.create_subprocess_exec(
            self.docker_bin,
            "rm",
            "-f",
            handle.container_name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()


class LocalMockSandboxBackend(SandboxBackend):
    """Subprocess-backed local sandbox for offline unit tests and CI without Docker Daemon.

    Enforces workspace working directory, minimal scrubbed environment, process-group
    timeout killing, and identical output redaction/truncation semantics.
    """

    def __init__(self, sanitizer: OutputSanitizer | None = None) -> None:
        self.sanitizer = sanitizer or OutputSanitizer()
        self._active: dict[str, SandboxHandle] = {}

    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        workspace = Path(spec.workspace_host_path).resolve()
        if not workspace.exists():
            raise SandboxError(f"Workspace path does not exist: {workspace}")
        sandbox_id = new_id("mock_sbx")
        handle = SandboxHandle(
            sandbox_id=sandbox_id,
            container_name=f"local-{sandbox_id}",
            spec=spec,
        )
        self._active[sandbox_id] = handle
        return handle

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        workdir: str | None = None,
        timeout_seconds: int = 45,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        if handle.sandbox_id not in self._active:
            raise SandboxError(f"Sandbox '{handle.sandbox_id}' is not active.")

        root = Path(handle.spec.workspace_host_path).resolve()
        if workdir and workdir != handle.spec.workspace_mount_path:
            candidate = Path(workdir)
            if candidate.is_absolute() and str(candidate).startswith(handle.spec.workspace_mount_path):
                rel = str(candidate).removeprefix(handle.spec.workspace_mount_path).lstrip("/")
                cwd = (root / rel).resolve()
            else:
                cwd = (root / candidate).resolve()
            if root != cwd and root not in cwd.parents:
                raise SandboxError(f"Workdir escapes workspace root: {workdir}")
        else:
            cwd = root

        # Minimal scrubbed env prevents leaking host API keys into sandbox commands.
        venv_bin = str(Path(sys.executable).resolve().parent)
        base_path = os.environ.get("PATH", "/usr/bin:/bin")
        scrubbed_env = {
            "PATH": f"{venv_bin}:{base_path}",
            "HOME": str(root),
            "LANG": "C.UTF-8",
            "PYTHONPATH": str(root),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        scrubbed_env.update(handle.spec.env)
        if env:
            scrubbed_env.update(env)

        started = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=str(cwd),
            env=scrubbed_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            exit_code = proc.returncode if proc.returncode is not None else -1
        except TimeoutError:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout_b, stderr_b = await proc.communicate()
            exit_code = 124

        duration_ms = (time.perf_counter() - started) * 1000.0
        handle.exec_count += 1

        stdout_clean, out_trunc, out_red = self.sanitizer.sanitize(
            stdout_b.decode("utf-8", errors="replace")
        )
        stderr_clean, err_trunc, err_red = self.sanitizer.sanitize(
            stderr_b.decode("utf-8", errors="replace")
        )
        return ExecResult(
            command=command,
            exit_code=exit_code,
            stdout=stdout_clean,
            stderr=stderr_clean,
            duration_ms=round(duration_ms, 2),
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            redacted_count=out_red + err_red,
        )

    async def healthcheck(self, handle: SandboxHandle) -> bool:
        return handle.sandbox_id in self._active

    async def destroy(self, handle: SandboxHandle) -> None:
        self._active.pop(handle.sandbox_id, None)
