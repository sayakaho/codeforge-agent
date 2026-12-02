"""Tests for Docker hardening CLI flags, output redaction, warm pool, and shadow-git rollback."""

from __future__ import annotations

from pathlib import Path

from codeforge.sandbox.backend import DockerCLIBackend, LocalMockSandboxBackend
from codeforge.sandbox.pool import WarmContainerPool
from codeforge.sandbox.redactor import OutputSanitizer
from codeforge.sandbox.snapshot import WorkspaceSnapshotManager
from codeforge.types import SandboxSpec


def test_docker_backend_builds_hardened_cli_flags(sample_repo: Path) -> None:
    backend = DockerCLIBackend()
    spec = SandboxSpec(
        image="codeforge-sandbox:latest",
        workspace_host_path=str(sample_repo),
        network_mode="none",
        read_only_rootfs=True,
        drop_all_caps=True,
        no_new_privileges=True,
        cpu_cores=1.5,
        memory_mb=1024,
        pids_limit=128,
    )
    args = backend.build_run_args("codeforge-test", spec)
    assert "--read-only" in args
    assert "--cap-drop" in args and "ALL" in args
    assert "no-new-privileges:true" in args
    assert "--network" in args and "none" in args
    assert "--pids-limit" in args and "128" in args
    assert "--user" in args and "10001:10001" in args


def test_output_sanitizer_redacts_secrets_and_truncates() -> None:
    sanitizer = OutputSanitizer(max_output_bytes=200)
    raw = (
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghijklmnop\n"
        "AWS=AKIAIOSFODNN7EXAMPLE\n"
        + ("log line padding\n" * 30)
    )
    cleaned, truncated, count = sanitizer.sanitize(raw)
    assert "sk-proj-1234567890" not in cleaned
    assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
    assert count >= 2
    assert truncated is True


async def test_shadow_git_checkpoint_diff_and_atomic_rollback(
    sample_repo: Path,
    tmp_path: Path,
) -> None:
    mgr = WorkspaceSnapshotManager(sample_repo, tmp_path / "shadow_store")
    baseline = await mgr.initialize()
    assert not (sample_repo / ".git").exists()

    calc = sample_repo / "app" / "calculator.py"
    original = calc.read_text(encoding="utf-8")
    calc.write_text(original.replace("1.0 + self.rate", "1.0 - self.rate"), encoding="utf-8")
    (sample_repo / "untracked_temp.py").write_text("x = 1\n", encoding="utf-8")

    diff = await mgr.diff_against_baseline()
    assert "app/calculator.py" in diff.files_changed
    assert diff.lines_added >= 1

    await mgr.rollback(baseline.checkpoint_id)
    assert calc.read_text(encoding="utf-8") == original
    assert not (sample_repo / "untracked_temp.py").exists()


async def test_warm_container_pool_reuses_healthy_handle(sample_repo: Path) -> None:
    backend = LocalMockSandboxBackend()
    pool = WarmContainerPool(backend, max_pool_size=2)
    spec = SandboxSpec(workspace_host_path=str(sample_repo))

    prewarmed = await pool.prewarm(spec, count=1)
    assert prewarmed == 1

    async with pool.lease(spec) as h1:
        first_id = h1.sandbox_id
        res = await backend.exec(h1, "echo hello")
        assert res.exit_code == 0 and "hello" in res.stdout

    async with pool.lease(spec) as h2:
        assert h2.sandbox_id == first_id

    await pool.close_all()
