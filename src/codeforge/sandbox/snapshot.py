"""Shadow-Git zero-invasion workspace checkpoint, diff, and atomic rollback engine."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

from codeforge.exceptions import SnapshotError
from codeforge.types import CheckpointInfo, DiffSummary, new_id


class WorkspaceSnapshotManager:
    """Tracks workspace mutations inside an isolated shadow git directory.

    Using a dedicated `GIT_DIR` (`.codeforge-git` inside runtime storage rather than the
    user's `.git`) guarantees that checkpoints, diffs, and rollbacks never pollute or
    corrupt the repository's real git history, index, or stash.
    """

    def __init__(self, workspace_path: str | Path, shadow_store_root: str | Path) -> None:
        self.workspace_path = Path(workspace_path).resolve()
        self.shadow_git_dir = Path(shadow_store_root).resolve() / "shadow.git"
        self._checkpoints: dict[str, CheckpointInfo] = {}
        self._baseline_sha: str | None = None

    def _git_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "GIT_DIR": str(self.shadow_git_dir),
                "GIT_WORK_TREE": str(self.workspace_path),
                "GIT_AUTHOR_NAME": "CodeForge Agent",
                "GIT_AUTHOR_EMAIL": "agent@codeforge.local",
                "GIT_COMMITTER_NAME": "CodeForge Agent",
                "GIT_COMMITTER_EMAIL": "agent@codeforge.local",
            }
        )
        return env

    async def _run_git(
        self,
        *args: str,
        check: bool = True,
        use_worktree: bool = True,
    ) -> str:
        env = self._git_env() if use_worktree else dict(os.environ)
        proc = await asyncio.create_subprocess_exec(
            "git",
            *args,
            cwd=str(self.workspace_path),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        if check and proc.returncode != 0:
            raise SnapshotError(f"git {' '.join(args)} failed: {stderr.strip()}")
        return stdout

    async def initialize(self) -> CheckpointInfo:
        """Create the shadow repository and capture the immutable baseline checkpoint."""
        if not self.workspace_path.exists():
            raise SnapshotError(f"Workspace does not exist: {self.workspace_path}")

        if self.shadow_git_dir.exists():
            shutil.rmtree(self.shadow_git_dir)
        self.shadow_git_dir.parent.mkdir(parents=True, exist_ok=True)

        await self._run_git("init", "--bare", str(self.shadow_git_dir), use_worktree=False)
        exclude_file = self.shadow_git_dir / "info" / "exclude"
        exclude_file.parent.mkdir(parents=True, exist_ok=True)
        exclude_file.write_text(
            ".git/\n.codeforge_data/\n.venv/\n__pycache__/\n*.pyc\nnode_modules/\n.pytest_cache/\n",
            encoding="utf-8",
        )

        baseline = await self.create_checkpoint("baseline", verified_green=True)
        self._baseline_sha = baseline.commit_sha
        return baseline

    async def create_checkpoint(
        self,
        label: str,
        *,
        verified_green: bool = False,
    ) -> CheckpointInfo:
        """Stage the current worktree into the shadow index and commit an atomic snapshot."""
        await self._run_git("add", "-A")
        await self._run_git("commit", "--allow-empty", "-m", f"checkpoint:{label}")
        sha = (await self._run_git("rev-parse", "HEAD")).strip()

        diff = await self.diff_against_baseline() if self._baseline_sha else DiffSummary()
        info = CheckpointInfo(
            checkpoint_id=new_id("chk"),
            commit_sha=sha,
            label=label,
            files_changed=len(diff.files_changed),
            lines_added=diff.lines_added,
            lines_deleted=diff.lines_deleted,
            verified_green=verified_green,
        )
        self._checkpoints[info.checkpoint_id] = info
        return info

    async def rollback(self, checkpoint_id: str) -> CheckpointInfo:
        """Atomically restore the workspace to a previously recorded checkpoint."""
        info = self._checkpoints.get(checkpoint_id)
        if info is None:
            raise SnapshotError(f"Unknown checkpoint_id: {checkpoint_id}")

        await self._run_git("reset", "--hard", info.commit_sha)
        # Clean untracked files introduced after the checkpoint while respecting shadow excludes.
        await self._run_git("clean", "-fd")
        return info

    async def diff_against_baseline(self) -> DiffSummary:
        """Compute unified diff and line-change counts from the initial baseline."""
        if not self._baseline_sha:
            return DiffSummary()
        await self._run_git("add", "-A")
        numstat = await self._run_git("diff", "--cached", "--numstat", self._baseline_sha)
        unified = await self._run_git("diff", "--cached", self._baseline_sha)

        files: list[str] = []
        added = 0
        deleted = 0
        for line in numstat.splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            a_str, d_str, path = parts[0], parts[1], parts[2]
            files.append(path)
            if a_str.isdigit():
                added += int(a_str)
            if d_str.isdigit():
                deleted += int(d_str)

        return DiffSummary(
            files_changed=files,
            lines_added=added,
            lines_deleted=deleted,
            unified_diff=unified,
        )

    def list_checkpoints(self) -> list[CheckpointInfo]:
        return list(self._checkpoints.values())

    def latest_green_checkpoint(self) -> CheckpointInfo | None:
        greens = [c for c in self._checkpoints.values() if c.verified_green]
        return greens[-1] if greens else None
