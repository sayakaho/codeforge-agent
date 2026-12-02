"""Strong-typed Pydantic v2 domain models shared across all CodeForge subsystems."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class AgentState(StrEnum):
    INIT = "init"
    REPO_INDEXING = "repo_indexing"
    PLANNING = "planning"
    EXECUTING = "executing"
    AWAITING_APPROVAL = "awaiting_approval"
    VERIFYING = "verifying"
    REFLECTING = "reflecting"
    ROLLING_BACK = "rolling_back"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


class PolicyDecision(StrEnum):
    ALLOW = "allow"
    AUDIT = "audit"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    APPROVED_SESSION = "approved_session"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"


class EventType(StrEnum):
    RUN_CREATED = "run_created"
    STATE_TRANSITION = "state_transition"
    REPO_INDEXED = "repo_indexed"
    PLAN_CREATED = "plan_created"
    LLM_CALL = "llm_call"
    TOOL_CALLED = "tool_called"
    TOOL_RESULT = "tool_result"
    POLICY_EVALUATED = "policy_evaluated"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    CHECKPOINT_CREATED = "checkpoint_created"
    ROLLBACK_EXECUTED = "rollback_executed"
    VERIFICATION_COMPLETED = "verification_completed"
    STUCK_DETECTED = "stuck_detected"
    REFLECTION_GENERATED = "reflection_generated"
    BUDGET_WARNING = "budget_warning"
    RUN_FINISHED = "run_finished"
    ERROR = "error"


class SandboxSpec(BaseModel):
    image: str = "codeforge-sandbox:latest"
    workspace_host_path: str
    workspace_mount_path: str = "/workspace"
    network_mode: str = "none"
    read_only_rootfs: bool = True
    drop_all_caps: bool = True
    no_new_privileges: bool = True
    seccomp_profile_path: str | None = None
    cpu_cores: float = Field(default=1.5, gt=0.1, le=32.0)
    memory_mb: int = Field(default=1024, ge=128, le=65536)
    pids_limit: int = Field(default=128, ge=16, le=4096)
    tmpfs_size_mb: int = Field(default=256, ge=32, le=8192)
    uid: int = 10001
    gid: int = 10001
    env: dict[str, str] = Field(default_factory=dict)


class ExecResult(BaseModel):
    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    timed_out: bool = False
    truncated: bool = False
    redacted_count: int = 0


class CheckpointInfo(BaseModel):
    checkpoint_id: str
    commit_sha: str
    label: str
    created_at: datetime = Field(default_factory=utc_now)
    files_changed: int = 0
    lines_added: int = 0
    lines_deleted: int = 0
    verified_green: bool = False


class DiffSummary(BaseModel):
    files_changed: list[str] = Field(default_factory=list)
    lines_added: int = 0
    lines_deleted: int = 0
    unified_diff: str = ""


class PolicyEvaluation(BaseModel):
    decision: PolicyDecision
    rule_id: str
    reason: str
    risk_score: int = Field(default=0, ge=0, le=100)
    action_type: str
    target: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: new_id("apr"))
    run_id: str
    action_type: str
    target: str
    rule_id: str
    reason: str
    risk_score: int = 50
    context: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ApprovalResolution(BaseModel):
    request_id: str
    status: ApprovalStatus
    reviewer: str = "operator"
    comment: str = ""
    scope_pattern: str | None = None
    resolved_at: datetime = Field(default_factory=utc_now)


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]
    source: str = "builtin_sandbox"
    mutating: bool = False


class ToolCallRequest(BaseModel):
    call_id: str = Field(default_factory=lambda: new_id("call"))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    call_id: str
    name: str
    ok: bool
    output: str
    error_category: str | None = None
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: TokenUsage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.cost_usd += other.cost_usd


class LLMMessage(BaseModel):
    role: str
    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    latency_ms: float = 0.0
    finish_reason: str = "stop"


class PlanStep(BaseModel):
    step_id: str
    title: str
    rationale: str = ""
    target_files: list[str] = Field(default_factory=list)
    verify_command: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    status: str = "pending"


class PlanDAG(BaseModel):
    summary: str
    steps: list[PlanStep] = Field(default_factory=list)
    revision: int = 1


class VerificationCheck(BaseModel):
    name: str
    command: str
    passed: bool
    exit_code: int
    passed_count: int = 0
    failed_count: int = 0
    failed_tests: list[str] = Field(default_factory=list)
    summary: str = ""
    duration_ms: float = 0.0


class VerificationReport(BaseModel):
    passed: bool
    checks: list[VerificationCheck] = Field(default_factory=list)
    regression_detected: bool = False
    diff_summary: DiffSummary = Field(default_factory=DiffSummary)
    created_at: datetime = Field(default_factory=utc_now)


class AgentEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: new_id("evt"))
    seq: int = 0
    run_id: str
    event_type: EventType
    state: AgentState
    timestamp: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)


class RunMetrics(BaseModel):
    steps_executed: int = 0
    tool_calls_total: int = 0
    tool_calls_failed: int = 0
    policy_denials: int = 0
    approvals_requested: int = 0
    approvals_granted: int = 0
    checkpoints_created: int = 0
    rollbacks_executed: int = 0
    replans_triggered: int = 0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    files_modified: int = 0
    lines_changed: int = 0
    wall_time_ms: float = 0.0


class RunRequest(BaseModel):
    run_id: str = Field(default_factory=lambda: new_id("run"))
    task: str
    workspace_path: str
    verify_commands: list[str] = Field(default_factory=list)
    priority: int = Field(default=5, ge=1, le=10)
    auto_approve: bool = False
    resume_from_run_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunRecord(BaseModel):
    run_id: str
    task: str
    workspace_path: str
    state: AgentState = AgentState.INIT
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    final_summary: str = ""
    error: str | None = None
    plan: PlanDAG | None = None
    last_green_checkpoint: CheckpointInfo | None = None
    last_verification: VerificationReport | None = None
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    final_diff: DiffSummary = Field(default_factory=DiffSummary)
