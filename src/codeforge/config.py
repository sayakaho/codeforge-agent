"""Validated YAML configuration schema and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from codeforge.exceptions import ConfigError


class RuntimeConfig(BaseModel):
    data_dir: str = ".codeforge_data"
    max_concurrent_runs: int = Field(default=4, ge=1, le=64)
    event_buffer_size: int = Field(default=256, ge=16, le=4096)


class LLMConfig(BaseModel):
    provider: Literal["openai_compatible", "scripted_mock"] = "openai_compatible"
    model: str = "gpt-4.1"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=64, le=32768)
    timeout_seconds: float = Field(default=90.0, gt=1.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    input_cost_per_1m_usd: float = Field(default=2.0, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=8.0, ge=0.0)


class SandboxConfig(BaseModel):
    backend: Literal["docker", "local_mock"] = "docker"
    image: str = "codeforge-sandbox:latest"
    network_mode: Literal["none", "bridge"] = "none"
    read_only_rootfs: bool = True
    drop_all_caps: bool = True
    no_new_privileges: bool = True
    seccomp_profile: str | None = "configs/seccomp_sandbox.json"
    cpu_cores: float = Field(default=1.5, gt=0.1, le=32.0)
    memory_mb: int = Field(default=1024, ge=128, le=65536)
    pids_limit: int = Field(default=128, ge=16, le=4096)
    tmpfs_size_mb: int = Field(default=256, ge=32, le=8192)
    default_exec_timeout_seconds: int = Field(default=45, ge=1, le=600)
    max_output_bytes: int = Field(default=65536, ge=1024, le=2_097_152)
    warm_pool_size: int = Field(default=2, ge=0, le=32)
    workspace_mount_path: str = "/workspace"


class PolicyConfig(BaseModel):
    policy_file: str = "configs/policy_strict.yaml"
    approval_mode: Literal["interactive", "auto_approve", "auto_deny_on_timeout"] = (
        "auto_deny_on_timeout"
    )
    approval_timeout_seconds: float = Field(default=300.0, gt=0.5)


class AgentConfig(BaseModel):
    max_steps: int = Field(default=24, ge=1, le=200)
    max_replans: int = Field(default=2, ge=0, le=10)
    max_cost_usd: float = Field(default=2.5, gt=0.0)
    max_total_tokens: int = Field(default=180_000, ge=1000)
    max_files_modified: int = Field(default=20, ge=1, le=500)
    max_lines_changed: int = Field(default=800, ge=10, le=20000)
    stuck_repeat_threshold: int = Field(default=3, ge=2, le=10)
    auto_rollback_on_regression: bool = True
    repo_map_max_tokens: int = Field(default=2400, ge=256, le=16384)


class ExternalMCPServerConfig(BaseModel):
    name: str
    transport: Literal["stdio"] = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class MCPConfig(BaseModel):
    external_servers: list[ExternalMCPServerConfig] = Field(default_factory=list)


class CodeForgeConfig(BaseModel):
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)


def load_config(config_path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> CodeForgeConfig:
    """Load and validate YAML config with optional programmatic overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ConfigError(f"Config root must be a mapping in {path}")
            raw = loaded

    if overrides:
        raw = _deep_merge(raw, overrides)

    try:
        return CodeForgeConfig.model_validate(raw)
    except Exception as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
