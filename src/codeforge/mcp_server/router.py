"""Unified MCP Tool Router with strict JSON Schema validation and external MCP bridging."""

from __future__ import annotations

import json
import time
from contextlib import AsyncExitStack
from typing import Any

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from codeforge.config import ExternalMCPServerConfig
from codeforge.exceptions import (
    ApprovalDeniedError,
    PolicyViolationError,
    ToolExecutionError,
    ToolSchemaError,
)
from codeforge.mcp_server.tools import SandboxToolkit
from codeforge.types import ToolCallRequest, ToolCallResult, ToolSpec


class MCPToolRouter:
    """Aggregates builtin sandbox tools and external stdio MCP servers under one governance layer.

    Every tool invocation passes through Draft-2020-12 JSON Schema validation prior to
    policy evaluation and dispatch so schema mistakes are isolated from runtime errors.
    """

    def __init__(self, toolkit: SandboxToolkit) -> None:
        self.toolkit = toolkit
        self._specs: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}
        self._external_sessions: dict[str, ClientSession] = {}
        self._external_tool_map: dict[str, tuple[str, str]] = {}
        self._exit_stack = AsyncExitStack()

        for spec in toolkit.tool_specs():
            self._register_spec(spec)

    def _register_spec(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec
        self._validators[spec.name] = Draft202012Validator(spec.input_schema)

    async def connect_external_servers(self, configs: list[ExternalMCPServerConfig]) -> int:
        """Mount external stdio MCP servers and namespace their tools as `mcp__<server>__<tool>`."""
        mounted_tools = 0
        for cfg in configs:
            params = StdioServerParameters(
                command=cfg.command,
                args=cfg.args,
                env=cfg.env or None,
            )
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(params)
            )
            session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            self._external_sessions[cfg.name] = session

            listed = await session.list_tools()
            for tool in listed.tools:
                namespaced = f"mcp__{cfg.name}__{tool.name}"
                schema = tool.inputSchema or {"type": "object", "properties": {}}
                spec = ToolSpec(
                    name=namespaced,
                    description=f"[MCP:{cfg.name}] {tool.description or tool.name}",
                    input_schema=schema,
                    source=f"external_mcp:{cfg.name}",
                    mutating=True,
                )
                self._register_spec(spec)
                self._external_tool_map[namespaced] = (cfg.name, tool.name)
                mounted_tools += 1
        return mounted_tools

    async def close(self) -> None:
        await self._exit_stack.aclose()
        self._external_sessions.clear()
        self._external_tool_map.clear()

    def list_tools(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        """Render registered tool definitions in OpenAI function-calling schema format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.input_schema,
                },
            }
            for spec in self._specs.values()
        ]

    def validate_arguments(self, tool_name: str, arguments: dict[str, Any]) -> None:
        validator = self._validators.get(tool_name)
        if validator is None:
            raise ToolSchemaError(tool_name, "Tool is not registered in MCPToolRouter.")
        errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            summary = "; ".join(
                f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
                for err in errors[:5]
            )
            raise ToolSchemaError(tool_name, summary)

    async def dispatch(self, call: ToolCallRequest) -> ToolCallResult:
        """Validate schema, enforce policy/approval, execute, and classify any error."""
        started = time.perf_counter()
        try:
            self.validate_arguments(call.name, call.arguments)

            if call.name in self._external_tool_map:
                server_name, remote_name = self._external_tool_map[call.name]
                ev = self.toolkit.policy.evaluate_external_mcp(server_name, remote_name)
                await self.toolkit._enforce_policy(ev, context={"arguments": call.arguments})
                session = self._external_sessions[server_name]
                mcp_result = await session.call_tool(remote_name, call.arguments)
                chunks = [
                    getattr(item, "text", json.dumps(item.model_dump(), ensure_ascii=False))
                    for item in mcp_result.content
                ]
                output = "\n".join(chunks)
                ok = not getattr(mcp_result, "isError", False)
                return ToolCallResult(
                    call_id=call.call_id,
                    name=call.name,
                    ok=ok,
                    output=output,
                    error_category=None if ok else "external_mcp_error",
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                )

            output = await self.toolkit.execute(call.name, call.arguments)
            return ToolCallResult(
                call_id=call.call_id,
                name=call.name,
                ok=True,
                output=output,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )
        except ToolSchemaError as exc:
            return self._error_result(call, "schema_validation_error", str(exc), started)
        except PolicyViolationError as exc:
            return self._error_result(
                call,
                "policy_denied",
                str(exc),
                started,
                metadata={"rule_id": exc.rule_id, "risk_score": exc.risk_score},
            )
        except ApprovalDeniedError as exc:
            return self._error_result(
                call,
                "approval_denied",
                str(exc),
                started,
                metadata={"request_id": exc.request_id},
            )
        except ToolExecutionError as exc:
            return self._error_result(call, "tool_execution_error", str(exc), started)
        except Exception as exc:
            return self._error_result(call, "unexpected_error", f"{type(exc).__name__}: {exc}", started)

    @staticmethod
    def _error_result(
        call: ToolCallRequest,
        category: str,
        message: str,
        started: float,
        metadata: dict[str, Any] | None = None,
    ) -> ToolCallResult:
        return ToolCallResult(
            call_id=call.call_id,
            name=call.name,
            ok=False,
            output=json.dumps({"error": category, "message": message}, ensure_ascii=False),
            error_category=category,
            duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            metadata=metadata or {},
        )
