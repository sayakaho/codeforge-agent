"""Async OpenAI-compatible LLM client with retry, cost metering, and deterministic mock."""

from __future__ import annotations

import asyncio
import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError

from codeforge.config import LLMConfig
from codeforge.exceptions import LLMClientError
from codeforge.types import LLMMessage, LLMResponse, TokenUsage, ToolCallRequest, new_id


class LLMClient(ABC):
    """Unified chat-completion + function-calling contract."""

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format_json: bool = False,
    ) -> LLMResponse:
        """Issue one completion request and return parsed content, tool calls, and token usage."""


class OpenAICompatibleLLMClient(LLMClient):
    """Production async client targeting OpenAI, vLLM, or OpenAI-compatible gateways."""

    def __init__(self, config: LLMConfig, api_key: str | None = None) -> None:
        self.config = config
        resolved_key = api_key or os.environ.get(config.api_key_env, "")
        if not resolved_key:
            # Allow local vLLM servers that do not enforce keys via placeholder token.
            if "localhost" in config.base_url or "127.0.0.1" in config.base_url:
                resolved_key = "local-vllm-placeholder"
            else:
                raise LLMClientError(
                    f"Missing API key in environment variable '{config.api_key_env}'."
                )

        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format_json: bool = False,
    ) -> LLMResponse:
        payload_messages = [self._serialize_message(m) for m in messages]
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": payload_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format_json:
            kwargs["response_format"] = {"type": "json_object"}

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - started) * 1000.0
                return self._parse_response(resp, latency_ms)
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                if attempt >= self.config.max_retries:
                    break
                await asyncio.sleep(min(2.0**attempt, 10.0))
            except Exception as exc:
                raise LLMClientError(f"LLM API error: {exc}") from exc

        raise LLMClientError(f"LLM API failed after {self.config.max_retries + 1} attempts: {last_err}")

    def _parse_response(self, resp: Any, latency_ms: float) -> LLMResponse:
        choice = resp.choices[0]
        msg = choice.message
        parsed_calls: list[ToolCallRequest] = []

        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {"_raw": args}
            except json.JSONDecodeError:
                args = {"_malformed_json": raw_args}
            parsed_calls.append(
                ToolCallRequest(
                    call_id=tc.id or new_id("call"),
                    name=tc.function.name,
                    arguments=args,
                )
            )

        usage_obj = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        details = getattr(usage_obj, "prompt_tokens_details", None)
        cached_tokens = int(getattr(details, "cached_tokens", 0) or 0) if details else 0

        cost_usd = (
            (prompt_tokens / 1_000_000.0) * self.config.input_cost_per_1m_usd
            + (completion_tokens / 1_000_000.0) * self.config.output_cost_per_1m_usd
        )
        return LLMResponse(
            content=msg.content or "",
            tool_calls=parsed_calls,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
                cost_usd=cost_usd,
            ),
            model=getattr(resp, "model", self.config.model),
            latency_ms=round(latency_ms, 2),
            finish_reason=choice.finish_reason or "stop",
        )

    @staticmethod
    def _serialize_message(msg: LLMMessage) -> dict[str, Any]:
        if msg.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or "",
                "content": msg.content,
            }
        data: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            data["tool_calls"] = [
                {
                    "id": tc.call_id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in msg.tool_calls
            ]
        return data


class ScriptedMockLLMClient(LLMClient):
    """Deterministic sequence-driven LLM stub for offline testing and benchmarks."""

    def __init__(self, responses: Sequence[LLMResponse]) -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.received_messages: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format_json: bool = False,
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        if self._cursor >= len(self._responses):
            return LLMResponse(
                content="Task completed.",
                usage=TokenUsage(prompt_tokens=120, completion_tokens=20, cost_usd=0.0004),
                model="scripted-mock",
                latency_ms=1.0,
            )
        resp = self._responses[self._cursor]
        self._cursor += 1
        return resp
