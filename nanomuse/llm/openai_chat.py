"""通过 OpenAI Chat Completions 协议调用用户配置的模型和接入地址。"""

from __future__ import annotations

import json
from typing import Any

import openai
from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from nanomuse.config import LLMSettings
from nanomuse.llm.base import BaseLLM, DeltaCallback
from nanomuse.llm.budget import current_budget
from nanomuse.llm.vision import content_parts
from nanomuse.logger import logger
from nanomuse.schema import Function, LLMResponse, Message, ToolCall, new_id


class EmptyCompletion(RuntimeError):
    """A 200 with no `choices`: the endpoint had nothing to say (a filter, an overload).
    The ``code`` lets the server word it as a provider failure, not a crash."""

    code = "upstream_empty"


class PartialStreamError(RuntimeError):
    """A stream failed after visible text reached the UI, so replaying would duplicate it."""


_RETRYABLE = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
    EmptyCompletion,
)


class OpenAIChatLLM(BaseLLM):
    name = "openai-compatible"
    # 在网络重试层逐次预留，避免重试绕开预算或被 tracing 重复计数。
    manages_budget = True

    def __init__(self, settings: LLMSettings):
        self.settings = settings
        # SDK 负责标准协议；重试放在本类中，覆盖流式读取阶段的网络错误。
        # 未填写地址时不创建 SDK 客户端，避免 SDK 从环境变量选取其他接入点。
        # 地址已填写但密钥为空时仍可打开设置页；ask 会在网络请求前验证完整性。
        self.client = (
            AsyncOpenAI(
                api_key=settings.api_key or "EMPTY",
                base_url=settings.base_url,
                timeout=settings.timeout,
                max_retries=0,
            )
            if settings.base_url
            else None
        )

    # ------------------------------------------------------------------ public
    async def ask(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        on_delta: DeltaCallback | None = None,
        on_reasoning_delta: DeltaCallback | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not self.settings.model or not self.settings.base_url or not self.settings.api_key:
            raise ValueError("请先在模型设置中填写模型名称、API 地址和 API 密钥")
        params: dict[str, Any] = {
            "model": self.settings.model,
            "messages": self._wire_messages(messages),
            "temperature": self.settings.temperature,
            "max_tokens": max_tokens or self.settings.max_tokens,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
        # 仅在调试日志启用时统计请求大小，方便定位 Base64 图片造成的过大请求。
        logger.opt(lazy=True).debug(
            "chat request: {} bytes, {} messages, {} with images",
            lambda: len(json.dumps(params, ensure_ascii=False, default=str)),
            lambda: len(params["messages"]),
            lambda: sum(1 for m in params["messages"] if isinstance(m.get("content"), list)),
        )
        # 400 直接报告给用户，不去掉图片重发，也不改用提示词工具调用。
        return await self._send(params, on_delta, on_reasoning_delta)

    def _wire_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        """原生工具和图片直接编码；思考内容随 assistant 历史回传。"""
        out = []
        for message in messages:
            wire = message.to_openai()
            if message.images:
                wire["content"] = content_parts(message)
            out.append(wire)
        return out

    async def _send(
        self,
        params: dict[str, Any],
        on_delta: DeltaCallback | None,
        on_reasoning_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        async for attempt in AsyncRetrying(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(max(1, self.settings.max_retries + 1)),
            wait=wait_exponential(multiplier=2, min=2, max=60),
            reraise=True,
        ):
            with attempt:
                budget = current_budget()
                attempt_params = dict(params)
                ticket = None
                if budget is not None:
                    ticket = budget.reserve(params, params["max_tokens"])
                    attempt_params["max_tokens"] = ticket.output_tokens
                if attempt.retry_state.attempt_number > 1:
                    logger.warning(
                        "LLM retry {}/{}",
                        attempt.retry_state.attempt_number - 1,
                        self.settings.max_retries,
                    )
                if self.settings.stream:
                    response = await self._ask_stream(attempt_params, on_delta, on_reasoning_delta)
                else:
                    response = await self._ask_once(attempt_params)
                if budget is not None and ticket is not None:
                    budget.settle(ticket, response.usage)
                return response
        raise RuntimeError("unreachable")  # pragma: no cover

    async def close(self) -> None:
        # 首次启动尚无接入地址时没有客户端，也无需关闭任何网络连接。
        if self.client is not None:
            await self.client.close()

    # ------------------------------------------------------------------ internals
    async def _ask_once(self, params: dict[str, Any]) -> LLMResponse:
        # ask 已校验接入配置；未配置状态不允许走到发送分支。
        assert self.client is not None
        completion = await self.client.chat.completions.create(**params, stream=False)
        if not completion.choices:
            # some gateways answer a content filter or an overload with a 200 and no choices
            raise EmptyCompletion("the endpoint answered with no choices")
        choice = completion.choices[0]
        msg = choice.message
        # Qwen 原生返回 reasoning_content，不解析正文里的 <think> 标签。
        content = msg.content
        reasoning = getattr(msg, "reasoning_content", None)
        tool_calls = [
            ToolCall(
                id=tc.id or new_id(),
                function=Function(name=tc.function.name, arguments=tc.function.arguments or "{}"),
            )
            for tc in (msg.tool_calls or [])
            if getattr(tc, "function", None) is not None
        ]
        usage = completion.usage.model_dump(exclude_none=True) if completion.usage else {}
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            usage=usage,
            model=completion.model,
        )

    async def _ask_stream(
        self,
        params: dict[str, Any],
        on_delta: DeltaCallback | None,
        on_reasoning_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        # 流式与非流式使用同一个已验证的接入点，不在缺少地址时选择 SDK 默认服务。
        assert self.client is not None
        stream = await self.client.chat.completions.create(
            **params, stream=True, stream_options={"include_usage": True}
        )
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        model: str | None = None

        try:
            async for chunk in stream:
                if chunk.usage:
                    usage = chunk.usage.model_dump(exclude_none=True)
                model = model or getattr(chunk, "model", None)
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                if delta is None:
                    continue
                rc = getattr(delta, "reasoning_content", None)
                if rc:
                    reasoning_parts.append(rc)
                    if on_reasoning_delta:
                        on_reasoning_delta(rc)
                if delta.content:
                    content_parts.append(delta.content)
                    if on_delta:
                        on_delta(delta.content)
                for tc in delta.tool_calls or []:
                    idx = tc.index if tc.index is not None else 0
                    acc = tool_acc.setdefault(idx, {"id": None, "name": "", "arguments": ""})
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function is not None:
                        if tc.function.name:
                            acc["name"] += tc.function.name
                        if tc.function.arguments:
                            acc["arguments"] += tc.function.arguments
        except Exception as exc:
            # what the person already saw is not shown twice: text, or the thinking
            # streamed live (the reasoning callback is set only while it is displayed)
            if content_parts or (reasoning_parts and on_reasoning_delta is not None):
                raise PartialStreamError(
                    "the model stream failed after visible text was shown; it was not retried"
                ) from exc
            raise

        finally:
            # 完成、异常和取消任务都释放 HTTP 流，停止不会留下后台连接。
            await stream.close()

        tool_calls = [
            ToolCall(
                id=acc["id"] or new_id(),
                function=Function(name=acc["name"], arguments=acc["arguments"] or "{}"),
            )
            for _, acc in sorted(tool_acc.items())
            if acc["name"]
        ]
        if not content_parts and not reasoning_parts and not tool_calls and finish_reason is None:
            raise EmptyCompletion("the endpoint returned an empty stream")
        content = "".join(content_parts).strip() or None
        reasoning = "".join(reasoning_parts).strip() or None
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            reasoning=reasoning,
            finish_reason=finish_reason,
            usage=usage,
            model=model,
        )


__all__ = ["OpenAIChatLLM", "PartialStreamError"]
