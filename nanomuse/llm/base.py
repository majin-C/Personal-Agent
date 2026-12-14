"""聊天和工具循环所需的最小异步接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from nanomuse.schema import LLMResponse, Message

DeltaCallback = Callable[[str], None]


class BaseLLM(ABC):
    """OpenAI 兼容客户端及 MockLLM 的共同接口。"""

    name: str = "base"

    @abstractmethod
    async def ask(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        on_delta: DeltaCallback | None = None,
        on_reasoning_delta: DeltaCallback | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a conversation and get one assistant turn back.

        ``tools`` are OpenAI-style function schemas
        (``{"type": "function", "function": {...}}``).
        ``on_delta`` receives visible text as it streams. ``on_reasoning_delta``
        receives the model's live reasoning, when the provider exposes it.
        ``max_tokens`` overrides the configured budget for this one call.
        """

    def roomier_max_tokens(self) -> int:
        """A budget for a second try when the first answer was cut off: four times the
        configured one, 16k at least — enough for a reasoning model to think and answer."""
        configured = getattr(getattr(self, "settings", None), "max_tokens", None) or 0
        return max(16384, 4 * int(configured))

    async def ask_complete(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        """``ask``, tried once more with room when the answer was cut off.

        A reasoning model can spend the whole ``max_tokens`` thinking and hand back an
        empty or half-written answer with ``finish_reason == "length"``. The callers
        that want a JSON list (ideas, memory tidy-up) cannot use a fragment, so the
        second try gets ``roomier_max_tokens()``.
        """
        # 延迟导入避免数据模型和模型接口形成循环；电脑操作器也走统一的真实调用采集。
        from nanomuse.tracing import traced_ask

        response: LLMResponse = await traced_ask(self, messages, **kwargs)
        if response.finish_reason == "length":
            kwargs["max_tokens"] = self.roomier_max_tokens()
            response = await traced_ask(self, messages, **kwargs)
        return response

    async def close(self) -> None:  # pragma: no cover - default no-op
        return None


__all__ = ["BaseLLM", "DeltaCallback"]
