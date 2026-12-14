"""共享任务预算：先预留、再结算，覆盖重试和嵌套调用，不依赖精确 tokenizer。"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from nanomuse.config import TaskBudgetSettings


class BudgetExceeded(RuntimeError):
    """额度耗尽时向任务边界传播；不得被当成普通工具错误后继续重试。"""

    def __init__(self, reason: str):
        self.reason = reason
        names = {"time": "运行时间", "tokens": "token 用量", "cost": "预计费用"}
        super().__init__(f"本轮已达到{names[reason]}上限，任务已停止，未继续执行后续操作。")


def estimate_tokens(payload: Any) -> int:
    """估算文本和图片输入；不把图片 Base64 长度当作文本 token。"""
    images = 0

    def clean(value: Any) -> Any:
        nonlocal images
        if isinstance(value, dict):
            if value.get("type") == "image_url":
                images += 1
                return {"type": "image_url"}
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    text = json.dumps(clean(payload), ensure_ascii=False, default=str)
    # 这是有明确标注的近似值；中文额外计数，避免只按 UTF-8/4 明显低估。
    cjk = sum("\u3400" <= char <= "\u9fff" for char in text)
    return math.ceil(len(text.encode("utf-8")) / 4 + cjk * 0.75) + images * 4096


@dataclass
class Reservation:
    input_tokens: int
    output_tokens: int


@dataclass
class TaskBudget:
    settings: TaskBudgetSettings
    started: float = field(default_factory=time.monotonic)
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    estimated_calls: int = 0
    stop_reason: str = ""

    @property
    def cost_usd(self) -> float:
        """只计算配置费率下的模型请求估值，不声称是服务商实际账单。"""
        s = self.settings
        return (
            self.input_tokens * s.input_usd_per_million
            + self.output_tokens * s.output_usd_per_million
        ) / 1_000_000

    def stop(self, reason: str) -> None:
        self.stop_reason = self.stop_reason or reason
        raise BudgetExceeded(self.stop_reason)

    def check(self) -> None:
        """每次模型尝试和每个工具开始前检查，不在已返回的纯文本答案后强行丢弃答案。"""
        s = self.settings
        if self.stop_reason:
            raise BudgetExceeded(self.stop_reason)
        if s.max_seconds and time.monotonic() - self.started >= s.max_seconds:
            self.stop("time")
        if s.max_total_tokens and self.input_tokens + self.output_tokens >= s.max_total_tokens:
            self.stop("tokens")
        if s.max_cost_usd and self.cost_usd >= s.max_cost_usd:
            self.stop("cost")

    def reserve(self, payload: Any, max_tokens: int) -> Reservation:
        """每个网络尝试单独预留；失败、取消或缺失 usage 时保留整份预留以免漏记。"""
        self.check()
        incoming = estimate_tokens(payload)
        allowed = max_tokens
        s = self.settings
        if s.max_total_tokens:
            allowed = min(
                allowed, s.max_total_tokens - self.input_tokens - self.output_tokens - incoming
            )
            if allowed < 1:
                self.stop("tokens")
        if s.max_cost_usd:
            remaining = (
                s.max_cost_usd - self.cost_usd - incoming * s.input_usd_per_million / 1_000_000
            )
            allowed = min(allowed, math.floor(remaining * 1_000_000 / s.output_usd_per_million))
            if allowed < 1:
                self.stop("cost")
        ticket = Reservation(incoming, allowed)
        self.input_tokens += incoming
        self.output_tokens += allowed
        self.calls += 1
        self.estimated_calls += 1
        return ticket

    def settle(self, ticket: Reservation, usage: dict[str, Any]) -> None:
        """只有服务商给出完整、有效的标准 usage 才用实测值替换估算。"""
        incoming, outgoing = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if (
            not isinstance(incoming, int)
            or isinstance(incoming, bool)
            or incoming < 0
            or not isinstance(outgoing, int)
            or isinstance(outgoing, bool)
            or outgoing < 0
        ):
            return
        self.input_tokens += incoming - ticket.input_tokens
        self.output_tokens += outgoing - ticket.output_tokens
        self.estimated_calls -= 1

    def snapshot(self) -> dict[str, Any]:
        """审计与评测复用同一份计数，明确区分估算和服务商实测。"""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
            "estimated_cost_usd": round(self.cost_usd, 8),
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "calls": self.calls,
            "estimated_calls": self.estimated_calls,
            "stop_reason": self.stop_reason,
            "limits": self.settings.model_dump(),
        }


_active: ContextVar[TaskBudget | None] = ContextVar("task_budget", default=None)


def current_budget() -> TaskBudget | None:
    return _active.get()


def check_budget() -> None:
    budget = current_budget()
    if budget is not None:
        budget.check()


@asynccontextmanager
async def task_budget(settings: TaskBudgetSettings) -> AsyncIterator[TaskBudget]:
    """子操作器继承父预算；只有所有者安装整项任务的协作取消计时器。"""
    parent = current_budget()
    if parent is not None:
        parent.check()
        yield parent
        return
    budget = TaskBudget(settings)
    token = _active.set(budget)
    timer = asyncio.timeout(settings.max_seconds or None)
    try:
        async with timer:
            yield budget
    except TimeoutError:
        # 工具自己的 TimeoutError 不应被误报成整项任务预算耗尽。
        if timer.expired():
            budget.stop("time")
        raise
    finally:
        _active.reset(token)


async def budgeted_ask(llm: Any, messages: list[Any], **kwargs: Any) -> Any:
    """真实客户端在网络重试层逐次计费；Mock/其他公共客户端在此统一预留。"""
    budget = current_budget()
    if budget is None or getattr(llm, "manages_budget", False):
        return await llm.ask(messages, **kwargs)
    configured = getattr(getattr(llm, "settings", None), "max_tokens", 4096)
    ticket = budget.reserve(
        {"messages": [message.to_openai() for message in messages], "tools": kwargs.get("tools")},
        kwargs.get("max_tokens") or configured,
    )
    response = await llm.ask(messages, **{**kwargs, "max_tokens": ticket.output_tokens})
    budget.settle(ticket, response.usage)
    return response
