"""真实任务的评测记录：保留完整脱敏数据，独立于会截断内容的网页和审计日志。

本模块只记录事实，不执行工具、不决定权限，也不依赖任何评测框架。
上下文变量使电脑操作器等嵌套调用自动关联到当前任务及父工具调用。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nanomuse.llm.budget import budgeted_ask

TRACE_ID = re.compile(r"tr_[0-9a-f]{32}\Z")
_active: ContextVar[TaskTrace | None] = ContextVar("evaluation_trace", default=None)
_parent: ContextVar[str | None] = ContextVar("evaluation_parent", default=None)


def new_trace_id() -> str:
    """任务标识只用于关联记录；不对数据计算哈希。"""
    return "tr_" + uuid.uuid4().hex


def current_trace() -> TaskTrace | None:
    """没有运行中任务时不采集，例如独立的工具单元测试。"""
    return _active.get()


@dataclass
class TaskTrace:
    """一次用户任务的事实快照；span 字段与评测端的公共输入契约一致。"""

    id: str
    query: str
    model: str
    directory: Path
    redact: Callable[[str], str]
    thread_id: str = ""
    spans: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter)

    @contextmanager
    def activate(self) -> Iterator[None]:
        """严格恢复调用者上下文，防止下一次任务继承本次任务的 span。"""
        token = _active.set(self)
        parent = _parent.set(None)
        try:
            yield
        finally:
            _parent.reset(parent)
            _active.reset(token)

    @contextmanager
    def span(
        self, kind: str, name: str, inputs: dict[str, Any], *, call_id: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """包围真实调用；异常和取消也写入耗时与错误，随后原样向上抛出。"""
        record: dict[str, Any] = {
            # 模型可能在不同轮次重复 call_id；采集器自己的 span ID 始终独立唯一。
            "id": "sp_" + uuid.uuid4().hex,
            "kind": kind,
            "name": name,
            "input": inputs,
            "output": {},
            "duration_ms": 0,
            "attributes": {},
        }
        if _parent.get() is not None:
            record["attributes"]["parent_id"] = _parent.get()
        if call_id is not None:
            record["attributes"]["call_id"] = call_id
        self.spans.append(record)
        token = _parent.set(record["id"])
        started = time.perf_counter()
        try:
            yield record
        except asyncio.CancelledError:
            record["attributes"].update(status="cancelled", error="任务被停止")
            raise
        except Exception as exc:
            record["attributes"].update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record["duration_ms"] = (time.perf_counter() - started) * 1000
            _parent.reset(token)

    def finish(self, status: str, response: str, *, error: str = "", **fields: Any) -> None:
        """原子写入最终快照；空回答和零 span 是合法的真实失败记录。"""
        self.metadata.update(
            fields,
            status=status,
            error=error,
            thread_id=self.thread_id,
            completed_at=datetime.now(UTC).isoformat(),
            duration_ms=(time.perf_counter() - self.started) * 1000,
        )
        payload = {
            "id": self.id,
            "query": self.query,
            "response": response,
            "model": self.model,
            "spans": self.spans,
            "metadata": self.metadata,
        }

        # 最终脱敏覆盖提示词、参数、结果、错误等全部字段；不写 SDK 请求头或密钥。
        def sanitize(value: Any) -> Any:
            # 编码前逐字段脱敏，包含引号或反斜杠的密钥也不能因 JSON 转义而漏检。
            if isinstance(value, str):
                return self.redact(value)
            if isinstance(value, list):
                return [sanitize(item) for item in value]
            if isinstance(value, dict):
                return {self.redact(str(key)): sanitize(item) for key, item in value.items()}
            return value

        content = json.dumps(sanitize(payload), ensure_ascii=False, default=str)
        self.directory.mkdir(parents=True, exist_ok=True)
        destination = self.directory / f"{self.id}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(content + "\n", encoding="utf-8")
        temporary.replace(destination)


async def traced_ask(llm: Any, messages: list[Any], **kwargs: Any) -> Any:
    """包围公共模型接口，真实客户端和测试客户端走相同的采集逻辑。

    记录编码前的消息及图片路径，避免把截图 Base64 重复写进 Trace；
    不保存模型内部思考内容，评测证据使用可见回答、动作与真实结果。
    """
    trace = current_trace()
    if trace is None:
        return await budgeted_ask(llm, messages, **kwargs)

    def message_payload(message: Any) -> dict[str, Any]:
        """保留解码后的工具参数，避免嵌套 JSON 转义影响字段级脱敏。"""
        payload: dict[str, Any] = message.model_dump(
            exclude={"reasoning", "tool_calls"}, exclude_none=True
        )
        if message.tool_calls:
            payload["tool_calls"] = [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ]
        return payload

    with trace.span(
        "generation",
        "llm.ask",
        {
            "messages": [message_payload(message) for message in messages],
            "tools": kwargs.get("tools"),
        },
    ) as span:
        response = await budgeted_ask(llm, messages, **kwargs)
        span["output"] = {
            "response": response.content or "",
            "tool_calls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in response.tool_calls
            ],
            "usage": response.usage,
            "finish_reason": response.finish_reason,
            "model": response.model,
        }
        return response
