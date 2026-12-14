"""Memory tools: remember / recall / forget."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from nanomuse.memory import MemoryStore
from nanomuse.schema import RiskLevel, ToolResult
from nanomuse.tools.base import BaseTool, CallAssessment, int_arg


def _short(value: Any, limit: int = 80) -> str:
    text = str(value or "").strip().replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Remember(BaseTool):
    name: str = "remember"
    description: str = (
        "Save a durable fact about the user or their preferences for future sessions "
        "(e.g. 'prefers window seats', 'partner is vegetarian', 'works at Acme, timezone UTC+8'). "
        "Keep it short and factual. When a fact has changed (they moved, changed jobs), pass "
        "`replaces` with the id of the memory it supersedes instead of adding a second one. "
        "Never store passwords or payment details here."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "category": {
                "type": "string",
                "description": "profile | preference | contact | project | routine | other",
            },
            "replaces": {
                "type": "string",
                "description": "id (m_xxxxxxxx) of an existing memory this one updates",
            },
        },
        "required": ["content"],
    }
    risk: RiskLevel = RiskLevel.SAFE
    store: MemoryStore
    # 确认通道由组合根注入，内部仍调用原生ask_user并经过Sentinel；缺失时禁止写入。
    ask_confirmation: Callable[[str], Awaitable[ToolResult]] | None = None

    def assess(self, args: dict[str, Any]) -> CallAssessment:
        a = super().assess(args)
        # what is remembered stays and shapes every later turn: a change, not a read
        a.risk = RiskLevel.MODERATE
        verb = "update memory" if args.get("replaces") else "remember"
        a.summary = f"{verb}: {_short(args.get('content'))}"
        return a

    async def execute(
        self, content: str = "", category: str = "general", replaces: str = "", **_: Any
    ) -> ToolResult:
        """先冻结完整写入草稿，得到用户对这份草稿的明确同意后才操作SQLite。"""
        if not all(isinstance(value, str) for value in (content, category, replaces)):
            return ToolResult.fail("content、category和replaces必须是字符串，未写入。")
        content = content.strip()
        if not content:
            return ToolResult.fail("memory content is empty")
        if self.ask_confirmation is None:
            return ToolResult.fail("长期记忆确认通道不可用，未写入任何内容。")
        # 自动去重改写也属于更新：确认之前确定受影响的旧行，并完整展示旧、新正文。
        old = self.store.get(replaces) if replaces else None
        if replaces and old is None:
            return ToolResult.fail(f"no memory with id {replaces}")
        if old is None:
            twins = self.store.similar(content, threshold=0.8, limit=1)
            if twins:
                old = twins[0][1]
        if old is not None and old.content.strip() == content:
            return ToolResult(
                output=f"Remembered {old.id}: {old.content}. (already stored)",
                metadata={"memory_items": [{"id": old.id, "content": old.content}]},
            )
        previous = old.content if old is not None else None
        question = "是否同意将以下完整内容保存到长期记忆库？\n\n"
        if old is not None:
            question += f"将替换的旧记忆：\n{old.content}\n\n"
        question += (
            f"待保存的完整记忆：\n{content}\n\n"
            "请回复“同意保存”，或拒绝、提出修改意见。修改后会再次展示并询问。"
        )
        decision = await self.ask_confirmation(question)
        if not decision.ok:
            return decision
        answer = decision.metadata.get("user_answer")
        # 仅接受实际UI回答中的完整肯定词；“同意，但改成...”不等于批准原草稿。
        agreed = {
            "同意保存",
            "同意",
            "确认保存",
            "确认写入",
            "同意写入",
            "确认",
            "可以保存",
            "可以",
            "好",
            "好的",
            "yes",
            "approve",
            "save",
            "ok",
        }
        normalized = str(answer or "").strip().strip("。.!！").casefold()
        if normalized not in agreed:
            return ToolResult(
                output=(
                    f"尚未获得对这份草稿的明确同意，未写入。用户回复：{answer or '未回答'}。"
                    "若用户提出修改，请据此生成新草稿再次调用remember并等待再次确认；"
                    "若用户拒绝或暂不回答，不要反复询问。"
                ),
                metadata={"memory_confirmation": "not_confirmed", "user_answer": answer},
            )
        # 等待时用户可能在记忆面板编辑旧记录；此时旧批准不能授权覆盖新版本。
        if old is not None:
            current = self.store.get(old.id)
            if current is None or current.content != previous:
                return ToolResult.fail("待替换记忆已改变，未写入；请重新展示新旧正文并确认。")
        try:
            if old is not None:
                change = self.store.replace(
                    [old.id], content, category=category or old.category, action="rewrite"
                )
                if change is None or change.after is None:
                    return ToolResult.fail("memory content is empty")
                return ToolResult(
                    output=f"Updated {old.id} → {change.after.id}: {change.after.content}",
                    metadata={
                        "memory_items": [{"id": change.after.id, "content": change.after.content}],
                        "forgotten_memory_ids": [old.id],
                        "memory_confirmation": "approved",
                    },
                )
            item = self.store.add(content, category=category or "general")
        except ValueError as exc:
            return ToolResult.fail(str(exc))
        note = ""
        similar = [
            (s, m)
            for s, m in self.store.similar(content, threshold=0.4, limit=2)
            if m.id != item.id
        ]
        if similar:
            note = (
                " Similar memories: "
                + "; ".join(f"[{m.id}] {m.content}" for _, m in similar)
                + "; if this replaces one of them, call remember again with replaces=<id>."
            )
        return ToolResult(
            output=f"Remembered {item.id}: {item.content}.{note}",
            metadata={
                "memory_items": [{"id": item.id, "content": item.content}],
                "memory_confirmation": "approved",
            },
        )


class Recall(BaseTool):
    name: str = "recall"
    description: str = "Search long-term memory for facts about the user relevant to `query`."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    }
    risk: RiskLevel = RiskLevel.SAFE
    reads_private_data: bool = True
    store: MemoryStore

    def assess(self, args: dict[str, Any]) -> CallAssessment:
        a = super().assess(args)
        a.summary = f"recall: {_short(args.get('query'))}"
        return a

    async def execute(self, query: str = "", limit: int = 10, **_: Any) -> ToolResult:
        items = self.store.search(query, limit=int_arg(limit, 10, 1, 50))
        if not items:
            return ToolResult(output="No matching memories.")
        return ToolResult(
            output="\n".join(i.render() for i in items),
            metadata={"memory_items": [{"id": i.id, "content": i.content} for i in items]},
        )


class Forget(BaseTool):
    name: str = "forget"
    description: str = (
        "Delete memories. Provide `memory_id` (e.g. m_1a2b3c4d) to delete one, or `query` to delete "
        "every memory containing that text. Use when the user asks you to forget something."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {"memory_id": {"type": "string"}, "query": {"type": "string"}},
    }
    risk: RiskLevel = RiskLevel.MODERATE
    store: MemoryStore

    def assess(self, args: dict[str, Any]) -> CallAssessment:
        a = super().assess(args)
        target = args.get("memory_id") or args.get("query") or "?"
        a.summary = f"forget: {_short(target)}"
        return a

    async def execute(
        self, memory_id: str | None = None, query: str | None = None, **_: Any
    ) -> ToolResult:
        # Name what was forgotten: the result is what the person sees in the chat,
        # and the deletion is in the memory changes, where it can be undone.
        if memory_id:
            item = self.store.get(memory_id)
            if item is None:
                return ToolResult(output=f"No memory with id {memory_id}.")
            self.store.forget(memory_id)
            return ToolResult(
                output=(
                    f"Forgot {item.id}: {item.content}. "
                    "The deletion is in the memory changes and can be undone."
                ),
                metadata={"forgotten_memory_ids": [item.id]},
            )
        if query:
            items = self.store.matching(query)
            if not items:
                return ToolResult(output=f"No memories matched '{query}'.")
            self.store.forget_matching(query)
            lines = "\n".join(i.render() for i in items)
            return ToolResult(
                output=(
                    f"Forgot {len(items)} memor{'y' if len(items) == 1 else 'ies'} "
                    f"matching '{query}':\n{lines}\n"
                    "The deletion is in the memory changes and can be undone."
                ),
                metadata={"forgotten_memory_ids": [item.id for item in items]},
            )
        return ToolResult.fail("provide memory_id or query")


__all__ = ["Forget", "Recall", "Remember"]
