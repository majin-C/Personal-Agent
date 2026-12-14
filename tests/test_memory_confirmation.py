"""长期记忆确认与最终来源披露的离线端到端验证，不调用真实模型。"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from nanomuse.app import NanoMuseApp
from nanomuse.config import Settings
from nanomuse.llm import MockLLM
from nanomuse.schema import Function, LLMResponse, ToolCall
from nanomuse.tools import Remember
from nanomuse.ui import HeadlessUI


def call(name: str, **arguments: Any) -> ToolCall:
    """模拟模型真实工具参数，保证测试经过原生工具分发和Sentinel。"""
    return ToolCall(function=Function(name=name, arguments=json.dumps(arguments)))


class AnswersUI(HeadlessUI):
    """逐次回答现有ask_user，同时记录确认发生前的数据库条数。"""

    def __init__(self, answers: list[str]):
        super().__init__()
        self.answers = list(answers)
        self.counts: list[int] = []
        self.app: NanoMuseApp | None = None

    async def ask_user(self, question: str) -> str:
        self.events.append(("ask_user", question))
        assert self.app is not None and self.app.memory is not None
        self.counts.append(self.app.memory.count())
        return self.answers.pop(0) if self.answers else ""


def app_for(settings: Settings, script: list[LLMResponse], answers: list[str]):
    """隔离UI与本地数据，避免测试读取个人技能或接触实际外部工具。"""
    settings.skills.enabled = False
    settings.browser.enabled = False
    settings.hands.enabled = False
    ui = AnswersUI(answers)
    app = NanoMuseApp(settings, ui, llm=MockLLM(script))
    ui.app = app
    return app, ui


async def test_new_memory_waits_for_explicit_user_consent(settings: Settings):
    draft = "用户喜欢靠窗座位。"
    app, ui = app_for(
        settings,
        [
            LLMResponse(tool_calls=[call("remember", content=draft)]),
            LLMResponse(content="已按确认内容保存。"),
        ],
        ["同意保存"],
    )
    try:
        await app.agent.run("以后出行我喜欢坐靠窗的位置。")
        assert ui.counts == [0]
        assert any(kind == "ask_user" and draft in text for kind, text in ui.events)
        assert app.memory is not None and [m.content for m in app.memory.all()] == [draft]
    finally:
        await app.close()


@pytest.mark.parametrize("answer", ["不保存", "", "稍后再说", "同意，但改成靠过道"])
async def test_denial_no_reply_or_edits_never_write_original(settings: Settings, answer: str):
    app, ui = app_for(
        settings,
        [
            LLMResponse(tool_calls=[call("remember", content="用户喜欢靠窗座位。")]),
            LLMResponse(content="暂未写入。"),
        ],
        [answer],
    )
    try:
        await app.agent.run("我有时喜欢靠窗。")
        assert ui.counts == [0]
        assert app.memory is not None and app.memory.count() == 0
    finally:
        await app.close()


async def test_revised_memory_is_shown_again_before_it_is_saved(settings: Settings):
    original, revised = "呼吸练习已对用户有效。", "用户希望获得缓解焦虑的方法建议。"
    app, ui = app_for(
        settings,
        [
            LLMResponse(tool_calls=[call("remember", content=original)]),
            LLMResponse(tool_calls=[call("remember", content=revised)]),
            LLMResponse(content="已保存修改后的内容。"),
        ],
        ["改成用户希望获得缓解焦虑的方法建议", "同意保存"],
    )
    try:
        await app.agent.run("我开会前心慌，有什么办法吗？")
        assert ui.counts == [0, 0]
        questions = [text for kind, text in ui.events if kind == "ask_user"]
        assert original in questions[0] and revised in questions[1]
        assert app.memory is not None and [m.content for m in app.memory.all()] == [revised]
    finally:
        await app.close()


async def test_replace_requires_confirmation_of_old_and_new_text(settings: Settings):
    app, ui = app_for(settings, [], ["不保存"])
    try:
        assert app.memory is not None
        old = app.memory.add("用户喜欢靠窗座位。")
        app.llm.script = [
            LLMResponse(
                tool_calls=[call("remember", content="用户喜欢靠过道座位。", replaces=old.id)]
            ),
            LLMResponse(tool_calls=[call("terminate", summary="没有更新记忆。", memory_ids=[])]),
        ]
        await app.agent.run("现在更喜欢靠过道。")
        assert app.memory.get(old.id) is not None
        questions = [text for kind, text in ui.events if kind == "ask_user"]
        assert len(questions) == 1
        assert "用户喜欢靠窗座位。" in questions[0] and "用户喜欢靠过道座位。" in questions[0]
    finally:
        await app.close()


async def test_remember_without_confirmation_channel_fails_closed(settings: Settings):
    from nanomuse.memory import MemoryStore

    store = MemoryStore(settings.memory_db)
    try:
        result = await Remember(store=store).execute(content="用户喜欢咖啡。")
        assert not result.ok and store.count() == 0
    finally:
        store.close()


async def test_only_declared_used_memory_is_disclosed_in_full(settings: Settings):
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        used = app.memory.add("用户是素食主义者，旅行时避免含肉和鱼的餐食。")
        unused = app.memory.add("用户喜欢靠窗座位。")
        app.llm.script = [
            LLMResponse(
                tool_calls=[call("terminate", summary="建议选择素食餐厅。", memory_ids=[used.id])]
            )
        ]
        final = await app.agent.run("给我推荐旅行时的午餐选择。")
        assert used.content in final and used.id not in final
        assert unused.content not in final and unused.id not in final
        trace = json.loads(
            (settings.data_dir / "evaluation-traces" / f"{app.agent.last_trace_id}.json").read_text(
                "utf-8"
            )
        )
        assert trace["metadata"]["used_memory_ids"] == [used.id]
    finally:
        await app.close()


async def test_retrieved_but_unused_memories_are_not_disclosed(settings: Settings):
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户喜欢靠窗座位。")
        app.llm.script = [
            LLMResponse(tool_calls=[call("terminate", summary="2加3等于5。", memory_ids=[])])
        ]
        assert await app.agent.run("2加3等于多少？") == "2加3等于5。"
        assert item.content not in app.agent.messages[-1].content
    finally:
        await app.close()


async def test_unknown_memory_reference_is_rejected_then_corrected(settings: Settings):
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户喜欢素食。")
        app.llm.script = [
            LLMResponse(
                tool_calls=[call("terminate", summary="错误引用。", memory_ids=["m_invented"])]
            ),
            LLMResponse(tool_calls=[call("terminate", summary="推荐素食。", memory_ids=[item.id])]),
        ]
        final = await app.agent.run("吃什么？")
        assert "推荐素食" in final and item.content in final and "m_invented" not in final
        assert len(app.llm.calls) == 2
    finally:
        await app.close()


async def test_memory_use_from_explicit_recall_is_disclosed(settings: Settings):
    settings.memory.max_inject = 0
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户的伴侣是素食主义者。")
        app.llm.script = [
            LLMResponse(tool_calls=[call("recall", query="伴侣")]),
            LLMResponse(
                tool_calls=[call("terminate", summary="安排素食晚餐。", memory_ids=[item.id])]
            ),
        ]
        final = await app.agent.run("回忆一下伴侣的饮食偏好并安排晚餐。")
        assert item.content in final and item.id not in final
    finally:
        await app.close()


async def test_stopping_during_confirmation_never_writes(settings: Settings):
    app, ui = app_for(
        settings, [LLMResponse(tool_calls=[call("remember", content="用户喜欢咖啡。")])], []
    )
    waiting = asyncio.Event()

    async def wait(question: str) -> str:
        waiting.set()
        await asyncio.Future()
        return "同意保存"

    ui.ask_user = wait
    task = asyncio.create_task(app.agent.run("我喜欢咖啡。"))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert app.memory is not None and app.memory.count() == 0
    finally:
        task.cancel()
        await app.close()


async def test_auto_mode_and_prior_consent_do_not_approve_a_second_draft(settings: Settings):
    """权限自动执行不能代替用户对每份具体记忆的同意。"""
    settings.sentinel.mode = "auto"
    app, ui = app_for(
        settings,
        [
            LLMResponse(tool_calls=[call("remember", content="用户喜欢靠窗座位。")]),
            LLMResponse(tool_calls=[call("remember", content="用户的伴侣不吃肉和鱼。")]),
            LLMResponse(tool_calls=[call("terminate", summary="只保存了第一条。", memory_ids=[])]),
        ],
        ["同意保存", ""],
    )
    try:
        await app.agent.run("这有两条新的偏好。")
        assert ui.counts == [0, 1]
        assert app.memory is not None and [m.content for m in app.memory.all()] == [
            "用户喜欢靠窗座位。"
        ]
    finally:
        await app.close()


async def test_concurrent_edit_invalidates_confirmation(settings: Settings):
    """等待确认时旧记录若改变，不能拿旧草稿的批准覆盖新状态。"""
    app, ui = app_for(settings, [], [])
    try:
        assert app.memory is not None
        old = app.memory.add("用户喜欢靠窗座位。")

        async def edit_while_waiting(question: str) -> str:
            app.memory.update(old.id, "用户只在短途航班选择靠窗座位。")
            return "同意保存"

        ui.ask_user = edit_while_waiting
        app.llm.script = [
            LLMResponse(
                tool_calls=[call("remember", content="用户现在喜欢靠过道。", replaces=old.id)]
            ),
            LLMResponse(
                tool_calls=[call("terminate", summary="记忆有新变化，没有覆盖。", memory_ids=[])]
            ),
        ]
        await app.agent.run("更新座位偏好。")
        assert app.memory.get(old.id).content == "用户只在短途航班选择靠窗座位。"
    finally:
        await app.close()


async def test_plain_answer_must_explicitly_declare_memory_use(settings: Settings):
    """模型先给普通文字也要补全来源声明，不能自动把所有召回项展示出来。"""
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户喜欢素食。")
        app.llm.script = [
            LLMResponse(content="建议吃素食。"),
            LLMResponse(
                tool_calls=[call("terminate", summary="建议吃素食。", memory_ids=[item.id])]
            ),
        ]
        final = await app.agent.run("午饭吃什么？")
        assert item.content in final and len(app.llm.calls) == 2
    finally:
        await app.close()


async def test_step_budget_finalization_still_discloses_full_memory(settings: Settings):
    """预算结束的收尾路径与普通结束遵守同一来源协议。"""
    settings.agent.max_steps = 1
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户偏好素食，避免鱼、肉以及含肉汤底。")
        app.llm.script = [
            LLMResponse(content="建议选择素食。"),
            LLMResponse(
                tool_calls=[
                    call("terminate", summary="建议选择素食。", memory_ids=[item.id, item.id])
                ]
            ),
        ]
        final = await app.agent.run("安排一份晚餐。")
        assert final.count(item.content) == 1 and item.id not in final
    finally:
        await app.close()


async def test_deleted_memory_cannot_be_disclosed_after_forget(settings: Settings):
    """删除结果会使本轮引用失效，不能借来源说明重新公开已删除正文。"""
    app, _ = app_for(settings, [], [])
    try:
        assert app.memory is not None
        item = app.memory.add("用户过去偏好红色。")
        app.llm.script = [
            LLMResponse(tool_calls=[call("forget", memory_id=item.id)]),
            LLMResponse(
                tool_calls=[call("terminate", summary="旧引用不应通过。", memory_ids=[item.id])]
            ),
            LLMResponse(tool_calls=[call("terminate", summary="已经删除。", memory_ids=[])]),
        ]
        final = await app.agent.run("忘记过去的颜色偏好。")
        assert final == "已经删除。" and app.memory.get(item.id) is None
    finally:
        await app.close()
