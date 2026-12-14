"""循环、共享预算与权限边界回归；所有模型和设备均为本地脚本替身。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_agent import Adder, make_agent, tc
from test_phone import HOME_SCREEN, AutoApproveUI, FakePhone, labelled, make_operator
from test_sentinel import Echo, ScopedUI, Sender, asks, call

from nanomuse.config import LLMSettings, SentinelSettings, TaskBudgetSettings
from nanomuse.llm.budget import BudgetExceeded, TaskBudget, current_budget, task_budget
from nanomuse.llm.mock import MockLLM
from nanomuse.phone.link import PhoneLink
from nanomuse.schema import LLMResponse, Message, ToolResult
from nanomuse.sentinel import AuditLog, Sentinel
from nanomuse.sentinel.grants import GrantStore
from nanomuse.tools.files import Files
from nanomuse.tools.phone import PhoneTask
from nanomuse.tracing import traced_ask


async def test_main_loop_ignores_changing_prose_and_step(settings: Any) -> None:
    """修改助手措辞和展示文字不能绕过相同动作/结果的六次熔断。"""
    script = [
        LLMResponse(content=f"retry {i}", tool_calls=[tc("add", a=1, b=1, step=str(i))])
        for i in range(20)
    ]
    agent, llm, *_ = make_agent(settings, script)
    assert "六次" in await agent.run("keep trying")
    assert len(llm.calls) == 6
    assert agent.last_budget["calls"] == 6
    assert sum("repeating" in (m.content or "") for m in agent.messages) == 1


async def test_alternating_calls_cannot_reset_repetition(settings: Any) -> None:
    """A/B 交替仍分别累计，不必等到三十步兜底。"""
    agent, llm, *_ = make_agent(
        settings, [LLMResponse(tool_calls=[tc("add", a=i % 2, b=1)]) for i in range(20)]
    )
    assert "六次" in await agent.run("alternate forever")
    assert len(llm.calls) == 11


async def test_changed_tool_results_are_progress(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """相同查询返回了新结果应允许继续，不能只看工具名和参数。"""
    counter = 0

    async def advancing(self: Any, **kwargs: Any) -> ToolResult:
        nonlocal counter
        counter += 1
        return ToolResult(output=str(counter))

    monkeypatch.setattr(Adder, "execute", advancing)
    agent, llm, *_ = make_agent(
        settings,
        [
            *[LLMResponse(tool_calls=[tc("add", a=1, b=1)]) for _ in range(8)],
            LLMResponse(content="done"),
        ],
    )
    assert await agent.run("watch progress") == "done"
    assert len(llm.calls) == 9


async def test_denial_is_not_reprompted_in_same_task(tmp_path: Path) -> None:
    """拒绝同一动作后不重复弹窗；新任务才允许重新申请。"""
    ui = ScopedUI(approve=False)
    gate = Sentinel(SentinelSettings(always_ask_tools=["echo"]), AuditLog(tmp_path / "a"), ui)
    token = gate.begin_task("test")
    try:
        for i in range(3):
            assert not (await gate.guard(call("echo", text="same", step=str(i)), Echo())).ok
        assert asks(ui) == 1
    finally:
        gate.end_task(token)
    assert not (await gate.guard(call("echo", text="same"), Echo())).ok
    assert asks(ui) == 2


async def test_auto_honours_explicit_ask_and_deny(tmp_path: Path) -> None:
    """自动模式只改变基础分级，显式的 ask/deny 仍然有效。"""
    ui = ScopedUI()
    gate = Sentinel(
        SentinelSettings(mode="auto", always_ask_tools=["echo"]), AuditLog(tmp_path / "a"), ui
    )
    await gate.guard(call("echo", text="hello"), Echo())
    assert asks(ui) == 1
    gate.settings.deny_tools = ["computer_app"]
    assert not await gate.allow_app("editor", "Editor")


async def test_private_egress_ignores_prior_grant(tmp_path: Path) -> None:
    """读入私人信息后的外发必须逐次同意，先前给主机的长期授权不能替代本次确认。"""
    ui = ScopedUI(scope="always")
    gate = Sentinel(SentinelSettings(always_ask_tools=["sender"]), AuditLog(tmp_path / "a"), ui)
    await gate.guard(call("sender", host="a.example"), Sender())
    gate.taint()
    await gate.guard(call("sender", host="a.example"), Sender())
    await gate.guard(call("sender", host="a.example"), Sender())
    assert asks(ui) == 3
    assert ui.requests[-1].grant_options == ["once"]


async def test_file_grant_binds_action_and_resolved_path(tmp_path: Path) -> None:
    """授权写 A 不能覆盖写 B 或追加 A，相同动作与路径可以复用授权。"""
    ui = ScopedUI(scope="session")
    gate = Sentinel(SentinelSettings(mode="strict"), AuditLog(tmp_path / "audit"), ui)
    files = Files(workspace=tmp_path)
    for action, name in [
        ("write", "a.txt"),
        ("write", "a.txt"),
        ("write", "b.txt"),
        ("append", "a.txt"),
    ]:
        assert (await gate.guard(call("files", action=action, path=name, content="test"), files)).ok
    assert asks(ui) == 3
    assert len({r.grant_key for r in ui.requests}) == 3


def test_grants_are_exact_and_conversations_independent() -> None:
    """不拆分目标、不使用工具级授权覆盖具体目标，相邻会话不会互相删除授权。"""
    store = GrantStore()
    store.add("shell", None, "session")
    assert store.match("shell:python") is None
    store.add("sender", "a.example", "conversation", "a")
    store.add("sender", "a.example", "conversation", "b")
    assert store.match("sender:a.example", "a") is not None
    assert store.match("sender:a.example", "b") is not None
    assert store.match("sender:a.example", "c") is None


async def test_injected_memory_marks_current_conversation(settings: Any) -> None:
    """自动注入长期记忆的路径也必须触发私人信息外发审批。"""
    settings.sentinel.mode = "auto"
    agent, _, ui, memory, _ = make_agent(
        settings,
        [
            LLMResponse(tool_calls=[tc("sender", host="a.example")]),
            LLMResponse(
                tool_calls=[tc("terminate", status="success", summary="done", memory_ids=[])]
            ),
        ],
        extra_tools=[Sender()],
    )
    agent.conversation_id = "private-chat"
    memory.add("User likes jazz")
    await agent.run("jazz")
    assert agent.sentinel.tainted_for("private-chat")
    assert not agent.sentinel.tainted_for("")
    assert asks(ui) == 1


def test_reservation_settlement_and_missing_usage() -> None:
    """成功 usage 结算，缺失 usage 与失败请求保留完整预留。"""
    budget = TaskBudget(TaskBudgetSettings(max_total_tokens=1000))
    ticket = budget.reserve({}, 100)
    budget.settle(ticket, {"prompt_tokens": 10, "completion_tokens": 20})
    assert budget.snapshot()["total_tokens"] == 30
    assert budget.estimated_calls == 0
    ticket = budget.reserve({}, 100)
    budget.settle(ticket, {})
    assert budget.output_tokens == 120 and budget.estimated_calls == 1


def test_cost_limit_requires_prices_and_clamps_request() -> None:
    """费率缺失不能启动费用限制；有效费率会限制输出，不能仅在扣费后检查。"""
    with pytest.raises(ValidationError):
        TaskBudgetSettings(max_cost_usd=1)
    budget = TaskBudget(
        TaskBudgetSettings(
            max_total_tokens=0,
            max_cost_usd=0.0001,
            input_usd_per_million=1,
            output_usd_per_million=2,
        )
    )
    ticket = budget.reserve({}, 1000)
    assert 1 <= ticket.output_tokens < 50
    assert budget.cost_usd <= 0.0001


async def test_nested_budget_shares_identity_and_new_task_resets() -> None:
    """子操作器不能获得新额度，新用户任务则独立计数。"""
    async with task_budget(TaskBudgetSettings()) as parent:
        parent.reserve({}, 100)
        async with task_budget(TaskBudgetSettings(max_total_tokens=1)) as child:
            assert child is parent and child.calls == 1
    assert current_budget() is None
    async with task_budget(TaskBudgetSettings()) as fresh:
        assert fresh.calls == 0


async def test_input_too_large_never_calls_model() -> None:
    """输入已超额时在付费前停止。"""
    llm = MockLLM([LLMResponse(content="should not run")])
    with pytest.raises(BudgetExceeded, match="token"):
        async with task_budget(TaskBudgetSettings(max_total_tokens=2)):
            await traced_ask(llm, [Message.user("long input" * 100)])
    assert not llm.calls


async def test_budget_stops_tools_but_retains_completed_plain_answer(settings: Any) -> None:
    """同一响应耗尽预算后不再开工具，但已完成的纯文本答案可以返回。"""
    settings.agent.budget.max_total_tokens = 100_000
    usage = {"prompt_tokens": 99_999, "completion_tokens": 1}
    agent, llm, *_ = make_agent(
        settings, [LLMResponse(tool_calls=[tc("add", a=1, b=1)], usage=usage)]
    )
    assert "token" in await agent.run("work")
    assert len(llm.calls) == 1 and agent.last_budget["stop_reason"] == "tokens"
    assert not any(e[0] == "tool_result" for e in agent.ui.events)
    agent, _, *_ = make_agent(settings, [LLMResponse(content="done", usage=usage)])
    assert await agent.run("answer") == "done"


async def test_time_limit_cancels_tool_without_paid_wrapup(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """总时限覆盖正在执行的工具；取消后不再请求模型收尾。"""
    settings.agent.budget.max_seconds = 0.2
    cancelled = False

    async def blocked(self: Any, **kwargs: Any) -> ToolResult:
        nonlocal cancelled
        try:
            await asyncio.Event().wait()
        finally:
            cancelled = True
        return ToolResult(output="unreachable")

    monkeypatch.setattr(Adder, "execute", blocked)
    agent, llm, *_ = make_agent(settings, [LLMResponse(tool_calls=[tc("add", a=1, b=1)])])
    assert "运行时间" in await agent.run("wait forever")
    assert cancelled and len(llm.calls) == 1
    assert agent.last_budget["stop_reason"] == "time"


@pytest.mark.parametrize("alternating", [False, True])
async def test_screen_loop_stops_without_step_cap(settings: Any, alternating: bool) -> None:
    """保持界面不变时，相同点击和交替点击都必须在六步停止。"""
    phone = FakePhone(PhoneLink(shots_dir=settings.agent.workspace / "screenshots"), [HOME_SCREEN])
    script = [
        labelled(f"try {i}", "click", coordinate=[100 + (i % 2) * 200 if alternating else 100, 100])
        for i in range(20)
    ]
    llm = MockLLM(script)
    operator, _ = make_operator(settings, phone.link, llm, AutoApproveUI(), max_steps=0)
    outcome = await operator.run("click forever")
    assert outcome.status == "failed" and outcome.steps == 6
    assert len(llm.calls) == 6
    assert len(phone.acts) == (6 if alternating else 2)
    assert outcome.budget["calls"] == 6


async def test_provider_retries_charge_same_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """在真实客户端重试入口模拟网络失败，确认每次尝试都预留且不会无限重试。"""
    import httpx
    import openai
    from tenacity import wait_none

    from nanomuse.llm import openai_chat

    client = openai_chat.OpenAIChatLLM(
        LLMSettings(
            model="test",
            base_url="http://127.0.0.1:1/v1",
            api_key="test",
            max_tokens=1000,
            stream=False,
            max_retries=9,
        )
    )
    attempts = 0

    async def fail(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        raise openai.InternalServerError(
            "fake",
            response=httpx.Response(502, request=httpx.Request("POST", "https://test.example")),
            body=None,
        )

    monkeypatch.setattr(client, "_ask_once", fail)
    monkeypatch.setattr(openai_chat, "wait_exponential", lambda **kwargs: wait_none())
    try:
        with pytest.raises(BudgetExceeded):
            async with task_budget(TaskBudgetSettings(max_total_tokens=2500)) as budget:
                await client.ask([Message.user("hello")])
        assert attempts == 3
        assert budget.calls == 3 and budget.estimated_calls == 3
    finally:
        await client.close()


async def test_nested_operator_is_counted_in_parent_task(settings: Any) -> None:
    """通过真实的工具入口嵌套操作器，核对主模型与子模型的调用合计。"""
    phone = FakePhone(PhoneLink(shots_dir=settings.agent.workspace / "screenshots"), [HOME_SCREEN])
    child_llm = MockLLM([labelled("Done", "answer", text="finished")])
    operator, _ = make_operator(settings, phone.link, child_llm, AutoApproveUI())
    tool = PhoneTask(link=phone.link, operator=operator)
    agent, main_llm, *_ = make_agent(
        settings,
        [LLMResponse(tool_calls=[tc("phone_task", goal="look")]), LLMResponse(content="done")],
        extra_tools=[tool],
    )
    assert await agent.run("use screen") == "done"
    assert len(main_llm.calls) == 2 and len(child_llm.calls) == 1
    assert agent.last_budget["calls"] == 3


async def test_time_limit_in_memory_confirmation_never_writes(
    settings: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """等待长期记忆确认也计入时间预算，超时不能被当成同意保存。"""
    settings.agent.budget.max_seconds = 0.2
    agent, llm, ui, memory, _ = make_agent(
        settings, [LLMResponse(tool_calls=[tc("remember", content="User likes jazz")])]
    )

    async def no_answer(question: str) -> str:
        await asyncio.Event().wait()
        return ""

    monkeypatch.setattr(ui, "ask_user", no_answer)
    assert "运行时间" in await agent.run("remember jazz")
    assert memory.all() == [] and len(llm.calls) == 1
    assert agent.last_status == "budget_exceeded"


async def test_app_denial_does_not_reprompt(tmp_path: Path) -> None:
    """应用准入被拒绝后，同一任务不能反复申请打开同一应用。"""
    ui = ScopedUI(approve=False)
    gate = Sentinel(SentinelSettings(), AuditLog(tmp_path / "audit"), ui)
    token = gate.begin_task("use editor")
    try:
        assert not await gate.allow_app("editor")
        assert not await gate.allow_app("editor")
        assert asks(ui) == 1
    finally:
        gate.end_task(token)


async def test_visible_screen_change_resets_idle_count(settings: Any) -> None:
    """相同按钮确实切换页面时不能误判为循环；页面变化重置无进展计数。"""
    from test_phone import PAY_SCREEN

    phone = FakePhone(
        PhoneLink(shots_dir=settings.agent.workspace / "screenshots"),
        [
            HOME_SCREEN,
            PAY_SCREEN,
            HOME_SCREEN,
            PAY_SCREEN,
            HOME_SCREEN,
            PAY_SCREEN,
            HOME_SCREEN,
            PAY_SCREEN,
        ],
    )
    llm = MockLLM(
        [
            *[labelled("Go back", "system_button", button="Back") for _ in range(7)],
            labelled("Done", "answer", text="ok"),
        ]
    )
    operator, _ = make_operator(settings, phone.link, llm, AutoApproveUI(), max_steps=12)
    outcome = await operator.run("move through screens")
    assert outcome.status == "done" and len(phone.acts) == 7


@pytest.mark.parametrize(
    "command", ["rm -rf dir", "rm -r -f dir", "rm --recursive --force dir", "r\\\nm -r\\\nf dir"]
)
def test_delete_warning_covers_split_flags_and_continuations(tmp_path: Path, command: str) -> None:
    """只检查评估结果，不实际执行删除命令。"""
    from nanomuse.tools.shell import Shell

    assert any(
        "recursive force delete" in item
        for item in Shell(workspace=tmp_path).assess({"command": command}).warnings
    )


@pytest.mark.parametrize(
    "command", ["rm -r dir; echo -f", "rm -- --recursive --force", "rm --reference other -f"]
)
def test_delete_flags_do_not_cross_command_or_option_boundaries(
    tmp_path: Path, command: str
) -> None:
    """后续命令、其他长选项和 -- 后的文件名不应拼成递归强删。"""
    from nanomuse.tools.shell import Shell

    assert not any(
        "recursive force delete" in item
        for item in Shell(workspace=tmp_path).assess({"command": command}).warnings
    )


async def test_child_budget_exhaustion_stops_parent_before_device_action(settings: Any) -> None:
    """子模型耗尽父额度后，不点击设备、不重开预算，也不再调用主模型收尾。"""
    settings.agent.budget.max_total_tokens = 100_000
    phone = FakePhone(PhoneLink(shots_dir=settings.agent.workspace / "screenshots"), [HOME_SCREEN])
    response = labelled("Tap icon", "click", coordinate=[100, 100])
    response.usage = {"prompt_tokens": 99_999, "completion_tokens": 1}
    child_llm = MockLLM([response])
    operator, _ = make_operator(settings, phone.link, child_llm, AutoApproveUI())
    tool = PhoneTask(link=phone.link, operator=operator)
    main = LLMResponse(
        tool_calls=[tc("phone_task", goal="tap")],
        usage={"prompt_tokens": 10, "completion_tokens": 10},
    )
    agent, main_llm, *_ = make_agent(settings, [main], extra_tools=[tool])
    assert "token" in await agent.run("use screen")
    assert agent.last_status == "budget_exceeded" and agent.last_budget["calls"] == 2
    assert len(main_llm.calls) == len(child_llm.calls) == 1
    assert phone.acts == []


async def test_loop_counts_reset_between_user_tasks(settings: Any) -> None:
    """两个独立任务各重复三次不能被合并成六次死循环。"""
    task = [
        *[LLMResponse(tool_calls=[tc("add", a=1, b=1)]) for _ in range(3)],
        LLMResponse(content="done"),
    ]
    agent, *_ = make_agent(settings, task + task)
    assert await agent.run("first") == "done"
    assert await agent.run("second") == "done"
    assert agent.last_budget["calls"] == 4
