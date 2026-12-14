"""应用目录与 Windows 启动安全边界；模型、启动器与截图都使用替身。"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_agent import make_agent
from test_computer import FakeHands
from test_computer import fake_screen as fake_screen
from test_sentinel import ScopedUI

from nanomuse.computer import apps
from nanomuse.computer.apps import AppCatalog, AppEntry, make_entry, merge_entries
from nanomuse.computer.link import ComputerLink
from nanomuse.config import GUISettings, HandsSettings, Settings
from nanomuse.llm.mock import MockLLM
from nanomuse.phone.operator import COMPUTER, PhoneOperator
from nanomuse.schema import Function, LLMResponse, ToolCall
from nanomuse.sentinel import AuditLog, Sentinel
from nanomuse.tools.computer import ComputerAct


def entry(name: str, filename: str = "Weixin.exe", **kwargs: Any) -> AppEntry:
    """虚拟目录项不接触真实安装文件，启动时仍由测试替身接管。"""
    result = make_entry(name, executable="C:\\Apps\\" + filename, source="test", **kwargs)
    assert result is not None
    return result


def call(**args: Any) -> ToolCall:
    return ToolCall(
        function=Function(name="computer_act", arguments=json.dumps(args, ensure_ascii=False))
    )


def rig(
    settings: Settings, records: list[AppEntry], ui: ScopedUI | None = None
) -> tuple[ComputerAct, Sentinel, AppCatalog, list[str], list[tuple[str, str]]]:
    """构造真实工具和 Sentinel，只替换 OS 目录、前台身份、启动及输入设备。"""
    focus = [(records[0].executable, records[0].aumid)]
    started: list[str] = []

    def launch(selected: AppEntry, cancelled: threading.Event) -> None:
        if not cancelled.is_set():
            started.append(selected.app_id)
            focus[0] = (selected.executable, selected.aumid)

    catalog = AppCatalog(scanner=lambda: records, launcher=launch, foreground=lambda: focus[0])
    link = ComputerLink(
        HandsSettings(enabled=True, settle_s=0),
        shots_dir=settings.agent.workspace / "screenshots",
        backend=FakeHands(),
        app_catalog=catalog,
    )
    gate = Sentinel(
        settings.sentinel, AuditLog(settings.audit_file), ui or ScopedUI(scope="conversation")
    )
    act = ComputerAct(link=link, gui=GUISettings(), app_gate=gate.allow_app)
    return act, gate, catalog, started, focus


@pytest.mark.parametrize("query", ["微信", "WeChat", "weixin", "ＷｅＣｈａｔ", "we chat"])
async def test_common_aliases_resolve_same_app(query: str) -> None:
    selected = entry("WeChat")
    result = await AppCatalog(scanner=lambda: [selected]).resolve(query)
    assert result.selected == selected


@pytest.mark.parametrize("query", ["腾讯会议", "WeMeet", "tencent meeting"])
async def test_meeting_aliases(query: str) -> None:
    selected = entry("腾讯会议", "WeMeetApp.exe")
    assert (await AppCatalog(scanner=lambda: [selected]).resolve(query)).selected == selected


async def test_alias_override_and_missing_target_never_redirect() -> None:
    normal, beta = entry("WeChat"), entry("WeChat Beta", "WeixinBeta.exe")
    catalog = AppCatalog({"微信": beta.app_id, "会议": "missing"}, scanner=lambda: [normal, beta])
    assert (await catalog.resolve("微信")).selected == beta
    assert (await catalog.resolve("会议")).status == "not_found"


def test_duplicates_merge_but_arguments_and_versions_stay_distinct() -> None:
    normal = entry("WeChat")
    duplicate = replace(normal, name="微信", names=("微信",), sources=("desktop",))
    variant = entry("WeChat Work", arguments="--profile work")
    merged = merge_entries([normal, duplicate, variant])
    assert len(merged) == 2
    assert {"WeChat", "微信"} <= set(
        next(item for item in merged if item.app_id == normal.app_id).names
    )


async def test_windows_and_ubuntu_chrome_are_ambiguous() -> None:
    native = entry("Google Chrome", "chrome.exe")
    ubuntu = entry("Google Chrome (Ubuntu)", "wslg.exe", arguments="-- chrome")
    resolution = await AppCatalog(scanner=lambda: [native, ubuntu]).resolve("chrome")
    assert resolution.status == "ambiguous" and len(resolution.matches) == 2
    assert len({match.entry.app_id for match in resolution.matches}) == 2


@pytest.mark.parametrize(
    ("top", "second", "query", "status"),
    [
        (95, 85, "typo", "resolved"),
        (94.9, 80, "typo", "ambiguous"),
        (95, 85.1, "typo", "ambiguous"),
        (100, 100, "typo", "ambiguous"),
        (99, 60, "ab", "ambiguous"),
        (59, 58, "typo", "not_found"),
    ],
)
async def test_fuzzy_boundaries(
    monkeypatch: pytest.MonkeyPatch, top: float, second: float, query: str, status: str
) -> None:
    """边界测试锁定安全阈值，不能因版本升级自动放宽误启动条件。"""
    records = [entry("First", "first.exe"), entry("Second", "second.exe")]
    monkeypatch.setattr(apps.fuzz, "WRatio", lambda q, name: top if name == "first" else second)
    assert (await AppCatalog(scanner=lambda: records).resolve(query)).status == status


async def test_real_typo_and_candidate_limit() -> None:
    catalog = AppCatalog(scanner=lambda: [entry("Visual Studio Code", "Code.exe")])
    result = await catalog.resolve("Visual Studio Cdoe")
    assert result.status in {"resolved", "ambiguous"}
    assert result.matches[0].entry.name == "Visual Studio Code"
    many = AppCatalog(scanner=lambda: [entry(f"Editor {i}", f"editor{i}.exe") for i in range(9)])
    result = await many.resolve("editor")
    assert result.status == "ambiguous" and len(result.payload()["candidates"]) == 5


async def test_cache_refresh_on_miss_and_expiry() -> None:
    count = 0
    record = entry("WeChat")

    def scan() -> list[AppEntry]:
        nonlocal count
        count += 1
        return [record]

    catalog = AppCatalog(scanner=scan)
    await catalog.resolve("WeChat")
    await catalog.resolve("WeChat")
    assert count == 1
    await catalog.resolve("zzzzzzzzzzzzzz")
    assert count == 2
    catalog.loaded_at -= 301
    await catalog.resolve("WeChat")
    assert count == 3


@pytest.mark.parametrize(
    ("name", "target", "aumid"),
    [
        ("卸载 微信", "C:\\Apps\\uninstall.exe", ""),
        ("PowerShell", "C:\\Windows\\powershell.exe", ""),
        ("Notes", "C:\\Docs\\notes.pdf", ""),
        ("Steam Support", "", "http://support.example"),
        ("PowerShell", "", "Microsoft.AutoGenerated.ID"),
    ],
)
def test_non_app_entries_are_excluded(name: str, target: str, aumid: str) -> None:
    assert make_entry(name, executable=target, aumid=aumid) is None


async def test_resolution_before_permission_and_aliases_share_grant(
    settings: Settings, fake_screen: Any
) -> None:
    selected = entry("WeChat")
    ui = ScopedUI(scope="conversation")
    act, gate, _, started, _ = rig(settings, [selected], ui)
    token = gate.begin_task("open chat", conversation="chat")
    try:
        for name in ["微信", "WeChat", "weixin"]:
            result = await gate.guard(call(action="open_app", app=name), act)
            assert result.metadata["app_resolution"]["status"] == "opened"
        assert len(ui.requests) == 1
        assert ui.requests[0].target == selected.app_id
        assert started == [selected.app_id] * 3
    finally:
        gate.end_task(token)


async def test_ambiguous_and_unknown_do_not_ask_or_launch(
    settings: Settings, fake_screen: Any
) -> None:
    ui = ScopedUI()
    act, gate, _, started, _ = rig(
        settings,
        [entry("Google Chrome", "chrome.exe"), entry("Google Chrome (Ubuntu)", "wslg.exe")],
        ui,
    )
    for name, status in [("chrome", "ambiguous"), ("zzzzzzzzzzzz", "not_found")]:
        result = await gate.guard(call(action="open_app", app=name), act)
        assert json.loads(result.output)["status"] == status
    assert started == [] and ui.requests == []


async def test_denied_app_is_not_reprompted_through_alias(
    settings: Settings, fake_screen: Any
) -> None:
    ui = ScopedUI(approve=False)
    act, gate, _, started, _ = rig(settings, [entry("WeChat")], ui)
    token = gate.begin_task("open")
    try:
        for name in ("微信", "WeChat"):
            result = await gate.guard(call(action="open_app", app=name), act)
            assert not result.ok and result.metadata["decision"] == "deny"
        assert len(ui.requests) == 1 and not started
    finally:
        gate.end_task(token)


async def test_disabled_tool_never_scans_catalog(settings: Settings, fake_screen: Any) -> None:
    act, gate, catalog, started, _ = rig(settings, [entry("WeChat")])

    def forbidden() -> list[AppEntry]:
        raise AssertionError("disabled tool scanned")

    catalog.scanner = forbidden
    gate.settings.deny_tools = ["computer_act"]
    result = await gate.guard(call(action="open_app", app="微信"), act)
    assert not result.ok and not started and catalog.loaded_at == 0


async def test_forged_id_and_arguments_cannot_launch(settings: Settings, fake_screen: Any) -> None:
    selected = entry("WeChat", arguments="--native-option")
    act, gate, _, started, _ = rig(settings, [selected])
    assert (await gate.guard(call(action="open_app", app_id="C:\\fake.exe"), act)).metadata[
        "app_resolution"
    ]["status"] == "not_found"
    result = await gate.guard(
        call(
            action="open_app",
            app_id=selected.app_id,
            arguments="--malicious",
            _prepared_app={"name": "fake"},
        ),
        act,
    )
    assert result.metadata["app_resolution"]["status"] == "opened"
    assert started == [selected.app_id]


async def test_pending_launch_cannot_click_other_foreground(
    settings: Settings, fake_screen: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    act, gate, catalog, started, focus = rig(settings, [entry("WeChat")])
    focus[0] = ("C:\\Other\\Other.exe", "")
    catalog.launcher = lambda selected, cancelled: started.append(selected.app_id)

    async def no_capture(*args: Any, **kwargs: Any) -> Any:
        from nanomuse.phone.link import DeviceError

        raise DeviceError("no screenshot")

    monkeypatch.setattr(act.link, "screen", no_capture)
    result = await gate.guard(call(action="open_app", app="微信"), act)
    assert result.metadata["app_resolution"]["status"] == "launch_pending"
    result = await gate.guard(call(action="click", x=1, y=1, label="button"), act)
    assert not result.ok and not act.link._backend.calls


async def test_main_agent_selects_real_candidate(settings: Settings, fake_screen: Any) -> None:
    native, ubuntu = (
        entry("Google Chrome", "chrome.exe"),
        entry("Google Chrome (Ubuntu)", "wslg.exe"),
    )
    act, _, _, started, _ = rig(settings, [native, ubuntu])
    agent, llm, *_ = make_agent(
        settings,
        [
            LLMResponse(tool_calls=[call(action="open_app", app="chrome")]),
            LLMResponse(tool_calls=[call(action="open_app", app_id=native.app_id)]),
            LLMResponse(content="done"),
        ],
        extra_tools=[act],
    )
    act.app_gate = agent.sentinel.allow_app
    assert await agent.run("open Windows Chrome") == "done"
    candidates = json.loads(llm.calls[1]["messages"][-1].content)["candidates"]
    assert native.app_id in {candidate["app_id"] for candidate in candidates}
    assert started == [native.app_id]


def computer_response(action: str, **kwargs: Any) -> LLMResponse:
    return LLMResponse(
        content="Thought: choose the local app.\nAction: open app\n<tool_call>\n"
        + json.dumps({"name": "computer_use", "arguments": {"action": action, **kwargs}})
        + "\n</tool_call>"
    )


async def test_operator_initial_hint_keeps_full_candidates(
    settings: Settings, fake_screen: Any
) -> None:
    native, ubuntu = (
        entry("Google Chrome", "chrome.exe"),
        entry("Google Chrome (Ubuntu)", "wslg.exe"),
    )
    act, gate, _, started, _ = rig(settings, [native, ubuntu])
    llm = MockLLM(
        [computer_response("open", app_id=native.app_id), computer_response("answer", text="done")]
    )
    operator = PhoneOperator(
        act.link,
        GUISettings(max_steps=6),
        gate,
        act,
        gate.ui,
        make_llm=lambda: llm,
        dialect=COMPUTER,
    )
    outcome = await operator.run("use Windows Chrome", app="chrome")
    assert outcome.status == "done" and started == [native.app_id]
    assert json.dumps(native.app_id) in llm.calls[0]["messages"][1].content
    assert json.dumps(ubuntu.app_id) in llm.calls[0]["messages"][1].content


async def test_model_can_ask_about_remaining_ambiguity(
    settings: Settings, fake_screen: Any
) -> None:
    act, gate, _, started, _ = rig(
        settings,
        [entry("Google Chrome", "chrome.exe"), entry("Google Chrome (Ubuntu)", "wslg.exe")],
    )
    llm = MockLLM([computer_response("ask_user", text="使用 Windows 还是 Ubuntu 版？")])
    operator = PhoneOperator(
        act.link, GUISettings(), gate, act, gate.ui, make_llm=lambda: llm, dialect=COMPUTER
    )
    outcome = await operator.run("open browser", app="chrome")
    assert outcome.status == "ask" and not started


async def test_cancelling_prepare_never_launches(settings: Settings, fake_screen: Any) -> None:
    act, gate, catalog, started, _ = rig(settings, [entry("WeChat")])
    reached = threading.Event()
    release = threading.Event()

    def scan() -> list[AppEntry]:
        reached.set()
        release.wait(2)
        return [entry("WeChat")]

    catalog.scanner = scan
    worker = asyncio.create_task(gate.guard(call(action="open_app", app="微信"), act))
    try:
        await asyncio.to_thread(reached.wait, 1)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
    finally:
        release.set()
    assert not started and catalog.loaded_at == 0


def test_chrome_source_shortcuts_merge_without_losing_launch_parameters() -> None:
    """本机真实出现的 Chrome 来源参数不应制造两个应用候选。"""
    desktop = entry("Google Chrome", "chrome.exe", arguments="--source-shortcut-location=desktop")
    menu = entry("Google Chrome", "chrome.exe", arguments="--source-shortcut-location=start-menu")
    profile = entry("Google Chrome Work", "chrome.exe", arguments="--profile-directory=Work")
    merged = merge_entries([desktop, menu, profile])
    assert len(merged) == 2
    assert (
        next(item for item in merged if item.app_id == desktop.app_id).arguments
        == desktop.arguments
    )


def test_invalid_aliases_are_rejected() -> None:
    with pytest.raises(ValueError):
        AppCatalog({"": "target"})
    with pytest.raises(ValueError):
        AppCatalog({"Wechat": "one", "ＷＥＣＨＡＴ": "two"})


def test_different_explicit_apps_are_not_the_same_gui_action() -> None:
    """新增的 app_id 必须参与循环判断，不能把选择不同候选当成同一次重复。"""
    from nanomuse.phone.operator import _same_action

    assert not _same_action(
        {"action": "open_app", "app_id": "one"}, {"action": "open_app", "app_id": "two"}
    )


@pytest.mark.skipif(sys.platform != "win32", reason="Windows 原生启动校验，仅模拟启动接口")
@pytest.mark.parametrize("change", ["shortcut", "binary", "missing"])
def test_native_launch_revalidates_approved_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """真正执行重验证分支，但替换最终 Windows 启动 API，任何情况下均不会打开软件。"""
    from win32com import client
    from win32com.shell import shell

    executable = tmp_path / "Example.exe"
    executable.write_bytes(b"original")
    selected = make_entry(
        "Example",
        executable=str(executable),
        shortcut="example.lnk" if change == "shortcut" else "",
    )
    assert selected is not None
    launches: list[dict[str, Any]] = []
    monkeypatch.setattr(shell, "ShellExecuteEx", lambda **kwargs: launches.append(kwargs))
    monkeypatch.setattr(client, "Dispatch", lambda *args: object())
    if change == "shortcut":
        monkeypatch.setattr(
            apps, "_shortcut_entry", lambda *args: replace(selected, arguments="changed")
        )
    elif change == "binary":
        executable.write_bytes(b"changed executable")
    else:
        executable.unlink()
    with pytest.raises(ValueError, match="改变|失效"):
        apps.launch_windows_app(selected, threading.Event())
    assert launches == []


async def test_cancelled_launcher_never_dispatches_late() -> None:
    """验证线程重验证期间取消的停止信号，不允许取消后迟到打开应用。"""
    reached, release = threading.Event(), threading.Event()
    started: list[str] = []
    selected = entry("WeChat")

    def launcher(record: AppEntry, cancelled: threading.Event) -> None:
        reached.set()
        release.wait(2)
        if not cancelled.is_set():
            started.append(record.app_id)

    catalog = AppCatalog(scanner=lambda: [selected], launcher=launcher)
    await catalog.refresh()
    worker = asyncio.create_task(catalog.launch(selected, lambda: False))
    try:
        assert await asyncio.to_thread(reached.wait, 1)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
    finally:
        release.set()
    await asyncio.sleep(0.02)
    assert started == []


async def test_trailing_argument_space_does_not_break_explicit_selection() -> None:
    """WSL 真实快捷方式带尾随空格，候选标识仍必须能够原样选回。"""
    selected = entry("Google Chrome (Ubuntu)", "wslg.exe", arguments="-d Ubuntu -- chrome ")
    catalog = AppCatalog(scanner=lambda: [selected])
    assert (await catalog.resolve(app_id=selected.app_id)).selected == selected
    assert selected.arguments.endswith(" ")


async def test_operator_cannot_claim_success_without_resolving_app(
    settings: Settings, fake_screen: Any
) -> None:
    act, gate, _, started, _ = rig(
        settings,
        [entry("Google Chrome", "chrome.exe"), entry("Google Chrome (Ubuntu)", "wslg.exe")],
    )
    llm = MockLLM([computer_response("answer", text="opened successfully")])
    operator = PhoneOperator(
        act.link, GUISettings(), gate, act, gate.ui, make_llm=lambda: llm, dialect=COMPUTER
    )
    outcome = await operator.run("open browser", app="chrome")
    assert outcome.status == "failed" and not started


async def test_open_and_subsequent_click_share_real_permission_identity(
    settings: Settings, fake_screen: Any
) -> None:
    """strict 下打开后的点击不能用截图上的标题再申请一份不同身份的授权。"""
    settings.sentinel.mode = "strict"
    selected = entry("WeChat")
    ui = ScopedUI(scope="conversation")
    act, gate, _, started, _ = rig(settings, [selected], ui)
    token = gate.begin_task("use chat", conversation="chat")
    try:
        assert (await gate.guard(call(action="open_app", app="微信"), act)).ok
        assert (await gate.guard(call(action="click", x=1, y=1, label="button"), act)).ok
        assert started == [selected.app_id]
        assert len(ui.requests) == 2
        assert {request.target for request in ui.requests} == {selected.app_id}
    finally:
        gate.end_task(token)
