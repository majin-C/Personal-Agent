"""真实 FastAPI/WebSocket 加原有 MockLLM，验证局域网任务与权限链路。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nanomuse.config import Settings, load_settings
from nanomuse.llm import MockLLM
from nanomuse.reminders.context import ScheduledRun
from nanomuse.schema import Function, LLMResponse, ToolCall
from nanomuse.server import MuseService, create_app


@pytest.fixture
def lan_settings(tmp_path: Path) -> Settings:
    # 测试数据和工具工作区完全隔离，禁止使用真实模型和用户的配置目录。
    return Settings(
        data_dir=tmp_path / "data",
        agent={"workspace": tmp_path / "workspace"},
        memory={"enabled": False},
        server={"token": "lan-test-token", "approval_timeout": 10},
    )


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(function=Function(name=name, arguments=json.dumps(arguments)))


def connect(client: TestClient):
    return client.websocket_connect("/ws")


def authenticate(ws) -> dict[str, Any]:
    ws.send_json({"type": "auth", "token": "lan-test-token"})
    message = ws.receive_json()
    assert message["kind"] == "hello"
    return message


def until(ws, predicate):
    # 正常链路只有少量消息；设置帧数上限，让异常的重复广播不会无限等待。
    for _ in range(150):
        message = ws.receive_json()
        if predicate(message):
            return message
    raise AssertionError("没有收到预期的实时事件")


def headers() -> dict[str, str]:
    return {"Authorization": "Bearer lan-test-token"}


def test_http_and_websocket_require_token(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())
    with TestClient(create_app(lan_settings, service)) as client:
        assert client.get("/api/health").json()["ok"] is True
        assert client.get("/api/state").status_code == 401
        assert client.get("/api/state?token=lan-test-token").status_code == 401
        assert client.get("/api/state", headers=headers()).status_code == 200
        with connect(client) as ws:
            ws.send_json({"type": "auth", "token": "wrong"})
            with pytest.raises(WebSocketDisconnect):
                ws.receive_json()


@pytest.mark.parametrize("scheduled", [False, True])
async def test_stop_before_worker_starts_releases_computer(
    lan_settings: Settings, scheduled: bool
) -> None:
    model = MockLLM([LLMResponse(content="下一轮完成")])
    service = MuseService(lan_settings, model)
    thread = service.threads["main"]
    run = None
    try:
        if scheduled:
            store = service.app.reminders
            reminder = store.create("后台任务", at="2999-01-01 10:00", kind="task")
            run_id = store.begin_run(reminder)
            assert run_id is not None
            run = ScheduledRun(reminder.id, run_id, reminder.kind)
            service.start_scheduled(thread.id, "后台任务", run)
        else:
            service.send(thread.id, "用户任务")

        # 同一事件循环轮次内停止，确保协程还没有进入自己的 try/finally。
        worker = thread.worker
        assert worker is not None and service.stop_thread(thread.id)
        with pytest.raises(asyncio.CancelledError):
            await worker
        assert not thread.busy and not thread.background and not model.calls
        assert thread.timeline.events[-1]["text"] == "任务已停止。"
        if run is not None:
            saved = service.app.reminders.last_run(run.reminder_id)
            assert saved is not None and saved["state"] == "stopped"

        service.send(thread.id, "下一轮任务")
        assert thread.worker is not None
        assert await thread.worker == ("done", "下一轮完成")
        assert len(model.calls) == 1 and not thread.busy
    finally:
        await service.stop()


def test_slow_websocket_is_closed_and_gets_fresh_snapshot(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())

    def overflow_browser_queue() -> None:
        # 同一循环回调内填满队列，避免依赖客户端网络时序。
        for _ in range(1001):
            service.bus.publish({"kind": "delta", "thread": "main", "text": "积压"})
        service.ui.emit({"type": "notice", "thread": "main", "text": "积压后保存的事件"})

    with TestClient(create_app(lan_settings, service)) as client:
        with connect(client) as ws:
            authenticate(ws)
            client.portal.call(overflow_browser_queue)
            with pytest.raises(WebSocketDisconnect) as disconnected:
                # 溢出前可能已经发送了初始状态帧，直到收到断开为止。
                until(ws, lambda _: False)
            assert disconnected.value.code == 1013

        with connect(client) as ws:
            snapshot = authenticate(ws)
            assert snapshot["threads"][0]["events"][-1]["text"] == "积压后保存的事件"
            client.portal.call(service.ui.emit, {"type": "notice", "text": "重连后的增量"})
            until(ws, lambda packet: packet.get("event", {}).get("text") == "重连后的增量")


def test_task_executes_real_tool_after_approval_from_another_browser(
    lan_settings: Settings,
) -> None:
    # 使用真实 files 工具写入临时工作区，证明审批前后存在实际行为差异。
    lan_settings.sentinel.always_ask_tools = ["files"]
    # 同时启用保留的日历工具，确保移除邮件和联系人不会影响其他接入的组装。
    lan_settings.connectors.calendar.enabled = True
    model = MockLLM(
        [
            LLMResponse(
                tool_calls=[call("files", action="write", path="result.txt", content="完成")]
            ),
            LLMResponse(content="任务完成"),
        ]
    )
    service = MuseService(lan_settings, model)
    with (
        TestClient(create_app(lan_settings, service)) as client,
        connect(client) as first,
        connect(client) as second,
    ):
        authenticate(first)
        authenticate(second)
        assert (
            client.post(
                "/api/threads/main/send", headers=headers(), json={"text": "写一个文件"}
            ).status_code
            == 200
        )
        card = until(first, lambda m: m.get("event", {}).get("type") == "approval")["event"]
        assert not (lan_settings.agent.workspace / "result.txt").exists()
        other = until(second, lambda m: m.get("event", {}).get("id") == card["id"])
        assert other["event"]["status"] == "pending"
        assert (
            client.post(
                f"/api/approvals/{card['id']}", headers=headers(), json={"approved": True}
            ).status_code
            == 200
        )
        until(first, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
        assert (lan_settings.agent.workspace / "result.txt").read_text("utf-8") == "完成"
        # 检查实际发给模型的工具清单，删除的能力不能继续被 Agent 请求。
        advertised = {tool["function"]["name"] for tool in model.calls[0]["tools"]}
        assert {"files", "calendar", "web_search"} <= advertised
        assert not {"contacts", "read_emails", "send_email"} & advertised
        events = client.get("/api/state", headers=headers()).json()["threads"][0]["events"]
        assert any(e.get("text") == "任务完成" for e in events)
        assert any(e["id"] == card["id"] and e["status"] == "approved" for e in events)


@pytest.mark.parametrize("action", ["deny", "stop"])
def test_denial_and_stop_prevent_write_and_finish_cards(
    lan_settings: Settings, action: str
) -> None:
    lan_settings.sentinel.always_ask_tools = ["files"]
    service = MuseService(
        lan_settings,
        MockLLM(
            [
                LLMResponse(
                    tool_calls=[
                        call("files", action="write", path="blocked.txt", content="不能出现")
                    ]
                ),
                LLMResponse(content="已结束"),
            ]
        ),
    )
    with TestClient(create_app(lan_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "写文件"})
        card = until(ws, lambda m: m.get("event", {}).get("type") == "approval")["event"]
        if action == "stop":
            result = client.post("/api/threads/main/stop", headers=headers())
        else:
            result = client.post(
                f"/api/approvals/{card['id']}", headers=headers(), json={"approved": False}
            )
        assert result.status_code == 200
        until(ws, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
        assert not (lan_settings.agent.workspace / "blocked.txt").exists()
        events = client.get("/api/state", headers=headers()).json()["threads"][0]["events"]
        assert next(e for e in events if e["id"] == card["id"])["status"] in ("denied", "cancelled")
        if action == "stop":
            assert not any(e.get("type") == "tool" and e.get("status") == "running" for e in events)
            # 除了接口接受新任务，还必须检查模型实际完成回复；单独的 HTTP 200 会漏掉
            # Agent 仍处于 RUNNING、后台随后报告错误的情况。
            assert (
                client.post(
                    "/api/threads/main/send", headers=headers(), json={"text": "继续"}
                ).status_code
                == 200
            )
            until(ws, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
            events = client.get("/api/state", headers=headers()).json()["threads"][0]["events"]
            assert any(e.get("type") == "assistant" and e.get("text") == "已结束" for e in events)
            assert not any(e.get("level") == "error" for e in events)
            assert len(service.app.llm.calls) == 2


def test_stop_while_answer_pending_can_execute_next_task(lan_settings: Settings) -> None:
    # 使用真实追问等待器，停止后再让同一会话实际写文件，覆盖另一种挂起入口。
    model = MockLLM(
        [
            LLMResponse(tool_calls=[call("ask_user", question="需要整理哪些文件？")]),
            LLMResponse(
                tool_calls=[call("files", action="write", path="next.txt", content="新任务结果")]
            ),
            LLMResponse(content="新任务完成"),
        ]
    )
    service = MuseService(lan_settings, model)
    with TestClient(create_app(lan_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "原任务"})
        until(ws, lambda m: m.get("event", {}).get("type") == "question")
        assert client.post("/api/threads/main/stop", headers=headers()).json()["ok"] is True
        until(ws, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
        assert not service.ui.pending_questions
        assert not service.ui.pending_approvals

        assert (
            client.post(
                "/api/threads/main/send", headers=headers(), json={"text": "写新任务结果"}
            ).status_code
            == 200
        )
        until(ws, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
        assert (lan_settings.agent.workspace / "next.txt").read_text("utf-8") == "新任务结果"
        events = client.get("/api/state", headers=headers()).json()["threads"][0]["events"]
        assert any(e.get("type") == "assistant" and e.get("text") == "新任务完成" for e in events)
        assert not any(e.get("level") == "error" for e in events)
        assert len(model.calls) == 3


def test_reconnect_and_restart_restore_conversation(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM([LLMResponse(content="保留这条回答")]))
    with TestClient(create_app(lan_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "第一轮"})
        until(ws, lambda m: m.get("kind") == "thread" and m["thread"]["busy"] is False)
        with connect(client) as reconnected:
            snapshot = authenticate(reconnected)
            assert any(e.get("text") == "保留这条回答" for e in snapshot["threads"][0]["events"])
    restored = MuseService(lan_settings, MockLLM())
    with TestClient(create_app(lan_settings, restored)) as client:
        snapshot = client.get("/api/state", headers=headers()).json()
        assert any(e.get("text") == "保留这条回答" for e in snapshot["threads"][0]["events"])
        assert len(restored.threads["main"].agent.messages) >= 2


def test_model_secret_stays_in_vault(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())
    with TestClient(create_app(lan_settings, service)) as client:
        body = {
            "model": "custom-chat",
            "base_url": "https://models.example/v1",
            "api_key": "private-test-key",
        }
        response = client.put("/api/model", headers=headers(), json=body)
        assert response.status_code == 200
        assert response.json()["ready"] is True
        assert "private-test-key" not in client.get("/api/state", headers=headers()).text
        assert "private-test-key" not in json.dumps(service.saved)
        assert service.app.vault.get("LLM_API_KEY") == "private-test-key"


def test_model_parameters_persist_and_key_can_be_cleared(lan_settings: Settings) -> None:
    """网页可更换模型与本地接入点；留空保留密钥，清除后重启也不会恢复旧密钥。"""
    service = MuseService(lan_settings, MockLLM())
    body = {"model": " local-model ", "base_url": " http://localhost:8080/v1/ "}
    with TestClient(create_app(lan_settings, service)) as client:
        for field in ("provider", "tool_mode"):
            response = client.put("/api/model", headers=headers(), json={**body, field: "other"})
            assert response.status_code == 422
        response = client.put("/api/model", headers=headers(), json={**body, "api_key": "test-key"})
        assert response.json()["model"] == "local-model"
        assert response.json()["base_url"] == "http://localhost:8080/v1"
        assert response.json()["ready"] is True
        assert client.put("/api/model", headers=headers(), json={**body, "api_key": None}).json()[
            "ready"
        ]
        cleared = client.put("/api/model", headers=headers(), json={**body, "api_key": ""})
        assert cleared.status_code == 200 and cleared.json()["ready"] is False
    # 使用没有接入参数的新 Settings，证明恢复来自落盘文件，而不是原对象留在内存中的值。
    fresh = Settings.model_validate(lan_settings.model_dump(exclude={"llm"}))
    restored = MuseService(fresh, MockLLM())
    with TestClient(create_app(fresh, restored)) as client:
        view = client.get("/api/state", headers=headers()).json()["settings"]
        assert view["ready"] is False and view["model"] == "local-model"
        assert view["base_url"] == "http://localhost:8080/v1"


def test_invalid_or_busy_model_update_preserves_current_configuration(
    lan_settings: Settings,
) -> None:
    """错误地址与执行中的更换请求不能覆盖已生效配置、Vault 密钥或正在使用的客户端。"""
    service = MuseService(lan_settings, MockLLM())
    original = {"model": "first", "base_url": "https://first.example/v1", "api_key": "first-key"}
    with TestClient(create_app(lan_settings, service)) as client:
        assert client.put("/api/model", headers=headers(), json=original).status_code == 200
        previous = service.app.llm
        for invalid in ({"base_url": "file:///tmp/model"}, {"model": "   "}, {"base_url": "  "}):
            response = client.put(
                "/api/model", headers=headers(), json={**original, **invalid, "api_key": "bad-key"}
            )
            assert response.status_code == 400
            assert service.app.llm is previous
            assert service.app.vault.get("LLM_API_KEY") == "first-key"
        service.threads["main"].busy = True
        try:
            response = client.put(
                "/api/model", headers=headers(), json={**original, "model": "second"}
            )
            assert response.status_code == 409
            assert service.settings.llm.model == "first"
        finally:
            service.threads["main"].busy = False


async def test_model_refresh_closes_cached_computer_client(lan_settings: Settings) -> None:
    """无需操作真实屏幕，验证聊天与屏幕操作同时切换名称、地址和密钥。"""
    lan_settings.llm = lan_settings.llm.model_copy(
        update={"model": "old", "base_url": "https://old.example/v1", "api_key": "old-key"}
    )
    service = MuseService(lan_settings, MockLLM())
    service.app.computer_tools()
    operator = service.app.computer_operator
    old = operator.llm
    try:
        await service.configure_model("updated-model", "https://new.example/v1", "updated-key")
        assert old.client is not None
        assert old.client.is_closed()
        assert operator._llm is None
        assert operator.llm.settings.api_key == "updated-key"
        assert operator.llm.settings.stream is False
        assert operator.llm.settings.model == "updated-model"
        assert operator.llm.settings.base_url == "https://new.example/v1"
        assert service.app.llm.settings.api_key == "updated-key"
        assert all(t.agent.llm is service.app.llm for t in service.threads.values())
    finally:
        await service.stop()


def test_downloads_are_authenticated_and_stay_in_workspace(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())
    (lan_settings.agent.workspace / "report.txt").write_text("report", "utf-8")
    secret = lan_settings.data_dir / "secret.txt"
    secret.write_text("private", "utf-8")
    with TestClient(create_app(lan_settings, service)) as client:
        assert client.get("/api/files/report.txt").status_code == 401
        assert client.get("/api/files/report.txt", headers=headers()).text == "report"
        assert client.get("/api/files/%2e%2e/data/secret.txt", headers=headers()).status_code == 404


def test_removed_services_are_not_exposed(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())
    with TestClient(create_app(lan_settings, service)) as client:
        for path in ["/api/cloud", "/api/hub", "/api/sync/state", "/api/nudges"]:
            assert client.get(path, headers=headers()).status_code == 404
        assert client.get("/", headers=headers()).status_code == 200
        assert not {"cloud", "hub", "sync"} & Settings.model_fields.keys()


def test_hands_tools_can_be_enabled_without_desktop_software(lan_settings: Settings) -> None:
    service = MuseService(lan_settings, MockLLM())
    with TestClient(create_app(lan_settings, service)) as client:
        assert (
            client.put("/api/hands", headers=headers(), json={"enabled": True}).status_code == 200
        )
        assert "computer_task" in service.app.tools
        assert (
            client.put("/api/hands", headers=headers(), json={"enabled": False}).status_code == 200
        )
        assert "computer_task" not in service.app.tools


def test_example_configuration_is_lan_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NANOMUSE_DATA_DIR", str(tmp_path / "data"))
    settings = load_settings(Path(__file__).parents[1] / "config/config.example.toml")
    assert settings.server.host == "0.0.0.0"
    assert settings.server.auth is True
    assert not {"cloud", "hub", "sync"} & settings.model_dump().keys()
