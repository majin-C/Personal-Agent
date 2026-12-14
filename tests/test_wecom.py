"""使用模拟平台和真实 Agent/HTTP/工具验证企业微信链路，不接触真实机器人。"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from nanomuse.channels import wecom
from nanomuse.config import Settings, load_settings
from nanomuse.llm import MockLLM
from nanomuse.schema import LLMResponse
from nanomuse.server import MuseService, create_app
from tests.test_computer_results import ComputerFrames, make_frames
from tests.test_lan import authenticate, call, connect, headers, until


class Platform:
    """仅替换 SDK 的网络边界，事件名称和调用参数使用已安装的 0.1.7 SDK 协议。"""

    def __init__(self, options: dict[str, Any]):
        self.options = options
        self.handlers: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []
        self.changed = asyncio.Event()
        self.fail_send = False
        self.closed = False

    def on(self, event: str, handler: Any) -> None:
        self.handlers[event] = handler

    async def connect_async(self) -> None:
        if self.options["secret"] == "invalid-secret":
            await self.handlers["error"](
                SimpleNamespace(body={"errmsg": "invalid-secret rejected"})
            )
        else:
            await self.handlers["authenticated"](SimpleNamespace(body={}))

    async def disconnect(self) -> None:
        self.closed = True
        await self.handlers["disconnected"](SimpleNamespace(body="manual_disconnect"))

    async def reply_stream(self, frame: Any, stream_id: str, content: str, *, finish: bool):
        assert finish and stream_id
        self.calls.append({"kind": "reply", "text": content, "body": frame.body})
        self.changed.set()

    async def reply_welcome(self, frame: Any, body: dict[str, Any]):
        self.calls.append({"kind": "reply", "text": body["text"]["content"], "body": frame.body})
        self.changed.set()

    async def send_message(self, chat: str, body: dict[str, Any]):
        if self.fail_send:
            raise RuntimeError("platform unavailable")
        self.calls.append({"kind": "send", "chat": chat, "text": body["markdown"]["content"]})
        self.changed.set()

    async def send_media_message(self, chat: str, path: str):
        self.calls.append(
            {"kind": "image", "chat": chat, "path": path, "bytes": Path(path).read_bytes()}
        )
        self.changed.set()

    async def wait(self, predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        # 事件驱动、有超时地等待真实后台流程，避免依赖固定延时而掩盖通知丢失。
        async with asyncio.timeout(8):
            while True:
                self.changed.clear()
                if found := next((item for item in self.calls if predicate(item)), None):
                    return found
                await self.changed.wait()


@pytest.fixture
def platforms(monkeypatch: pytest.MonkeyPatch) -> list[Platform]:
    created: list[Platform] = []

    def factory(options: dict[str, Any]) -> Platform:
        platform = Platform(options)
        created.append(platform)
        return platform

    monkeypatch.setattr(wecom, "sdk_client", factory)
    return created


@pytest.fixture
def wecom_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        agent={"workspace": tmp_path / "workspace"},
        memory={"enabled": False},
        server={"token": "lan-test-token", "approval_timeout": 10},
        wecom={"enabled": True, "bot_id": "test-bot", "secret": "test-bot-secret"},
    )


def message(
    client: TestClient,
    platform: Platform,
    text: str,
    *,
    sender: str = "alice",
    chat: str = "private-alice",
    message_id: str = "",
) -> None:
    frame = SimpleNamespace(
        headers={"req_id": uuid4().hex},
        body={
            "msgid": message_id or uuid4().hex,
            "from": {"userid": sender},
            "chatid": chat,
            "msgtype": "text",
            "text": {"content": text},
        },
    )
    client.portal.call(platform.handlers["message.text"], frame)


def wait(client: TestClient, platform: Platform, text: str) -> dict[str, Any]:
    return client.portal.call(platform.wait, lambda item: text in item.get("text", ""))


def pair(
    client: TestClient,
    platform: Platform,
    *,
    sender: str = "alice",
    chat: str = "private-alice",
    notify: bool = True,
) -> dict[str, Any]:
    message(client, platform, "请求配对", sender=sender, chat=chat)
    code = re.search(r"配对码：(\d{6})", platform.calls[-1]["text"])[1]
    response = client.post(
        "/api/wecom/pair", headers=headers(), json={"code": code, "notify": notify}
    )
    assert response.status_code == 200, response.text
    return next(
        row
        for row in response.json()["bindings"]
        if row["sender_id"] == sender and row["chat_id"] == chat
    )


def test_pair_authorization_single_use_expiry_persistence_and_revoke(wecom_settings, platforms):
    service = MuseService(wecom_settings, MockLLM())
    with TestClient(create_app(wecom_settings, service)) as client:
        platform = platforms[-1]
        message(client, platform, "未经授权的任务")
        assert not service.app.llm.calls
        code = re.search(r"配对码：(\d{6})", platform.calls[-1]["text"])[1]
        assert client.post("/api/wecom/pair", json={"code": code}).status_code == 401
        result = client.post("/api/wecom/pair", headers=headers(), json={"code": code})
        binding = result.json()["bindings"][0]
        assert (
            client.post("/api/wecom/pair", headers=headers(), json={"code": code}).status_code
            == 400
        )
        # 相同发送者换到群聊仍需要重新配对，不能继承私聊的电脑权限。
        message(client, platform, "写文件", chat="group-1")
        expired = re.search(r"配对码：(\d{6})", platform.calls[-1]["text"])[1]
        service.wecom.pending[expired].expires = 0
        assert (
            client.post("/api/wecom/pair", headers=headers(), json={"code": expired}).status_code
            == 400
        )
    restored = MuseService(wecom_settings, MockLLM())
    with TestClient(create_app(wecom_settings, restored)) as client:
        view = client.get("/api/wecom", headers=headers()).json()
        assert view["bindings"] == [binding] and view["notify_id"] == binding["id"]
        assert client.delete(f"/api/wecom/bindings/{binding['id']}").status_code == 401
        assert (
            client.delete(f"/api/wecom/bindings/{binding['id']}", headers=headers()).status_code
            == 200
        )
        message(client, platforms[-1], "再次发任务")
        assert "配对码" in platforms[-1].calls[-1]["text"]
        assert not restored.app.llm.calls
        assert binding["thread_id"] in restored.threads


@pytest.mark.parametrize("decision", ["允许", "拒绝", "停止", "解除绑定"])
def test_inbound_task_obeys_sentinel_decisions_and_other_senders_cannot_approve(
    wecom_settings, platforms, decision
):
    wecom_settings.sentinel.always_ask_tools = ["files"]
    model = MockLLM(
        [
            LLMResponse(
                tool_calls=[call("files", action="write", path="wecom.txt", content="完成")]
            ),
            LLMResponse(content="审批流程结束"),
        ]
    )
    service = MuseService(wecom_settings, model)
    with TestClient(create_app(wecom_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        platform = platforms[-1]
        binding = pair(client, platform)
        pair(client, platform, sender="bob", chat="private-bob", notify=False)
        message(client, platform, "写一个文件", message_id="once-only")
        approval = until(ws, lambda frame: frame.get("event", {}).get("type") == "approval")[
            "event"
        ]
        wait(client, platform, "允许 " + approval["id"])
        target = wecom_settings.agent.workspace / "wecom.txt"
        assert not target.exists()
        message(client, platform, "写一个文件", message_id="once-only")
        assert len(model.calls) == 1
        message(client, platform, "允许 " + approval["id"], sender="bob", chat="private-bob")
        assert "该审批未发送到本会话" in platform.calls[-1]["text"]
        assert not target.exists()
        # 同一电脑不能从另一个入口并行启动任务。
        assert (
            client.post(
                "/api/threads/main/send", headers=headers(), json={"text": "并行任务"}
            ).status_code
            == 409
        )
        if decision == "解除绑定":
            client.delete(f"/api/wecom/bindings/{binding['id']}", headers=headers())
        else:
            message(
                client, platform, decision if decision == "停止" else f"{decision} {approval['id']}"
            )
        until(
            ws,
            lambda frame: (
                frame.get("kind") == "thread"
                and frame["thread"]["id"] == binding["thread_id"]
                and not frame["thread"]["busy"]
            ),
        )
        assert target.exists() is (decision == "允许")
        if decision != "解除绑定":
            final = wait(client, platform, "nanoMuse 任务结果")
            assert final["chat"] == "private-alice"
            assert (
                "任务已停止" in final["text"]
                if decision == "停止"
                else "审批流程结束" in final["text"]
            )
        assert not service.ui.pending_approvals


def test_web_task_can_be_answered_approved_and_stopped_from_wecom(wecom_settings, platforms):
    wecom_settings.sentinel.always_ask_tools = ["files"]
    model = MockLLM(
        [
            LLMResponse(tool_calls=[call("ask_user", question="文件名是什么？")]),
            LLMResponse(
                tool_calls=[call("files", action="write", path="web.txt", content="网页任务")]
            ),
            LLMResponse(content="网页任务完成"),
            LLMResponse(tool_calls=[call("ask_user", question="需要停止吗？")]),
        ]
    )
    service = MuseService(wecom_settings, model)
    with TestClient(create_app(wecom_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        platform = platforms[-1]
        binding = pair(client, platform)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "网页发起"})
        wait(client, platform, "文件名是什么")
        message(client, platform, "web.txt")
        approval = until(ws, lambda frame: frame.get("event", {}).get("type") == "approval")[
            "event"
        ]
        wait(client, platform, "允许 " + approval["id"])
        message(client, platform, "允许 " + approval["id"])
        final = wait(client, platform, "网页任务完成")
        assert final["chat"] == binding["chat_id"]
        assert (wecom_settings.agent.workspace / "web.txt").read_text("utf-8") == "网页任务"
        assert not service.threads[binding["thread_id"]].agent.messages
        client.post("/api/threads/main/send", headers=headers(), json={"text": "第二轮"})
        wait(client, platform, "需要停止吗")
        message(client, platform, "停止")
        wait(client, platform, "任务已停止")
        assert not service.threads["main"].busy and not service.ui.pending_questions


def test_only_final_screenshot_is_sent_to_phone(wecom_settings, platforms):
    first, last = make_frames(wecom_settings)
    service = MuseService(
        wecom_settings,
        MockLLM(
            [
                LLMResponse(tool_calls=[call("computer_act", frame=0)]),
                LLMResponse(tool_calls=[call("computer_act", frame=1)]),
                LLMResponse(tool_calls=[call("ask_user", question="确认最后结果？")]),
                LLMResponse(content="电脑操作完成"),
            ]
        ),
    )
    service.app.tools.add(ComputerFrames(frames=[str(first), str(last)]))
    with TestClient(create_app(wecom_settings, service)) as client:
        platform = platforms[-1]
        pair(client, platform)
        message(client, platform, "操作电脑")
        wait(client, platform, "确认最后结果")
        assert not [item for item in platform.calls if item["kind"] == "image"]
        message(client, platform, "确认")
        image = client.portal.call(platform.wait, lambda item: item["kind"] == "image")
        assert image["bytes"] == last.read_bytes()
        assert Path(image["path"]).parent.name == "computer-results"
        assert len([item for item in platform.calls if item["kind"] == "image"]) == 1


def test_settings_are_encrypted_and_replacing_bot_requires_new_pairing(wecom_settings, platforms):
    service = MuseService(wecom_settings, MockLLM())
    with TestClient(create_app(wecom_settings, service)) as client:
        pair(client, platforms[-1])
        assert (
            client.put(
                "/api/wecom", json={"enabled": True, "bot_id": "other", "secret": "x"}
            ).status_code
            == 401
        )
        assert (
            client.put(
                "/api/wecom", headers=headers(), json={"enabled": True, "bot_id": "other"}
            ).status_code
            == 400
        )
        response = client.put(
            "/api/wecom",
            headers=headers(),
            json={"enabled": True, "bot_id": "other", "secret": "private-new-bot-secret"},
        )
        assert response.status_code == 200 and not response.json()["bindings"]
        assert platforms[0].closed
        assert "private-new-bot-secret" not in client.get("/api/state", headers=headers()).text
        assert "private-new-bot-secret" not in (service.data_dir / "app-settings.json").read_text(
            "utf-8"
        )
        assert service.app.vault.get("WECOM_SECRET") == "private-new-bot-secret"
        client.put(
            "/api/wecom",
            headers=headers(),
            json={"enabled": True, "bot_id": "other", "secret": "invalid-secret"},
        )
        # 让后台认证回调执行完毕；认证失败也必须能继续使用网页任务。
        client.portal.call(asyncio.sleep, 0)
        view = client.get("/api/wecom", headers=headers()).json()
        assert view["state"] == "error" and "invalid-secret" not in view["detail"]
        assert client.get("/api/health").json()["ok"]


def test_delivery_failure_does_not_fail_task_and_notify_uses_selected_binding(
    wecom_settings, platforms
):
    service = MuseService(wecom_settings, MockLLM([LLMResponse(content="执行成功")]))
    with TestClient(create_app(wecom_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        assert client.portal.call(service.wecom.notify, "没有接收者") is False
        platform = platforms[-1]
        pair(client, platform)
        assert client.portal.call(service.wecom.notify, "后台事件通知") is True
        wait(client, platform, "后台事件通知")
        platform.fail_send = True
        message(client, platform, "执行任务")
        until(ws, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        client.portal.call(asyncio.sleep, 0)
        assert client.get("/api/wecom", headers=headers()).json()["state"] == "error"
        assert any(
            event.get("text") == "执行成功"
            for thread in service.threads.values()
            for event in thread.timeline.events
        )


def test_disabled_integration_never_creates_sdk_and_env_config_is_supported(
    tmp_path, monkeypatch, platforms
):
    settings = Settings(
        data_dir=tmp_path / "data",
        agent={"workspace": tmp_path / "workspace"},
        memory={"enabled": False},
    )
    with TestClient(create_app(settings, MuseService(settings, MockLLM()))):
        assert not platforms
    monkeypatch.setenv("NANOMUSE_WECOM_ENABLED", "true")
    monkeypatch.setenv("NANOMUSE_WECOM_BOT_ID", "env-bot")
    monkeypatch.setenv("NANOMUSE_WECOM_SECRET", "env-secret")
    config_file = tmp_path / "config.toml"
    config_file.write_text("", "utf-8")
    configured = load_settings(config_file)
    assert (
        configured.wecom.enabled
        and configured.wecom.bot_id == "env-bot"
        and configured.wecom.secret == "env-secret"
    )
