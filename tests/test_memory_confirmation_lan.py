"""使用现有HTTP/WebSocket链路验证真实追问、再次确认、取消和最终正文持久化。"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from nanomuse.config import Settings
from nanomuse.llm import MockLLM
from nanomuse.schema import Function, LLMResponse, ToolCall
from nanomuse.server import MuseService, create_app


def tool(name: str, **kwargs: Any) -> LLMResponse:
    """封装离线模型调用，实际确认来自HTTP用户回复，不注入自动批准。"""
    import json

    return LLMResponse(
        tool_calls=[ToolCall(function=Function(name=name, arguments=json.dumps(kwargs)))]
    )


def next_event(ws, predicate):
    """限定可消费事件数，防止异常广播循环让集成测试永远等待。"""
    for _ in range(160):
        event = ws.receive_json()
        if predicate(event):
            return event
    raise AssertionError("未收到预期的追问或完成事件")


def configure(settings: Settings) -> dict[str, str]:
    """隔离服务令牌与追问超时，禁用个人技能及浏览器；不触发任何外部模型。"""
    settings.server.token = "memory-consent-test-token"
    settings.server.approval_timeout = 3
    settings.skills.enabled = False
    settings.browser.enabled = False
    settings.hands.enabled = False
    return {"Authorization": "Bearer memory-consent-test-token"}


def test_lan_edit_requires_a_second_real_question(settings: Settings):
    headers = configure(settings)
    draft, revised = "用户已从呼吸练习中受益。", "用户希望尝试缓解焦虑的方法。"
    service = MuseService(
        settings,
        MockLLM(
            [
                tool("remember", content=draft),
                tool("remember", content=revised),
                tool("terminate", summary="已保存确认后的内容。", memory_ids=[]),
            ]
        ),
    )
    with TestClient(create_app(settings, service)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": settings.server.token})
        assert ws.receive_json()["kind"] == "hello"
        client.post("/api/threads/main/send", headers=headers, json={"text": "我开会前会紧张。"})
        first = next_event(ws, lambda e: e.get("event", {}).get("type") == "question")["event"]
        assert draft in first["text"] and service.app.memory.count() == 0
        client.post(
            "/api/threads/main/send",
            headers=headers,
            json={"text": "改成用户希望尝试缓解焦虑的方法"},
        )
        second = next_event(
            ws,
            lambda e: (
                e.get("event", {}).get("type") == "question" and e["event"].get("id") != first["id"]
            ),
        )["event"]
        assert revised in second["text"] and service.app.memory.count() == 0
        client.post("/api/threads/main/send", headers=headers, json={"text": "同意保存"})
        next_event(ws, lambda e: e.get("kind") == "thread" and e["thread"]["busy"] is False)
        assert [memory.content for memory in service.app.memory.all()] == [revised]


def test_lan_final_reply_persists_exact_memory_text_without_id(settings: Settings):
    headers = configure(settings)
    model = MockLLM()
    service = MuseService(settings, model)
    item = service.app.memory.add("用户是素食主义者，旅行时避免肉类、鱼类和含肉汤底。")
    model.script = [tool("terminate", summary="建议安排素食午餐。", memory_ids=[item.id])]
    with TestClient(create_app(settings, service)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": settings.server.token})
        ws.receive_json()
        client.post("/api/threads/main/send", headers=headers, json={"text": "安排旅行午餐。"})
        next_event(ws, lambda e: e.get("kind") == "thread" and e["thread"]["busy"] is False)
        messages = [
            e for e in service.threads["main"].timeline.events if e.get("type") == "assistant"
        ]
        assert item.content in messages[-1]["text"] and item.id not in messages[-1]["text"]


def test_lan_stop_during_memory_confirmation_clears_question(settings: Settings):
    headers = configure(settings)
    service = MuseService(settings, MockLLM([tool("remember", content="用户喜欢靠窗座位。")]))
    with TestClient(create_app(settings, service)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": settings.server.token})
        ws.receive_json()
        client.post("/api/threads/main/send", headers=headers, json={"text": "记住我的座位偏好。"})
        question = next_event(ws, lambda e: e.get("event", {}).get("type") == "question")["event"]
        client.post("/api/threads/main/stop", headers=headers)
        next_event(ws, lambda e: e.get("kind") == "thread" and e["thread"]["busy"] is False)
        assert service.app.memory.count() == 0 and not service.ui.has_pending_question("main")
        saved = next(
            e for e in service.threads["main"].timeline.events if e["id"] == question["id"]
        )
        assert saved["status"] == "cancelled"
