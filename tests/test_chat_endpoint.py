"""可配置接入点的协议检查：使用真实 SDK 和内存 HTTP 响应，不访问模型服务。"""

from __future__ import annotations

import json

import httpx
import openai
import pytest
from openai import AsyncOpenAI

from nanomuse.config import LLMSettings
from nanomuse.llm import OpenAIChatLLM
from nanomuse.llm import openai_chat as chat_mod
from nanomuse.schema import Message

# 协议测试只使用虚构模型和内存 HTTP 服务，证明不依赖特定服务商。
TEST_MODEL = "custom-vision-chat"
TEST_BASE_URL = "https://custom.example/api/v1"


async def test_native_tool_round_trip_preserves_reasoning(monkeypatch: pytest.MonkeyPatch):
    """工具结果带原调用 ID，下一轮携带思考内容，整个过程只调用用户配置的地址。"""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        first = len(requests) == 1
        message = (
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "需要先读取文件。",
                "tool_calls": [
                    {
                        "id": "custom-call-1",
                        "type": "function",
                        "function": {"name": "files", "arguments": '{"action":"list"}'},
                    }
                ],
            }
            if first
            else {"role": "assistant", "content": "已读取文件。"}
        )
        return httpx.Response(
            200,
            json={
                "id": "completion",
                "object": "chat.completion",
                "created": 0,
                "model": TEST_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if first else "stop",
                        "message": message,
                    }
                ],
            },
        )

    def client(**kwargs):
        kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        return AsyncOpenAI(**kwargs)

    monkeypatch.setattr(chat_mod, "AsyncOpenAI", client)
    llm = OpenAIChatLLM(
        LLMSettings(
            model=TEST_MODEL, base_url=TEST_BASE_URL, api_key="test-custom-key", stream=False
        )
    )
    tools = [{"type": "function", "function": {"name": "files", "parameters": {}}}]
    messages = [Message.system("system"), Message.user("列出文件")]
    try:
        first = await llm.ask(messages, tools=tools)
        assert first.tool_calls[0].arguments == {"action": "list"}
        assert first.reasoning == "需要先读取文件。"
        messages += [first.to_message(), Message.tool("report.txt", "custom-call-1", "files")]
        assert (await llm.ask(messages, tools=tools)).content == "已读取文件。"
        bodies = [json.loads(r.content) for r in requests]
        assert all(str(r.url) == TEST_BASE_URL + "/chat/completions" for r in requests)
        assert all(r.headers["authorization"] == "Bearer test-custom-key" for r in requests)
        assert all(b["model"] == TEST_MODEL and b["tools"] == tools for b in bodies)
        assert bodies[1]["messages"][-2]["reasoning_content"] == first.reasoning
        assert bodies[1]["messages"][-1]["tool_call_id"] == "custom-call-1"
    finally:
        await llm.close()


async def test_missing_key_fails_before_network(monkeypatch: pytest.MonkeyPatch):
    """未配置或清除密钥时不能用占位值发出请求。"""
    llm = OpenAIChatLLM(LLMSettings())

    async def forbidden(**kwargs):
        pytest.fail("没有密钥时不能访问模型服务")

    # 没有填写地址时连 SDK 客户端都不创建，防止 SDK 读取环境默认地址。
    assert llm.client is None
    monkeypatch.setattr(chat_mod, "AsyncOpenAI", forbidden)
    try:
        with pytest.raises(ValueError, match="API 密钥"):
            await llm.ask([Message.user("hello")])
    finally:
        await llm.close()


async def test_tools_rejection_does_not_switch_protocol(monkeypatch: pytest.MonkeyPatch):
    """服务端拒绝原生工具后只报错，不用提示词重发同一任务。"""
    llm = OpenAIChatLLM(
        LLMSettings(model=TEST_MODEL, base_url=TEST_BASE_URL, api_key="test-key", stream=False)
    )
    calls = 0

    async def reject(**kwargs):
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", TEST_BASE_URL + "/chat/completions")
        response = httpx.Response(400, request=request)
        raise openai.BadRequestError("tools are not supported", response=response, body=None)

    monkeypatch.setattr(llm.client.chat.completions, "create", reject)
    try:
        with pytest.raises(openai.BadRequestError):
            await llm.ask(
                [Message.user("hello")],
                tools=[{"type": "function", "function": {"name": "echo", "parameters": {}}}],
            )
        assert calls == 1
    finally:
        await llm.close()
