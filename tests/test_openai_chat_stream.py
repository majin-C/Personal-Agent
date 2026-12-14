"""Streaming accumulation in OpenAIChatLLM, using fake SSE chunks (no network)."""

from __future__ import annotations

from types import SimpleNamespace as NS

from nanomuse.config import LLMSettings
from nanomuse.llm.openai_chat import OpenAIChatLLM


def _chunk(content=None, tool_calls=None, finish=None, reasoning=None, usage=None):
    delta = NS(content=content, tool_calls=tool_calls, reasoning_content=reasoning)
    return NS(choices=[NS(delta=delta, finish_reason=finish)], usage=usage, model="m")


def _tc(index, id=None, name=None, arguments=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=arguments))


class _FakeStream:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.closed = False

    async def close(self):
        # SDK 的流支持关闭；替身记录它，验证取消和异常清理。
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.chunks:
            raise StopAsyncIteration
        item = self.chunks.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _llm(chunks) -> OpenAIChatLLM:
    llm = OpenAIChatLLM(
        LLMSettings(model="test-model", base_url="https://model.example/v1", api_key="x")
    )

    async def fake_create(**_):
        return _FakeStream(chunks)

    llm.client.chat.completions.create = fake_create  # type: ignore[method-assign]
    return llm


async def test_reasoning_content_field_and_tool_call_deltas():
    chunks = [
        _chunk(reasoning="thinking..."),
        _chunk("", tool_calls=[_tc(0, id="call_1", name="get_weather", arguments="")]),
        _chunk("", tool_calls=[_tc(0, arguments='{"city":')]),
        _chunk("", tool_calls=[_tc(0, arguments=' "北京"}')]),
        _chunk("", tool_calls=[_tc(1, id="call_2", name="terminate", arguments="{}")]),
        _chunk(None, finish="tool_calls"),
    ]
    resp = await _llm(chunks)._ask_stream({"model": "m", "messages": []}, None)
    assert resp.content is None
    assert resp.reasoning == "thinking..."
    assert [tc.id for tc in resp.tool_calls] == ["call_1", "call_2"]
    assert resp.tool_calls[0].arguments == {"city": "北京"}
    assert resp.finish_reason == "tool_calls"


async def test_reasoning_content_streams_live():
    """on_reasoning_delta sees each reasoning_content chunk as it arrives, in order,
    while the final response still carries the whole reasoning for the fold."""
    chunks = [
        _chunk(reasoning="Hmm, "),
        _chunk(reasoning="let me see."),
        _chunk("answer", finish="stop"),
    ]
    seen: list[str] = []
    resp = await _llm(chunks)._ask_stream({"model": "m", "messages": []}, None, seen.append)
    assert seen == ["Hmm, ", "let me see."]
    assert resp.reasoning == "Hmm, let me see."
    assert resp.content == "answer"


async def test_visible_partial_stream_is_not_retried():
    import openai
    import pytest

    from nanomuse.llm.openai_chat import PartialStreamError

    llm = OpenAIChatLLM(
        LLMSettings(
            model="test-model",
            base_url="https://model.example/v1",
            api_key="x",
            stream=True,
            max_retries=2,
        )
    )
    calls = 0

    async def fake_create(**_):
        nonlocal calls
        calls += 1
        return _FakeStream([_chunk("visible"), openai.APIConnectionError(request=None)])

    llm.client.chat.completions.create = fake_create  # type: ignore[method-assign]
    deltas: list[str] = []
    with pytest.raises(PartialStreamError):
        await llm._send({"model": "m", "messages": []}, deltas.append)
    assert calls == 1 and deltas == ["visible"]


async def test_thinking_shown_live_is_not_retried_but_a_hidden_tool_fragment_is():
    """What the person saw is not shown twice: a stream that broke after live reasoning
    is not retried either. A tool-call fragment nobody saw is: the retry is invisible."""
    import openai
    import pytest

    from nanomuse.llm.openai_chat import PartialStreamError

    llm = OpenAIChatLLM(
        LLMSettings(
            model="test-model",
            base_url="https://model.example/v1",
            api_key="x",
            stream=True,
            max_retries=2,
        )
    )
    calls = 0

    async def fail_after_reasoning(**_):
        nonlocal calls
        calls += 1
        return _FakeStream([_chunk(reasoning="hmm"), openai.APIConnectionError(request=None)])

    llm.client.chat.completions.create = fail_after_reasoning  # type: ignore[method-assign]
    shown: list[str] = []
    with pytest.raises(PartialStreamError):
        await llm._send({"model": "m", "messages": []}, None, shown.append)
    assert calls == 1 and shown == ["hmm"]

    # the same reasoning with nobody displaying it, then a tool fragment: retried, answered
    calls = 0

    async def fail_once_then_answer(**_):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeStream(
                [
                    _chunk(reasoning="hmm"),
                    _chunk(tool_calls=[_tc(0, id="c1", name="ls", arguments="{")]),
                    openai.APIConnectionError(request=None),
                ]
            )
        return _FakeStream([_chunk(content="done", finish="stop")])

    llm.client.chat.completions.create = fail_once_then_answer  # type: ignore[method-assign]
    resp = await llm._send({"model": "m", "messages": []}, None, None)
    assert calls == 2 and resp.content == "done"


async def test_stream_closed_when_cancelled():
    """停止模型读取时应向上传播取消并关闭流，而不是重试请求。"""
    import asyncio

    import pytest

    stream = _FakeStream([asyncio.CancelledError()])
    llm = OpenAIChatLLM(
        LLMSettings(model="test-model", base_url="https://model.example/v1", api_key="x")
    )

    async def create(**_):
        return stream

    llm.client.chat.completions.create = create
    try:
        with pytest.raises(asyncio.CancelledError):
            await llm._ask_stream({"model": "m", "messages": []}, None)
        assert stream.closed
    finally:
        await llm.close()
