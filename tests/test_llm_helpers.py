"""保留截断参数处理与完整回复重试的行为检查。"""

from nanomuse.schema import Function, Message, ToolCall


def test_cut_off_tool_arguments_go_to_the_provider_as_an_empty_object():
    """A gateway truncated the arguments mid-string; the history must still be accepted
    by a strict endpoint (Ollama answers 400 'invalid tool call arguments' otherwise)."""
    cut = ToolCall(id="c1", function=Function(name="files", arguments='{"action": "write", "con'))
    assert cut.arguments == {"__raw__": '{"action": "write", "con'}
    wire = Message.assistant(tool_calls=[cut]).to_openai()["tool_calls"][0]["function"]
    assert wire == {"name": "files", "arguments": "{}"}
    fine = ToolCall(function=Function(name="files", arguments='{"action": "list"}'))
    assert (
        Message.assistant(tool_calls=[fine]).to_openai()["tool_calls"][0]["function"]["arguments"]
        == '{"action": "list"}'
    )


async def test_ask_complete_tries_again_with_room_when_the_reply_was_cut_off():
    from nanomuse.llm.mock import MockLLM
    from nanomuse.schema import LLMResponse

    # a reasoning model that spent the whole budget thinking, then answered on the retry
    llm = MockLLM(
        [
            LLMResponse(content="", finish_reason="length"),
            LLMResponse(content="[]", finish_reason="stop"),
        ]
    )
    resp = await llm.ask_complete([Message.user("list")], tools=None)
    assert resp.content == "[]"
    assert llm.calls[0]["max_tokens"] is None and llm.calls[1]["max_tokens"] == 16384
    # a complete answer is not asked twice
    llm.script.append(LLMResponse(content="done", finish_reason="stop"))
    assert (await llm.ask_complete([Message.user("x")])).content == "done" and len(llm.calls) == 3
