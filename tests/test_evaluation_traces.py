"""使用原有 MockLLM 验证真实工具、权限、取消和 HTTP 导出，不调用模型或操作桌面。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nanomuse.app import NanoMuseApp
from nanomuse.config import Settings
from nanomuse.llm import MockLLM
from nanomuse.schema import Function, LLMResponse, ToolCall
from nanomuse.server import MuseService, create_app
from nanomuse.tracing import current_trace
from nanomuse.ui import HeadlessUI


def settings_for(path: Path) -> Settings:
    """所有数据库、Vault 和文件都留在测试临时目录，不读取个人配置。"""
    return Settings(
        data_dir=path / "data",
        agent={"workspace": path / "workspace"},
        memory={"enabled": False},
        server={"token": "test-token"},
    )


def call(name: str, **arguments: Any) -> ToolCall:
    """通过标准模型工具调用结构进入 Sentinel，禁止测试直接替代工具执行。"""
    return ToolCall(function=Function(name=name, arguments=json.dumps(arguments)))


async def test_trace_keeps_full_redacted_inputs_outputs_and_real_artifact(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    secret = 'test-secret-"must\\never-leak'
    content = "真实长结果" * 250 + secret
    model = MockLLM(
        [
            LLMResponse(
                tool_calls=[call("files", action="write", path="result.txt", content=content)]
            ),
            LLMResponse(content="已完成 " + secret, usage={"total_tokens": 17}),
        ]
    )
    async with NanoMuseApp(settings, HeadlessUI(), model) as app:
        app.vault.set("TRACE_TEST_SECRET", secret)
        await app.run("把长结果保存到文件")
        trace = json.loads(
            (settings.data_dir / "evaluation-traces" / f"{app.agent.last_trace_id}.json").read_text(
                "utf-8"
            )
        )
        assert trace["metadata"]["status"] == "completed"
        assert trace["metadata"]["iterations"] == 2
        assert secret not in json.dumps(trace)
        tool = next(span for span in trace["spans"] if span["name"] == "files")
        assert len(tool["input"]["content"]) > 1000
        assert tool["output"]["decision"] == "allow"
        assert (settings.agent.workspace / "result.txt").read_text("utf-8") == content
        assert any(span["output"].get("usage") == {"total_tokens": 17} for span in trace["spans"])
        assert current_trace() is None


async def test_stopped_model_request_exports_empty_cancelled_trace(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    model = MockLLM()
    entered = asyncio.Event()

    async def wait(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await asyncio.Future()

    # 暂停在真实模型调用边界，证明取消后仍执行 Trace 的 finally 落盘。
    model.ask = wait  # type: ignore[method-assign]
    async with NanoMuseApp(settings, HeadlessUI(), model) as app:
        worker = asyncio.create_task(app.run("等待模型"))
        await asyncio.wait_for(entered.wait(), 2)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        trace = json.loads(
            (settings.data_dir / "evaluation-traces" / f"{app.agent.last_trace_id}.json").read_text(
                "utf-8"
            )
        )
        assert trace["response"] == ""
        assert trace["metadata"]["status"] == "cancelled"
        assert any(span["attributes"].get("status") == "cancelled" for span in trace["spans"])


async def test_explicit_failure_and_step_limit_are_not_completed(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    settings.agent.max_steps = 1
    model = MockLLM(
        [
            LLMResponse(tool_calls=[call("terminate", status="failure", summary="不能完成")]),
            LLMResponse(tool_calls=[call("files", action="list", path=".")]),
            LLMResponse(content="尚未完成，步骤用尽"),
        ]
    )
    async with NanoMuseApp(settings, HeadlessUI(), model) as app:
        for expected in ("failed", "max_steps"):
            await app.run("执行任务")
            trace = json.loads(
                (
                    settings.data_dir / "evaluation-traces" / f"{app.agent.last_trace_id}.json"
                ).read_text("utf-8")
            )
            assert trace["metadata"]["status"] == expected


def test_trace_http_is_authenticated_and_tasks_keep_distinct_ids(tmp_path: Path) -> None:
    settings = settings_for(tmp_path)
    service = MuseService(
        settings, MockLLM([LLMResponse(content="第一条"), LLMResponse(content="第二条")])
    )
    headers = {"Authorization": "Bearer test-token"}
    with TestClient(create_app(settings, service)) as client:
        assert client.get("/api/traces/tr_" + "a" * 32).status_code == 401
        assert client.get("/api/traces/not-valid", headers=headers).status_code == 400
        ids = []
        for text in ("问题一", "问题二"):
            submitted = client.post("/api/threads/main/send", headers=headers, json={"text": text})
            assert submitted.status_code == 200
            trace_id = submitted.json()["trace_id"]
            ids.append(trace_id)
            # 用服务自己的工作任务收束，测试不依赖任意 sleep 或 WebSocket 展示摘要。
            worker = service.threads["main"].worker
            assert worker is not None
            client.portal.call(asyncio.wait_for, worker, 3)
            result = client.get(f"/api/traces/{trace_id}", headers=headers)
            assert result.status_code == 200
            assert result.json()["query"] == text
            assert result.json()["metadata"]["thread_id"] == "main"
        assert ids[0] != ids[1]
