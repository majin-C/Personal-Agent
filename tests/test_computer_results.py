"""最终电脑截图的真实任务、WebSocket、鉴权下载和历史恢复链路。"""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from nanomuse.config import Settings
from nanomuse.llm import MockLLM
from nanomuse.schema import LLMResponse, ToolResult
from nanomuse.server import MuseService, create_app
from nanomuse.tools.base import BaseTool
from tests.test_lan import authenticate, call, connect, headers, until


class ComputerFrames(BaseTool):
    """隔离电脑输入设备，只模拟工具返回图片；其余 Agent、权限和服务逻辑保持真实。"""

    name: str = "computer_act"
    description: str = "test computer operation"
    frames: list[str]

    async def execute(self, frame: int = 0, **_: Any) -> ToolResult:
        return ToolResult(output="computer step completed", images=[self.frames[frame]])


@pytest.fixture
def screen_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        agent={"workspace": tmp_path / "workspace"},
        memory={"enabled": False},
        server={"token": "lan-test-token", "approval_timeout": 10},
    )


def make_frames(settings: Settings) -> list[Path]:
    """两张不同图片确保结果确实来自最后一步，而非任意一张中间画面。"""
    directory = settings.agent.workspace / "screenshots"
    directory.mkdir(parents=True)
    paths = [directory / "first.png", directory / "last.png"]
    for path, color in zip(paths, ("red", "blue"), strict=True):
        Image.new("RGB", (96, 54), color).save(path)
    return paths


def test_final_screenshot_waits_for_completion_and_survives_restart(screen_settings: Settings):
    first, last = make_frames(screen_settings)
    final_bytes = last.read_bytes()
    model = MockLLM(
        [
            LLMResponse(tool_calls=[call("computer_act", frame=0)]),
            LLMResponse(tool_calls=[call("computer_act", frame=1)]),
            LLMResponse(tool_calls=[call("ask_user", question="操作已结束，要提交结果吗？")]),
            LLMResponse(content="电脑任务完成"),
            LLMResponse(content="普通文字任务完成"),
        ]
    )
    service = MuseService(screen_settings, model)
    service.app.tools.add(ComputerFrames(frames=[str(first), str(last)]))
    with (
        TestClient(create_app(screen_settings, service)) as client,
        connect(client) as phone,
        connect(client) as desktop,
    ):
        authenticate(phone)
        authenticate(desktop)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "电脑操作"})
        until(phone, lambda frame: frame.get("event", {}).get("type") == "question")
        # 中间步骤已经完成，但整轮任务仍在等待回答，不能提前发送截图。
        assert not any(
            e["type"] == "computer_screenshot" for e in service.threads["main"].timeline.events
        )
        client.post("/api/threads/main/send", headers=headers(), json={"text": "提交"})
        event = until(
            phone, lambda frame: frame.get("event", {}).get("type") == "computer_screenshot"
        )["event"]
        until(desktop, lambda frame: frame.get("event", {}).get("id") == event["id"])
        until(phone, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        assert event["width"] == 96 and event["height"] == 54
        assert event["path"].startswith("computer-results/")
        path = "/api/files/" + event["path"]
        assert client.get(path).status_code == 401
        assert client.get(path, headers=headers()).content == final_bytes
        # 真实截图会滚动清理；删除中间图片后，独立结果与历史查看仍然可用。
        first.unlink()
        last.unlink()
        assert client.get(path, headers=headers()).content == final_bytes
        client.post("/api/threads/main/send", headers=headers(), json={"text": "普通任务"})
        until(phone, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        screenshots = [
            e for e in service.threads["main"].timeline.events if e["type"] == "computer_screenshot"
        ]
        assert len(screenshots) == 1
    restored = MuseService(screen_settings, MockLLM())
    with TestClient(create_app(screen_settings, restored)) as client, connect(client) as phone:
        snapshot = authenticate(phone)
        assert any(e["id"] == event["id"] for e in snapshot["threads"][0]["events"])
        assert client.get(path, headers=headers()).content == final_bytes


def test_stopped_task_does_not_publish_or_reuse_screenshot(screen_settings: Settings):
    frames = make_frames(screen_settings)
    service = MuseService(
        screen_settings,
        MockLLM(
            [
                LLMResponse(tool_calls=[call("computer_act")]),
                LLMResponse(tool_calls=[call("ask_user", question="继续吗？")]),
                LLMResponse(content="新的文字任务完成"),
            ]
        ),
    )
    service.app.tools.add(ComputerFrames(frames=[str(path) for path in frames]))
    with TestClient(create_app(screen_settings, service)) as client, connect(client) as phone:
        authenticate(phone)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "执行后停止"})
        until(phone, lambda frame: frame.get("event", {}).get("type") == "question")
        client.post("/api/threads/main/stop", headers=headers())
        until(phone, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        client.post("/api/threads/main/send", headers=headers(), json={"text": "新任务"})
        until(phone, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        assert not any(
            e["type"] == "computer_screenshot" for e in service.threads["main"].timeline.events
        )


@pytest.mark.parametrize("location", ["outside", "private", "missing"])
def test_invalid_screenshot_does_not_escape_workspace_or_break_task(
    screen_settings: Settings, tmp_path: Path, location: str
):
    # 即使工具返回了越界、私有或已清理路径，也不能泄露文件或阻塞下一次任务。
    if location == "outside":
        image = tmp_path / "private.png"
    elif location == "private":
        screen_settings.data_dir = screen_settings.agent.workspace / "private-data"
        image = screen_settings.data_dir / "private.png"
    else:
        image = screen_settings.agent.workspace / "missing.png"
    if location != "missing":
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "red").save(image)
    service = MuseService(
        screen_settings,
        MockLLM(
            [
                LLMResponse(tool_calls=[call("computer_act")]),
                LLMResponse(content="任务完成"),
            ]
        ),
    )
    service.app.tools.add(ComputerFrames(frames=[str(image)]))
    with TestClient(create_app(screen_settings, service)) as client, connect(client) as phone:
        authenticate(phone)
        client.post("/api/threads/main/send", headers=headers(), json={"text": "执行任务"})
        until(phone, lambda frame: frame.get("kind") == "thread" and not frame["thread"]["busy"])
        events = service.threads["main"].timeline.events
        assert not any(e["type"] == "computer_screenshot" for e in events)
        assert any("截图保存失败" in e.get("text", "") for e in events)
        assert not service.threads["main"].busy
