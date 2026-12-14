"""检查评测证据的对应关系和权限边界；所有模型及桌面调用均使用 Mock。"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from nanomuse.computer.link import ComputerLink
from nanomuse.config import HandsSettings, Settings
from nanomuse.phone.link import DeviceError
from nanomuse.phone.screen import Screen
from nanomuse.schema import RiskLevel
from nanomuse.ui import ApprovalRequest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "online_mind2web.py"
SPEC = importlib.util.spec_from_file_location("mind2web_runner", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def task_file(tmp_path: Path) -> Path:
    """构造独立的官方字段样例，不以真实评测任务内容充当单元测试答案。"""
    path = tmp_path / "tasks.json"
    rows = [
        {
            "task_id": f"task_{i}",
            "confirmed_task": f"Task {i}",
            "website": "https://example.com/",
            "reference_length": i,
        }
        for i in range(10)
    ]
    runner.save_json(path, rows)
    return path


def test_selection_is_deterministic_and_not_prefix(tmp_path: Path) -> None:
    """固定抽样应可复现，并保留人工参考长度而非替换成 Agent 步数。"""
    path = task_file(tmp_path)
    selected = runner.select_tasks(path, 5, 42)
    assert selected == runner.select_tasks(path, 5, 42)
    assert len({row["task_id"] for row in selected}) == 5
    assert selected != json.loads(path.read_text("utf-8"))[:5]
    assert all(row["reference_length"] == int(row["task_id"].split("_")[1]) for row in selected)


@pytest.mark.parametrize("invalid", ["../escape", "/absolute", "tasks/id"])
def test_task_ids_cannot_escape_output(tmp_path: Path, invalid: str) -> None:
    """任务 ID 会成为目录名，拒绝路径穿越而非静默清理成另一个任务。"""
    path = task_file(tmp_path)
    rows = json.loads(path.read_text("utf-8"))
    rows[0]["task_id"] = invalid
    runner.save_json(path, rows)
    with pytest.raises(ValueError, match="task_id"):
        runner.select_tasks(path, 5, 42)


def test_duplicate_tasks_are_rejected(tmp_path: Path) -> None:
    """重复 ID 不能覆盖已执行任务，也不能被当成两个独立样本。"""
    path = task_file(tmp_path)
    rows = json.loads(path.read_text("utf-8"))
    rows[1]["task_id"] = rows[0]["task_id"]
    runner.save_json(path, rows)
    with pytest.raises(ValueError, match="重复"):
        runner.select_tasks(path, 5, 42)


def recording_link(tmp_path: Path) -> tuple[object, Screen]:
    """屏幕尺寸、前台窗口及动作均由测试提供，不读取真实桌面。"""
    source = tmp_path / "before.png"
    Image.new("RGB", (4, 4), "red").save(source)
    screen = Screen(app="chrome", image_path=str(source), width=4, height=4)
    with patch.object(ComputerLink, "_initial_size", return_value=(4, 4)):
        link = runner.RecordingLink(HandsSettings(), tmp_path / "case", 1)
    link.last_screen = screen
    return link, screen


async def test_action_keeps_its_pre_action_screenshot(tmp_path: Path) -> None:
    """操作返回新截图后，日志仍必须引用操作前那一帧，不得前后错位。"""
    link, _ = recording_link(tmp_path)
    with patch.object(runner, "active_window", return_value=("chrome", "Test")):
        with patch.object(ComputerLink, "act", new=AsyncMock(return_value={"looked": True})):
            await link.act({"action": "click", "x": 1, "y": 2, "label": "invented label"})
    step = link.steps[0]
    assert "invented label" not in step["action"]
    assert step["thought"] is None
    assert step["step"] == 0
    with Image.open(link.trajectory / step["screenshot"]) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert "url" not in step  # 桌面没有 URL 证据时不能继承或编造起始地址。


async def test_action_budget_cancels_before_touching_desktop(tmp_path: Path) -> None:
    """总动作预算必须跨电脑子任务生效，不能在每次子任务调用时重新计数。"""
    link, _ = recording_link(tmp_path)
    link.actions = 1
    with patch.object(ComputerLink, "act", new=AsyncMock()) as hands:
        with pytest.raises(asyncio.CancelledError):
            await link.act({"action": "click", "x": 1, "y": 1})
    hands.assert_not_called()
    assert link.budget_exhausted


async def test_other_application_is_not_operated(tmp_path: Path) -> None:
    """前台切换到其他程序时停止操作，不能把基准点击落到用户其他窗口。"""
    link, _ = recording_link(tmp_path)
    with patch.object(runner, "active_window", return_value=("notepad", "Test")):
        with patch.object(ComputerLink, "act", new=AsyncMock()) as hands:
            with pytest.raises(DeviceError, match="foreground"):
                await link.act({"action": "click", "x": 1, "y": 1})
    hands.assert_not_called()


async def test_missing_screenshot_is_not_replaced(tmp_path: Path) -> None:
    """缺少图片直接报错，避免导出看似完整但证据对不上的轨迹。"""
    link, _ = recording_link(tmp_path)
    with pytest.raises(ValueError, match="截图"):
        link.record(Screen(), "page -> WAIT -> Observation")
    assert link.steps == []


async def test_permissions_do_not_auto_approve_sensitive_actions() -> None:
    """仅 Chrome 应用使用获得许可；支付等敏感工具审批仍被拒绝。"""
    ui = runner.BenchmarkUI()
    normal = ApprovalRequest(
        tool="computer_app", args={"app": "chrome"}, summary="Chrome", risk=RiskLevel.MODERATE
    )
    sensitive = ApprovalRequest(
        tool="computer_act", args={"label": "Pay now"}, summary="Payment", risk=RiskLevel.SENSITIVE
    )
    assert (await ui.ask_approval(normal)).approved
    assert not (await ui.ask_approval(sensitive)).approved


def test_settings_are_isolated_without_modifying_original(tmp_path: Path) -> None:
    """批次不改用户设置，不复用私人记忆、工作区和浏览器状态。"""
    original = Settings()
    isolated = runner.isolated_settings(original, "test-key", tmp_path, 30)
    assert original.llm.api_key == ""
    assert isolated.agent.workspace.is_relative_to(tmp_path)
    assert isolated.data_dir.is_relative_to(tmp_path)
    assert isolated.sentinel.mode == original.sentinel.mode
    assert not isolated.memory.enabled


async def test_judge_excludes_agent_answer_from_factual_actions(tmp_path: Path) -> None:
    """官方评分器能读取最终截图，但不能把 Agent 自称成功当成已经执行的动作。"""
    runner.save_json(
        tmp_path / "result.json",
        {
            "task": "Task",
            "action_history": [
                {"action": "page -> CLICK -> x | SUCCESS", "screenshot": "0000.png"},
                {"action": "TASK_COMPLETE -> ANSWER: success", "screenshot": "0001.png"},
            ],
        },
    )
    method = AsyncMock(return_value=([], "", "", [], "points"))
    fake_module = SimpleNamespace(WebJudge_Online_Mind2Web_eval=method)
    judge = SimpleNamespace(model="mock", generate=lambda messages: ['Status: "success"'])
    with patch.object(runner.importlib, "import_module", return_value=fake_module):
        evaluation = await runner.judge_task(tmp_path, judge, tmp_path)
    assert evaluation["success"] is True
    assert method.call_args.args[1] == ["page -> CLICK -> x | SUCCESS"]
    assert len(method.call_args.args[2]) == 2


async def test_invalid_judge_output_stays_unscored(tmp_path: Path) -> None:
    """格式错误与任务失败分开；不能通过默认零分伪造有效的成功率分母。"""
    runner.save_json(tmp_path / "result.json", {"task": "Task", "action_history": []})
    method = SimpleNamespace(
        WebJudge_Online_Mind2Web_eval=AsyncMock(return_value=([], "", "", [], ""))
    )
    judge = SimpleNamespace(model="mock", generate=lambda messages: ["uncertain"])
    with patch.object(runner.importlib, "import_module", return_value=method):
        with pytest.raises(ValueError, match="Status"):
            await runner.judge_task(tmp_path, judge, tmp_path)
    assert not (tmp_path / "evaluation.json").exists()


async def test_failed_preflight_never_launches_browser_or_fakes_results(tmp_path: Path) -> None:
    """连接失败只能生成预检失败记录，不能操作桌面或捏造五条任务的失败分数。"""
    settings = Settings()
    settings.llm.api_key = "mock-key"
    source = tmp_path / "official"
    (source / "methods").mkdir(parents=True)
    (source / "methods" / "webjudge_online_mind2web.py").write_text(
        "# 测试中永不导入本占位文件。\n", encoding="utf-8"
    )
    args = SimpleNamespace(
        output=tmp_path / "run",
        config=None,
        tasks=task_file(tmp_path),
        count=5,
        seed=42,
        revision="fixture",
        max_actions=30,
        timeout=600,
        webjudge_source=source,
    )
    preflight = SimpleNamespace(
        ask=AsyncMock(side_effect=RuntimeError("offline")), close=AsyncMock()
    )
    with patch.object(runner, "load_settings", return_value=settings):
        with patch.object(runner.socket, "socket") as connection:
            connection.return_value.__enter__.return_value.connect_ex.return_value = 1
            with patch.object(runner, "OpenAIChatLLM", return_value=preflight):
                with patch.object(runner.subprocess, "Popen") as chrome:
                    with pytest.raises(RuntimeError, match="offline"):
                        await runner.main(args)
    chrome.assert_not_called()
    preflight.close.assert_awaited_once()
    assert json.loads((args.output / "preflight.json").read_text("utf-8"))["ready"] is False
    assert not (args.output / "summary.json").exists()
    assert not (args.output / "report.json").exists()
