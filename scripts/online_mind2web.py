"""在 Windows 本机评测 nanoMuse，导出 Online-Mind2Web v2 轨迹并复用官方 WebJudge。

边界：执行原有 MuseAgent/Sentinel，只向 Agent 提供电脑工具；不读取 DOM，不使用
个人浏览器资料，不把最终回答或模型猜测当作已经执行的动作。评分模型沿用项目配置，
因此必须在报告中注明 Qwen，不能与官方历史 o4-mini 分数直接比较。
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from PIL import Image

from nanomuse.app import NanoMuseApp
from nanomuse.computer.link import ComputerLink
from nanomuse.computer.screen import active_window
from nanomuse.config import Settings, load_settings
from nanomuse.llm import OpenAIChatLLM
from nanomuse.phone.link import DeviceError
from nanomuse.phone.screen import Screen
from nanomuse.schema import Message
from nanomuse.ui import ApprovalDecision, ApprovalRequest, HeadlessUI
from nanomuse.vault import CredentialVault


def save_json(path: Path, payload: Any) -> None:
    """每个任务完成立即原子落盘，停止批次也不会丢失已经得到的真实结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def select_tasks(path: Path, count: int, seed: int) -> list[dict[str, Any]]:
    """只接受官方当前字段，固定排序与随机种子；不兼容旧 Mind2Web 数据。"""
    rows = json.loads(path.read_text("utf-8"))
    if not isinstance(rows, list) or not 1 <= count <= len(rows):
        raise ValueError("任务文件必须为列表，且 count 必须在任务总数范围内")
    seen: set[str] = set()
    for row in rows:
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
            raise ValueError("task_id 必须为安全的官方裸标识，不能包含路径")
        if task_id in seen:
            raise ValueError(f"重复 task_id：{task_id}")
        seen.add(task_id)
        if not isinstance(row["confirmed_task"], str) or not row["confirmed_task"].strip():
            raise ValueError(f"任务指令为空：{task_id}")
        address = urlsplit(row["website"])
        if address.scheme not in {"http", "https"} or not address.hostname:
            raise ValueError(f"任务起始地址无效：{task_id}")
        if type(row["reference_length"]) is not int or row["reference_length"] < 0:
            raise ValueError(f"人工参考长度无效：{task_id}")
    return random.Random(seed).sample(sorted(rows, key=lambda row: row["task_id"]), count)


class BenchmarkUI(HeadlessUI):
    """仅授权本次评测的 Chrome 应用；敏感审批和需要真人的步骤不自动放行。"""

    def __init__(self) -> None:
        super().__init__(approve=False)

    async def ask_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        allowed = request.tool == "computer_app" and request.args.get("app", "").lower() == "chrome"
        self._log("approval", {"tool": request.tool, "approved": allowed})
        return ApprovalDecision(
            approved=allowed,
            scope="conversation" if allowed else "once",
            reason="已授权的 Chrome 评测" if allowed else "评测不自动批准敏感操作",
        )

    async def ask_user(self, question: str) -> str:
        self._log("ask_user", question)
        return "This benchmark is unattended. Report that human input is required and stop."


class RecordingLink(ComputerLink):
    """在原有截图/动作接口边界记录，覆盖外层 Agent 和嵌套电脑操作器的所有动作。"""

    def __init__(self, settings: Any, directory: Path, max_actions: int) -> None:
        super().__init__(settings, shots_dir=directory / "runtime" / "screenshots")
        self.directory = directory
        self.trajectory = directory / "trajectory"
        self.trajectory.mkdir(parents=True, exist_ok=True)
        self.steps: list[dict[str, Any]] = []
        self.max_actions = max_actions
        self.actions = 0
        self.budget_exhausted = False

    def record(self, screen: Screen, action: str, status: str | None = None) -> None:
        """截图是动作执行前的真实帧；缺图直接报错，绝不用其他步骤的图片补齐。"""
        if not screen.image_path or not Path(screen.image_path).is_file():
            raise ValueError("本步骤没有真实截图，不能生成评测轨迹")
        filename = f"{len(self.steps):04d}.png"
        with Image.open(screen.image_path) as source:
            source.convert("RGB").save(self.trajectory / filename, format="PNG")
        step: dict[str, Any] = {
            "step": len(self.steps),
            "screenshot": filename,
            "action": action,
            # 项目不把内部思考作为评测证据；官方 v2 允许显式 null。
            "thought": None,
        }
        if status is not None:
            step["action_status"] = status
        if screen.route.startswith(("https://", "http://")):
            step["url"] = screen.route
        self.steps.append(step)
        save_json(self.directory / "actions.json", self.steps)

    async def act(self, params: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """执行仍由原 ComputerLink 完成；达到总动作预算会取消整次 Agent 任务。"""
        if self.actions >= self.max_actions:
            self.budget_exhausted = True
            raise asyncio.CancelledError("benchmark action budget exhausted")
        if params.get("action") == "open_app":
            raise DeviceError("Benchmark operates the already-open Chrome browser only")
        app, _ = active_window()
        if app.lower() != "chrome":
            raise DeviceError("Chrome is not foreground; refusing to operate another application")
        before = self.last_screen or await self.screen()
        self.actions += 1
        # label 是模型对按钮的猜测，不能混入事实日志；仅保留实际提交给操作器的参数。
        factual = {key: value for key, value in params.items() if key not in {"label", "action"}}
        verb = {
            "click": "CLICK",
            "type": "TYPE",
            "key": "PRESS_KEY",
            "scroll": "SCROLL",
            "move": "HOVER",
            "wait": "WAIT",
            "drag": "DRAG",
            "double_click": "DOUBLE_CLICK",
            "right_click": "RIGHT_CLICK",
            "middle_click": "MIDDLE_CLICK",
        }[str(params["action"])]
        target = f"coords({params['x']}, {params['y']})" if "x" in params else "page"
        description = json.dumps(factual, ensure_ascii=False)
        try:
            result = await super().act(params, timeout)
        except Exception:
            self.record(before, f"{target} -> {verb} -> {description} | FAILED", "FAILED")
            raise
        self.record(before, f"{target} -> {verb} -> {description} | SUCCESS", "SUCCESS")
        return result


def load_credentials(settings: Settings) -> str:
    """只从现有配置/Vault 解析密钥；不复制 Vault 文件，不在报告保存明文密钥。"""
    key = settings.llm.api_key
    if key.startswith("{{vault:"):
        if not settings.vault_file.is_file() or not settings.vault_key_file.is_file():
            raise ValueError("项目 Vault 不存在，请先在 nanoMuse 配置模型密钥")
        key = CredentialVault(settings.vault_file, settings.vault_key_file).resolve(
            key, strict=True
        )
    if not key:
        raise ValueError("尚未配置 nanoMuse 模型密钥")
    return key


def isolated_settings(original: Settings, key: str, directory: Path, max_actions: int) -> Settings:
    """复用 Agent 与权限配置，隔离会话/记忆/工作区，防止任务之间继承答案或浏览状态。"""
    settings = original.model_copy(deep=True)
    settings.data_dir = directory / "runtime" / "data"
    settings.agent.workspace = directory / "runtime" / "workspace"
    settings.agent.extra_roots = []
    settings.sentinel.audit_file = None
    settings.llm.api_key = key
    settings.hands.enabled = True
    settings.browser.enabled = False
    settings.memory.enabled = False
    settings.skills.enabled = False
    settings.mcp.servers = []
    settings.connectors.calendar.enabled = False
    settings.gui.max_steps = max_actions
    settings.agent.instructions += (
        "\nOnline-Mind2Web evaluation: use only screenshots, mouse and keyboard in Chrome. "
        "Start on the already-open task website; do not start from a search engine. "
        "Do not use DOM, accessibility trees, developer tools, JavaScript, shell or external APIs. "
        "Do not open other applications. If blocked by login, CAPTCHA or permissions, report it "
        "and stop. Stop when the requested observable result is achieved; do not invent evidence."
    )
    return settings


class QwenJudge:
    """将已有 Qwen Chat 接口接到官方 WebJudge 的 generate 协议；不重写评分算法。"""

    def __init__(self, settings: Settings, key: str) -> None:
        self.model = settings.llm.model
        self.client = OpenAI(
            api_key=key, base_url=settings.llm.base_url, timeout=settings.llm.timeout, max_retries=2
        )
        self.slots = threading.BoundedSemaphore(2)
        self.usage: list[dict[str, Any]] = []

    def generate(self, messages: list[dict[str, Any]]) -> list[str]:
        # 官方对每张截图发起并行判断；这里只限制 API 并发，不并行控制本机鼠标。
        with self.slots:
            result = self.client.chat.completions.create(
                model=self.model,
                # 上游返回普通字典；只在 SDK 边界声明其原生 Chat 消息类型。
                messages=cast(list[ChatCompletionMessageParam], messages),
                temperature=0,
                max_tokens=4096,
            )
        if result.usage is not None:
            self.usage.append(result.usage.model_dump())
        content = result.choices[0].message.content
        if not content:
            raise ValueError("评分模型返回空文本，不能将其默认为任务失败")
        return [content]


async def judge_task(directory: Path, judge: QwenJudge, source: Path) -> dict[str, Any]:
    """复用上游三阶段 WebJudge；动作日志排除终止回答，避免幻觉答案污染成功判定。"""
    sys.path.insert(0, str(source.resolve()))
    method = importlib.import_module("methods.webjudge_online_mind2web")
    result = json.loads((directory / "result.json").read_text("utf-8"))
    actions = [
        step["action"]
        for step in result["action_history"]
        if not step["action"].startswith("TASK_COMPLETE")
    ]
    images = [
        str(directory / "trajectory" / step["screenshot"]) for step in result["action_history"]
    ]
    messages, _, _, image_records, key_points = await method.WebJudge_Online_Mind2Web_eval(
        result["task"], actions, images, judge, 3
    )
    response = (await asyncio.to_thread(judge.generate, messages))[0]
    match = re.search(r'^\s*Status\s*:\s*["\']?(success|failure)["\']?\s*$', response, re.I | re.M)
    if match is None:
        raise ValueError("评分响应缺少明确的 Status: success/failure，结果保持未评分")
    evaluation = {
        "judge_model": judge.model,
        "method": "official WebJudge_Online_Mind2Web_eval; score_threshold=3",
        "success": match.group(1).lower() == "success",
        "response": response,
        "key_points": key_points,
        "image_records": image_records,
    }
    save_json(directory / "evaluation.json", evaluation)
    return evaluation


async def run_task(
    row: dict[str, Any], settings: Settings, key: str, args: argparse.Namespace
) -> dict[str, Any]:
    """每个案例独立启动 Chrome 资料目录；只关闭本案例启动的进程，不关闭个人浏览器。"""
    directory = args.output / row["task_id"]
    if directory.exists():
        raise ValueError(f"输出任务目录已存在，拒绝覆盖：{directory}")
    directory.mkdir(parents=True)
    local = isolated_settings(settings, key, directory, args.max_actions)
    app = NanoMuseApp(local, BenchmarkUI())
    link = RecordingLink(local.hands, directory, args.max_actions)
    app.computer = link
    # 在现有组合根生成电脑工具，再删除其他工具；Agent 与 Sentinel 仍是项目原对象。
    app.tools.add(*app.computer_tools())
    for tool in list(app.tools):
        if tool.name not in {
            "computer_screen",
            "computer_act",
            "computer_task",
            "terminate",
            "ask_user",
        }:
            app.tools.remove(tool.name)
    started = time.perf_counter()
    browser: subprocess.Popen[bytes] | None = None
    answer, status, error = "", "error", ""
    try:
        browser = subprocess.Popen(
            [
                str(args.chrome),
                f"--user-data-dir={directory / 'runtime' / 'chrome'}",
                "--no-first-run",
                "--no-default-browser-check",
                "--start-maximized",
                "--new-window",
                row["website"],
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        await asyncio.sleep(4)
        first = await link.screen()
        if first.app.lower() != "chrome":
            raise RuntimeError("Chrome 未获得前台焦点，未执行 Agent 动作")
        link.record(first, "page -> WAIT -> Initial browser observation")
        # 指令只包含任务和起始网站，不向 Agent 暴露人工参考步骤或任何评分答案。
        instruction = f"{row['confirmed_task']}\n\nStarting website: {row['website']}"
        answer = await asyncio.wait_for(app.agent.run(instruction, language="en"), args.timeout)
        status = "finished"
    except asyncio.CancelledError:
        if not link.budget_exhausted:
            raise
        status, error = "action_limit", "达到本次评测总动作预算"
    except TimeoutError:
        status, error = "timeout", "达到本次评测任务时间上限"
    except Exception as exc:
        # 使用原有 Vault 脱敏；错误是执行状态，不冒充已经得到的 WebJudge 分数。
        error = app.vault.redact(f"{type(exc).__name__}: {exc}")
    finally:
        try:
            final = await link.screen()
            link.record(final, f"TASK_COMPLETE -> ANSWER: {answer}")
        except Exception as exc:
            error += f"; final screenshot: {type(exc).__name__}"
        save_json(
            directory / "result.json",
            {
                "schema_version": "online-mind2web-v2",
                "task": row["confirmed_task"],
                "task_id": row["task_id"],
                "reference_length": row["reference_length"],
                "agent_final_answer": answer,
                "action_history": link.steps,
            },
        )
        try:
            await app.close()
        finally:
            # 模型连接清理失败也必须关闭本案例拥有的浏览器。
            if browser is not None and browser.poll() is None:
                subprocess.run(
                    ["taskkill", "/PID", str(browser.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
    execution = {
        "task_id": row["task_id"],
        "task": row["confirmed_task"],
        "website": row["website"],
        "execution_status": status,
        "error": error,
        "actions": link.actions,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "success": None,
    }
    save_json(directory / "execution.json", execution)
    return execution


async def main(args: argparse.Namespace) -> None:
    """先做无桌面副作用的模型预检，再顺序执行；评分与执行错误分开统计。"""
    args.output = args.output.resolve()
    settings = load_settings(args.config)
    key = load_credentials(settings)
    tasks = select_tasks(args.tasks, args.count, args.seed)
    if args.output.exists():
        raise ValueError("批次输出目录已存在，请使用新的目录；旧结果不会被覆盖")
    args.output.mkdir(parents=True)
    save_json(
        args.output / "manifest.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "dataset": "osunlp/Online-Mind2Web",
            "dataset_revision": args.revision,
            "seed": args.seed,
            "count": args.count,
            "agent_model": settings.llm.model,
            "judge_model": settings.llm.model,
            "max_actions": args.max_actions,
            "timeout_seconds": args.timeout,
            "tasks": tasks,
            "input": "raw desktop screenshots",
            "actions": "mouse and keyboard",
        },
    )
    # 全部评测共用物理鼠标；已有局域网服务运行时不启动第二套 Agent 争抢电脑。
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", settings.server.port)) == 0:
            raise RuntimeError("nanoMuse 服务正在运行，请先停止服务后再启动独立评测")
    if not (args.webjudge_source / "methods" / "webjudge_online_mind2web.py").is_file():
        raise ValueError("缺少官方 WebJudge 代码，请提供官方仓库的 src 目录")
    preflight = OpenAIChatLLM(
        settings.llm.model_copy(
            update={
                "api_key": key,
                "stream": False,
                "max_retries": 2,
                "timeout": min(settings.llm.timeout, 30),
            }
        )
    )
    try:
        ready = await preflight.ask(
            [Message.user("Reply with READY only.")], max_tokens=settings.llm.max_tokens
        )
        if not ready.content:
            raise ValueError("模型预检返回空文本，尚未操作桌面")
        save_json(args.output / "preflight.json", {"ready": True, "model": settings.llm.model})
    except Exception as exc:
        # 接口不可用时停止整批，不把未执行任务编造成 Agent 失败。
        save_json(
            args.output / "preflight.json",
            {
                "ready": False,
                "model": settings.llm.model,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
    finally:
        await preflight.close()
    judge = QwenJudge(settings, key)
    results: list[dict[str, Any]] = []
    try:
        for index, row in enumerate(tasks, 1):
            print(f"[{index}/{len(tasks)}] {row['confirmed_task']}", flush=True)
            execution = await run_task(row, settings, key, args)
            results.append(execution)
            save_json(args.output / "summary.json", results)
            try:
                evaluation = await judge_task(
                    args.output / row["task_id"], judge, args.webjudge_source
                )
                execution["success"] = evaluation["success"]
            except Exception as exc:
                execution["judge_error"] = f"{type(exc).__name__}: {exc}"
            save_json(args.output / "summary.json", results)
            print(
                f"execution={execution['execution_status']} success={execution['success']}",
                flush=True,
            )
    finally:
        judge.client.close()
        scored = [item for item in results if item["success"] is not None]
        save_json(
            args.output / "report.json",
            {
                "planned": len(tasks),
                "executed": len(results),
                "scored": len(scored),
                "successes": sum(item["success"] is True for item in scored),
                "success_rate": (sum(item["success"] is True for item in results) / len(tasks))
                if len(scored) == len(tasks)
                else None,
                "judge_model": settings.llm.model,
                "judge_usage": judge.usage,
                "results": results,
            },
        )


def parser() -> argparse.ArgumentParser:
    """参数只覆盖本次评测，不增加应用配置层，不修改用户的模型或权限设置。"""
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--config", type=Path, default=Path("config/config.toml"))
    command.add_argument("--tasks", type=Path, required=True)
    command.add_argument("--revision", required=True, help="官方任务快照的仓库版本标识")
    command.add_argument("--webjudge-source", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument(
        "--chrome",
        type=Path,
        default=Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe",
    )
    command.add_argument("--count", type=int, default=5)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--max-actions", type=int, default=30)
    command.add_argument("--timeout", type=float, default=600)
    return command


if __name__ == "__main__":
    arguments = parser().parse_args()
    if os.name != "nt" or not arguments.chrome.is_file():
        raise SystemExit("本运行器需要 Windows 和已安装的 Google Chrome")
    if arguments.max_actions < 1 or arguments.timeout <= 0:
        raise SystemExit("动作预算和时间上限必须大于零")
    asyncio.run(main(arguments))
