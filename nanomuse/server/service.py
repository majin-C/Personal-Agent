"""局域网会话服务：复用原有 Agent、工具和 Sentinel，管理本机任务生命周期。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
from dataclasses import dataclass, field
from typing import Any

from nanomuse import __version__
from nanomuse.agent import MuseAgent
from nanomuse.app import NanoMuseApp
from nanomuse.config import (
    LLMSettings,
    Settings,
    apply_app_settings,
    load_app_settings,
    save_app_settings,
)
from nanomuse.llm import BaseLLM
from nanomuse.logger import logger
from nanomuse.reminders.context import ScheduledRun, current_schedule
from nanomuse.server.events import MAIN_THREAD, EventBus, Timeline, new_id, now_iso
from nanomuse.server.scheduler import Scheduler
from nanomuse.server.webui import WebUI, current_thread
from nanomuse.server.wecom import WeComRuntime
from nanomuse.tools.browser import Browser
from nanomuse.tracing import TRACE_ID, new_trace_id


@dataclass
class Thread:
    """会话保有独立上下文，同一会话只允许一个正在执行的任务。"""

    id: str
    title: str
    timeline: Timeline
    agent: MuseAgent
    busy: bool = False
    worker: asyncio.Task[tuple[str, str]] | None = None
    updated_at: str = field(default_factory=now_iso)
    background: str = ""
    # 当前/最近一次任务的标识；与会话 ID 分开，连续追问不会串入另一个评测案例。
    trace_id: str = ""

    def meta(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "busy": self.busy,
            "updated_at": self.updated_at,
            "background": self.background,
            "trace_id": self.trace_id,
        }


class MuseService:
    """HTTP 和 WebSocket 共用的本机服务，没有账号、中继或跨设备同步依赖。"""

    def __init__(self, settings: Settings, llm: BaseLLM | None = None):
        settings.ensure_dirs()
        self.settings = settings
        self.data_dir = settings.data_dir
        # 网页保存的模型设置复用 TOML 校验逻辑，密钥只写入现有 vault。
        self.saved = load_app_settings(self.data_dir)
        apply_app_settings(settings, self.saved)
        self.threads_dir = self.data_dir / "threads"
        self.threads_dir.mkdir(parents=True, exist_ok=True)
        self.threads: dict[str, Thread] = {}
        self.bus = EventBus()
        self.ui = WebUI(
            self.bus,
            self.timeline,
            approval_timeout=settings.server.approval_timeout,
            show_thinking=settings.agent.show_thinking,
            workspace=settings.agent.workspace.resolve(),
            exclude=(self.data_dir,),
        )
        self.ui._timelines_provider = lambda: [(t.id, t.timeline) for t in self.threads.values()]
        self.app = NanoMuseApp(settings, ui=self.ui, llm=llm, session_id="lan")
        self.app.holds.thread_of = current_thread.get
        browser = self.app.tools.get("browser")
        if isinstance(browser, Browser):
            browser.on_frame = self.ui.on_browser_frame
        self.token = self._load_token()
        self.started = False
        self._load_threads()
        # 环境变量中的机器人密钥也进入 Vault，使连接错误和日志统一脱敏。
        if settings.wecom.secret and not self.app.vault.has_placeholders(settings.wecom.secret):
            self.app.vault.set("WECOM_SECRET", settings.wecom.secret)
            settings.wecom.secret = "{{vault:WECOM_SECRET}}"
        self.wecom = WeComRuntime(self)
        self.scheduler = Scheduler(self)
        self.stopping = False
        # 未接入的推送触发器不再向模型宣称可用，轮询条件统一通过日程 watch 执行。
        self.app.tools.remove("triggers")

    def _load_token(self) -> str:
        """访问令牌跨重启保持一致，不出现在状态响应中。"""
        if not self.settings.server.auth:
            return ""
        if self.settings.server.token:
            return self.settings.server.token
        path = self.data_dir / "server_token"
        if path.exists():
            return path.read_text("utf-8").strip()
        token = secrets.token_urlsafe(32)
        path.write_text(token, encoding="utf-8")
        return token

    async def start(self) -> None:
        await self.app.start()
        await self.wecom.start()
        await self.scheduler.start()
        self.started = True

    async def stop(self) -> None:
        """先等待任务取消，再关闭模型和工具，避免任务访问已关闭的连接。"""
        self.stopping = True
        # 停止派发后再取消工作任务，防止退出过程中又领取新的到期日程。
        await self.scheduler.stop()
        workers = [t.worker for t in self.threads.values() if t.worker and not t.worker.done()]
        for thread in self.threads.values():
            self.stop_thread(thread.id)
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        await self.wecom.stop()
        for thread in self.threads.values():
            thread.timeline.flush()
        self._save_index()
        await self.app.close()
        self.started = False

    def _make_thread(self, thread_id: str, title: str) -> Thread:
        timeline = Timeline(thread_id, self.threads_dir / f"{thread_id}.json")
        # 重启后的旧审批没有对应的等待者，必须标为失效而非继续显示待确认。
        for event in timeline.events:
            if event.get("status") in ("pending", "running", "live"):
                timeline.update(event["id"], status="interrupted")
        session = self.threads_dir / f"{thread_id}.session.json"
        agent = MuseAgent(
            settings=self.settings,
            llm=self.app.llm,
            tools=self.app.tools,
            sentinel=self.app.sentinel,
            ui=self.ui,
            audit=self.app.audit,
            memory=self.app.memory,
            goals=self.app.goals,
            calendar=self.app.calendar,
            skills=self.app.skills,
            session_file=session,
            conversation_id=thread_id,
        )
        if session.exists():
            agent.load_session(session)
        thread = Thread(thread_id, title, timeline, agent)
        self.threads[thread_id] = thread
        return thread

    def _load_threads(self) -> None:
        path = self.threads_dir / "index.json"
        if path.exists():
            for row in json.loads(path.read_text("utf-8")):
                self._make_thread(row["id"], row["title"])
        if MAIN_THREAD not in self.threads:
            self._make_thread(MAIN_THREAD, "主会话")
        self._save_index()

    def _save_index(self) -> None:
        # 原子替换会话索引，防止异常退出留下半份 JSON。
        path = self.threads_dir / "index.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps([t.meta() for t in self.threads.values()], ensure_ascii=False), "utf-8"
        )
        temporary.replace(path)

    def timeline(self, thread_id: str) -> Timeline:
        return self.threads[thread_id].timeline

    def create_thread(self, title: str = "") -> Thread:
        thread = self._make_thread(new_id("chat"), title.strip() or "新会话")
        self._save_index()
        self.bus.publish({"kind": "thread", "thread": thread.meta()})
        return thread

    def settings_view(self) -> dict[str, Any]:
        """只返回界面必需信息，不返回 API key 和 vault 占位符。"""
        s = self.settings
        key = self.app.vault.resolve(s.llm.api_key, strict=False)
        return {
            "version": __version__,
            "name": s.agent.name,
            "model": s.llm.model,
            "base_url": s.llm.base_url or "",
            # 接入地址和模型名称同样必需，避免只保存过密钥就误显示“已配置”。
            "ready": bool(s.llm.model and s.llm.base_url and key)
            and not self.app.vault.has_placeholders(key),
            "hands": s.hands.enabled,
            "workspace": str(s.agent.workspace),
        }

    def state(self) -> dict[str, Any]:
        return {
            "wecom": self.wecom.view(),
            "schedules": self.scheduler.view(),
            "settings": self.settings_view(),
            "threads": [{**t.meta(), "events": t.timeline.tail()} for t in self.threads.values()],
            "status": dict(self.ui.status),
        }

    def send(self, thread_id: str, text: str, language: str = "zh") -> dict[str, Any]:
        """追问回答交还给等待中的 Agent，普通任务只在会话空闲时启动。"""
        if self.stopping:
            raise ValueError("后台正在关闭")
        text = text.strip()
        if not text:
            raise ValueError("任务内容不能为空")
        thread = self.threads[thread_id]
        if self.ui.has_pending_question(thread_id):
            event = self.ui.emit({"type": "user", "text": text, "thread": thread_id})
            self.ui.answer_question(thread_id, text)
            return event
        # 所有会话共享同一台电脑、工具和权限门；串行执行可避免跨会话审批与桌面操作交错。
        if any(item.busy for item in self.threads.values()):
            raise ValueError("这台电脑仍有任务在执行，请等待完成或先停止")
        trace_id = new_trace_id()
        event = self.ui.emit(
            {"type": "user", "text": text, "thread": thread_id, "trace_id": trace_id}
        )
        self._start_run(thread, text, language, trace_id)
        return event

    def start_scheduled(self, thread_id: str, text: str, execution: ScheduledRun) -> None:
        """后台派发与网页任务共用占用、停止和最终结算。"""
        self._start_run(self.threads[thread_id], text, "zh", new_trace_id(), execution)

    def _start_run(
        self,
        thread: Thread,
        text: str,
        language: str,
        trace_id: str,
        execution: ScheduledRun | None = None,
    ) -> None:
        thread.trace_id = trace_id
        thread.busy = True
        thread.background = execution.reminder_id if execution else ""
        thread.updated_at = now_iso()
        worker = asyncio.create_task(self._run(thread, text, language, execution))
        thread.worker = worker
        # 协程尚未获得执行机会时也可以被取消。完成回调在这条路径仍会运行。
        worker.add_done_callback(lambda done: self._finish_run(thread, done, execution))
        self.bus.publish({"kind": "thread", "thread": thread.meta()})

    async def _run(
        self, thread: Thread, text: str, language: str, execution: ScheduledRun | None
    ) -> tuple[str, str]:
        """执行当前轮并返回真实结果；任务终态由完成回调统一发布。"""
        context = current_thread.set(thread.id)
        schedule_context = current_schedule.set(execution)
        try:
            self.ui.begin_run(
                thread.id, background=f"日程 {execution.reminder_id}" if execution else None
            )
            self.ui.set_status("working", "", thread.id)
            thread.agent.llm = self.app.llm
            final = await thread.agent.run(text, language=language, trace_id=thread.trace_id)
            if final and final != self.ui.last_assistant_text.get(thread.id) and execution is None:
                self.ui.emit({"type": "assistant", "text": final, "thread": thread.id})
            # Agent 返回预算或循环停止原因时，函数也会正常返回。
            return ("done" if thread.agent.last_status == "completed" else "failed"), final or ""
        except Exception as exc:  # noqa: BLE001
            logger.exception("LAN task failed: {}", thread.id)
            result = self.app.vault.redact(str(exc))
            self.ui.emit({"type": "notice", "level": "error", "text": result, "thread": thread.id})
            return "failed", result
        finally:
            current_schedule.reset(schedule_context)
            current_thread.reset(context)

    def _finish_run(
        self, thread: Thread, worker: asyncio.Task[tuple[str, str]], execution: ScheduledRun | None
    ) -> None:
        """关闭本轮界面状态并结算对应的日程执行记录。"""
        if thread.worker is not worker:
            return
        try:
            if worker.cancelled():
                outcome = "interrupted" if self.stopping else "stopped"
                result = "日程执行因后台关闭而中断。" if self.stopping else "任务已停止。"
                self.ui.emit({"type": "notice", "text": "任务已停止。", "thread": thread.id})
            else:
                outcome, result = worker.result()
            self._settle_cards(thread)
            # 只有任务正常完成时才发布本轮最终截图。
            image = self.ui.end_run(thread.id, completed=outcome == "done")
            if execution is not None:
                self.scheduler.finished(execution, result, outcome, image or "")
        finally:
            # 即使日程结算或索引持久化报错，也应释放全局任务占用、唤醒调度器。
            thread.busy = False
            thread.background = ""
            thread.updated_at = now_iso()
            self.ui.set_status("idle", "", thread.id)
            try:
                self._save_index()
            finally:
                self.bus.publish({"kind": "thread", "thread": thread.meta()})
                self.scheduler.changed()

    def evaluation_trace(self, trace_id: str) -> dict[str, Any] | None:
        """只按合法任务 ID 读取完整脱敏记录，调用方由 HTTP 层统一鉴权。"""
        if not TRACE_ID.fullmatch(trace_id):
            raise ValueError("invalid trace id")
        path = self.data_dir / "evaluation-traces" / f"{trace_id}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _settle_cards(self, thread: Thread) -> None:
        """结束任务时关闭未决卡片，让所有连接的浏览器显示一致状态。"""
        for event in thread.timeline.events:
            if event.get("type") in ("approval", "question") and event.get("status") == "pending":
                self.ui.patch(thread.id, event["id"], status="cancelled")
            elif event.get("type") == "tool" and event.get("status") == "running":
                # 取消可能发生在工具结果回调之前，不能让网页保留永远“执行中”的记录。
                self.ui.patch(thread.id, event["id"], status="cancelled", output="任务已停止。")
        for hold in self.app.holds.active(thread.id):
            self.app.holds.done(hold.id)

    def stop_thread(self, thread_id: str) -> bool:
        thread = self.threads[thread_id]
        if not thread.worker or thread.worker.done():
            return False
        thread.worker.cancel()
        return True

    def decide(self, approval_id: str, approved: bool, scope: str = "once") -> bool:
        return self.ui.resolve_approval(approval_id, approved, scope)

    async def configure_wecom(self, enabled: bool, bot_id: str, secret: str | None) -> None:
        """空闲时保存机器人设置，凭据加密；更换机器人后必须重新确认配对。"""
        if any(thread.busy for thread in self.threads.values()):
            raise ValueError("请先停止正在执行的任务，再修改企业微信设置")
        candidate = self.settings.wecom.model_copy(
            update={"enabled": enabled, "bot_id": bot_id.strip()}
        )
        changed = candidate.bot_id != self.settings.wecom.bot_id
        if changed and secret is None:
            raise ValueError("更换 Bot ID 时请同时填写新的 Secret")
        value = self.wecom.secret() if secret is None else secret.strip()
        if enabled and (not candidate.bot_id or not value):
            raise ValueError("启用企业微信需要 Bot ID 和 Secret")
        self.app.vault.set("WECOM_SECRET", value)
        candidate.secret = "{{vault:WECOM_SECRET}}" if value else ""
        self.settings.wecom = candidate
        self.saved["wecom"] = candidate.model_dump()
        save_app_settings(self.data_dir, self.saved)
        if changed:
            self.wecom.clear_bindings()
        await self.wecom.reconnect()

    async def configure_model(self, model: str, base_url: str, key: str | None) -> None:
        """空闲时替换模型，先校验再保存，旧客户端最后关闭。"""
        if any(t.busy for t in self.threads.values()):
            raise ValueError("请先停止正在执行的任务，再修改模型")
        # 先完整校验可编辑参数，再触碰 Vault；无效地址不能覆盖原有配置或密钥。
        candidate = LLMSettings.model_validate(
            {**self.settings.llm.model_dump(), "model": model, "base_url": base_url}
        )
        if not candidate.model or not candidate.base_url:
            raise ValueError("模型名称和 API 地址不能为空")
        if key is not None:
            # 直接调用 HTTP 接口也按表单规则清理首尾空白，空白密钥等同明确清除。
            key = key.strip()
            self.app.vault.set("LLM_API_KEY", key)
            candidate.api_key = "{{vault:LLM_API_KEY}}" if key else ""
        elif candidate.api_key and not self.app.vault.has_placeholders(candidate.api_key):
            # 环境变量或 TOML 中的明文密钥也先转存 vault，避免网页保存设置时泄露。
            self.app.vault.set("LLM_API_KEY", candidate.api_key)
            candidate.api_key = "{{vault:LLM_API_KEY}}"
        self.settings.llm = candidate
        old = self.app.llm
        self.app.llm = self.app.make_llm()
        self.app.agent.llm = self.app.llm
        # 只持久化用户可编辑的三项；密钥字段保存 Vault 引用，响应中不返回该引用。
        self.saved["llm"] = {
            "model": candidate.model,
            "base_url": candidate.base_url,
            "api_key": candidate.api_key,
        }
        save_app_settings(self.data_dir, self.saved)
        for thread in self.threads.values():
            thread.agent.llm = self.app.llm
        # 电脑操作器也缓存客户端，任何接入参数变更都要清理，避免继续请求旧模型或地址。
        await self.app.close_gui_llms()
        with contextlib.suppress(Exception):
            await old.close()
        self.bus.publish({"kind": "settings", "settings": self.settings_view()})
