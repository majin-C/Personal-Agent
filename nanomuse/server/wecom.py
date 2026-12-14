"""企业微信配对、任务路由和通知，所有执行仍通过现有 MuseService 与 Sentinel。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from nanomuse.channels.wecom import WeComClient, WeComMessage
from nanomuse.logger import logger
from nanomuse.server.events import new_id

if TYPE_CHECKING:
    from nanomuse.server.service import MuseService


class Binding(BaseModel):
    """授权同时绑定会话和发送者，群聊中的其他成员不能继承电脑操作权限。"""

    id: str
    chat_id: str
    sender_id: str
    thread_id: str


@dataclass
class PairRequest:
    code: str
    chat_id: str
    sender_id: str
    expires: float


@dataclass
class RunNotice:
    """每轮只通知最终结果，网页的流式文字不会逐条触发手机通知。"""

    targets: list[str]
    text: str = "任务已结束。"
    image: str = ""
    approvals: set[str] = field(default_factory=set)
    scheduled: bool = False


class WeComRuntime:
    def __init__(self, service: MuseService):
        self.service = service
        self.path = service.data_dir / "wecom-bindings.json"
        self.bindings: dict[str, Binding] = {}
        self.notify_id = ""
        if self.path.exists():
            saved = json.loads(self.path.read_text("utf-8"))
            self.bindings = {
                item.id: item for row in saved["bindings"] if (item := Binding.model_validate(row))
            }
            self.notify_id = str(saved["notify_id"])
        self.pending: OrderedDict[str, PairRequest] = OrderedDict()
        self.runs: dict[str, RunNotice] = {}
        self.approvals: dict[str, set[str]] = {}
        self.questions: dict[str, str] = {}
        self.state = "off"
        self.detail = ""
        self.client = WeComClient(self.receive, self.set_status)
        self._queue: asyncio.Queue[dict[str, Any]] | None = None
        self._pump_task: asyncio.Task[None] | None = None
        self._connect_task: asyncio.Task[None] | None = None
        self._inbound_lock = asyncio.Lock()

    def secret(self) -> str:
        """在实际连接前解析 Vault 引用，不把凭据返回给网页或放入模型上下文。"""
        secret = self.service.settings.wecom.secret
        if self.service.app.vault.has_placeholders(secret):
            secret = self.service.app.vault.resolve(secret, strict=False)
            if self.service.app.vault.has_placeholders(secret):
                return ""
        return secret

    def view(self) -> dict[str, Any]:
        settings = self.service.settings.wecom
        return {
            "enabled": settings.enabled,
            "bot_id": settings.bot_id,
            "secret_set": bool(self.secret()),
            "state": self.state,
            "detail": self.detail,
            "bindings": [item.model_dump() for item in self.bindings.values()],
            "notify_id": self.notify_id,
        }

    def set_status(self, state: str, detail: str = "") -> None:
        self.state = state
        self.detail = self.service.app.vault.redact(detail)[:300]
        self.service.bus.publish({"kind": "wecom", "wecom": self.view()})

    def _save(self) -> None:
        """原子替换授权文件；配对码只在内存中短期保留，不作为永久访问凭据。"""
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "bindings": [item.model_dump() for item in self.bindings.values()],
                    "notify_id": self.notify_id,
                },
                ensure_ascii=False,
                indent=2,
            ),
            "utf-8",
        )
        temporary.replace(self.path)
        self.set_status(self.state, self.detail)

    async def start(self) -> None:
        # 企业微信只消费任务边界和可转发的卡片；文本流与状态广播不能挤掉这些通知。
        self._queue = self.service.bus.subscribe(
            accepts=lambda packet: self.service.settings.wecom.enabled
            and (
                packet["kind"] == "thread"
                or (
                    packet["kind"] == "event"
                    and packet["event"]["type"]
                    in ("assistant", "notice", "computer_screenshot", "approval", "question")
                )
            )
        )
        self._pump_task = asyncio.create_task(self._pump())
        await self.reconnect()

    async def reconnect(self) -> None:
        """配置变化时替换连接；网络或认证故障只影响企业微信，不阻止网页后台启动。"""
        if self._connect_task is not None:
            self._connect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._connect_task
        with contextlib.suppress(Exception):
            await self.client.stop()
        self.client = WeComClient(self.receive, self.set_status)
        self.pending.clear()
        if not self.service.settings.wecom.enabled:
            self.set_status("off")
            return
        if not self.service.settings.wecom.bot_id or not self.secret():
            self.set_status("unconfigured", "请填写 Bot ID 和 Secret")
            return
        self.set_status("connecting")
        self._connect_task = asyncio.create_task(self._connect())

    async def _connect(self) -> None:
        try:
            await self.client.start(self.service.settings.wecom.bot_id, self.secret())
        except ModuleNotFoundError:
            self.set_status("error", '请先安装企业微信依赖：pip install -e ".[wecom]"')
        except Exception as exc:  # noqa: BLE001
            # 认证超时或初次连接失败后释放 SDK 资源，避免残留连接稍后误报为已连接。
            with contextlib.suppress(Exception):
                await self.client.stop()
            self.set_status("error", str(exc))
            logger.warning("WeCom connection failed: {}", self.detail)

    async def stop(self) -> None:
        if self._connect_task is not None:
            self._connect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._connect_task
        with contextlib.suppress(Exception):
            await self.client.stop()
        if self._pump_task is not None:
            self._pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._pump_task
        if self._queue is not None:
            self.service.bus.unsubscribe(self._queue)

    def pair(self, code: str, notify: bool) -> Binding:
        """只有带网页访问令牌的接口可以确认配对，企业微信消息不能自行授权。"""
        request = self.pending.get(code)
        if request is None or request.expires <= time.monotonic():
            raise ValueError("配对码无效或已过期，请在企业微信重新发送一条消息")
        del self.pending[code]
        existing = self._binding(request.chat_id, request.sender_id)
        if existing is not None:
            return existing
        thread = self.service.create_thread(f"企业微信 · {request.sender_id}")
        binding = Binding(
            id=new_id("wecom"),
            chat_id=request.chat_id,
            sender_id=request.sender_id,
            thread_id=thread.id,
        )
        self.bindings[binding.id] = binding
        if notify:
            self.notify_id = binding.id
        self._save()
        return binding

    def remove(self, binding_id: str) -> bool:
        binding = self.bindings.pop(binding_id, None)
        if binding is None:
            return False
        # 解除授权时停止该绑定发起的任务；历史会话仍可在网页查看。
        if binding.thread_id in self.service.threads:
            self.service.stop_thread(binding.thread_id)
            self.service.scheduler.cancel_thread(binding.thread_id)
        if self.notify_id == binding_id:
            self.notify_id = ""
        self.questions.pop(binding_id, None)
        self._save()
        return True

    def clear_bindings(self) -> None:
        # 机器人更换也撤销旧发送者创建的长期任务，避免失去绑定后继续操作电脑。
        for binding in self.bindings.values():
            self.service.scheduler.cancel_thread(binding.thread_id)
        self.bindings.clear()
        self.notify_id = ""
        self.pending.clear()
        self._save()

    def _binding(self, chat_id: str, sender_id: str) -> Binding | None:
        return next(
            (
                item
                for item in self.bindings.values()
                if item.chat_id == chat_id and item.sender_id == sender_id
            ),
            None,
        )

    def _request_pair(self, message: WeComMessage) -> str:
        now = time.monotonic()
        self.pending = OrderedDict(
            (code, item) for code, item in self.pending.items() if item.expires > now
        )
        for item in self.pending.values():
            if (item.chat_id, item.sender_id) == (message.chat_id, message.sender_id):
                return item.code
        code = f"{secrets.randbelow(1_000_000):06d}"
        while code in self.pending:
            code = f"{secrets.randbelow(1_000_000):06d}"
        self.pending[code] = PairRequest(code, message.chat_id, message.sender_id, now + 600)
        while len(self.pending) > 100:
            self.pending.popitem(last=False)
        return code

    async def receive(self, message: WeComMessage) -> None:
        """串行处理平台消息，使重复消息、任务启动及审批不会交错修改授权状态。"""
        if not self.service.settings.wecom.enabled:
            return
        async with self._inbound_lock:
            try:
                await self._receive(message)
            except Exception as exc:  # noqa: BLE001
                self.set_status("error", str(exc))
                logger.warning("WeCom message failed: {}", self.detail)

    async def _receive(self, message: WeComMessage) -> None:
        binding = self._binding(message.chat_id, message.sender_id)
        if binding is None:
            code = self._request_pair(message)
            await self.client.reply(
                message,
                f"请先在 nanoMuse 网页的“企业微信”设置中确认配对。\n配对码：{code}\n有效期 10 分钟，配对后请重新发送任务。",
            )
            return
        text = message.text.strip()
        if message.welcome or text in ("/help", "帮助"):
            await self.client.reply(
                message,
                "已绑定电脑。直接发文字任务；回复“停止”取消当前任务；按通知中的编号回复“允许 编号”或“拒绝 编号”；回复“接收通知”让本会话接收网页任务通知。",
            )
            return
        if text == "接收通知":
            self.notify_id = binding.id
            self._save()
            await self.client.reply(message, "本会话将接收网页任务结果、审批和追问通知。")
            return
        decision = re.fullmatch(r"(允许|拒绝)\s+(ap_[A-Za-z0-9]+)", text)
        if decision is not None:
            approval_id = decision[2]
            if binding.id not in self.approvals.get(approval_id, set()):
                await self.client.reply(message, "该审批未发送到本会话，或已经失效。")
                return
            ok = self.service.decide(approval_id, decision[1] == "允许", "once")
            await self.client.reply(message, "审批已处理。" if ok else "审批已经失效。")
            return
        if text in ("停止", "/stop"):
            thread = next(
                (
                    thread_id
                    for thread_id, notice in self.runs.items()
                    if binding.id in notice.targets and self.service.threads[thread_id].busy
                ),
                binding.thread_id,
            )
            stopped = self.service.stop_thread(thread)
            await self.client.reply(
                message, "已请求停止任务。" if stopped else "当前没有可停止的任务。"
            )
            return
        if not text:
            await self.client.reply(message, "请发送文字任务，或语音识别后的文字。")
            return
        thread = self.questions.get(binding.id, binding.thread_id)
        if not self.service.ui.has_pending_question(thread):
            self.questions.pop(binding.id, None)
            thread = binding.thread_id
        try:
            self.service.send(thread, text, "zh")
        except ValueError as exc:
            await self.client.reply(message, str(exc))
            return
        await self.client.reply(message, "已收到，正在处理。")

    def _targets(self, thread: str) -> list[str]:
        own = [item.id for item in self.bindings.values() if item.thread_id == thread]
        if own:
            return own
        return [self.notify_id] if self.notify_id in self.bindings else []

    async def _send(self, target: str, text: str, image: str = "") -> bool:
        binding = self.bindings.get(target)
        if binding is None:
            return False
        try:
            await asyncio.wait_for(
                self.client.send(binding.chat_id, self.service.app.vault.redact(text), image),
                timeout=30,
            )
            self.set_status("connected")
            return True
        except Exception as exc:  # noqa: BLE001
            # 通知失败不改变 Agent 的执行结果；详细原因在网页连接状态中展示。
            self.set_status("error", str(exc))
            logger.warning("WeCom delivery failed: {}", self.detail)
            return False

    async def notify(self, text: str) -> bool:
        """供事件触发器等后台调用：只投递到用户明确指定的已绑定通知会话。"""
        if self.notify_id not in self.bindings or not self.service.settings.wecom.enabled:
            return False
        return await self._send(self.notify_id, text)

    async def notify_thread(self, thread: str, text: str, image: str = "") -> bool:
        """日程优先回到创建者已绑定的会话；网页日程发送到用户指定的通知会话。"""
        if not self.service.settings.wecom.enabled:
            return False
        targets = self._targets(thread)
        if not targets:
            return False
        for target in targets:
            if not await self._send(target, text, image):
                return False
        return True

    async def _pump(self) -> None:
        assert self._queue is not None
        while True:
            packet = await self._queue.get()
            try:
                await self._route(packet)
            except Exception as exc:  # noqa: BLE001
                self.set_status("error", str(exc))
                logger.warning("WeCom event routing failed: {}", self.detail)

    async def _route(self, packet: dict[str, Any]) -> None:
        if not self.service.settings.wecom.enabled:
            return
        if packet.get("kind") == "thread":
            thread = packet["thread"]
            thread_id = thread["id"]
            if thread["busy"]:
                self.runs[thread_id] = RunNotice(
                    self._targets(thread_id), scheduled=bool(thread.get("background"))
                )
                return
            notice = self.runs.pop(thread_id, None)
            if notice is not None:
                for approval_id in notice.approvals:
                    self.approvals.pop(approval_id, None)
                for target in notice.targets:
                    if self.questions.get(target) == thread_id:
                        self.questions.pop(target, None)
                    if not notice.scheduled:
                        # 日程由持久化通知队列发送；此处仍负责日程中的审批与追问。
                        await self._send(
                            target, f"**nanoMuse 任务结果**\n\n{notice.text}", notice.image
                        )
            return
        if packet.get("kind") != "event":
            return
        event = packet["event"]
        thread_id = event.get("thread", "")
        notice = self.runs.get(thread_id)
        if notice is None:
            return
        kind = event["type"]
        if kind == "assistant" and event.get("text"):
            notice.text = event["text"]
        elif kind == "notice" and (
            event.get("level") == "error" or event.get("text") == "任务已停止。"
        ):
            notice.text = event["text"]
        elif kind == "computer_screenshot":
            # 平台只接收工作区内、可通过原下载边界检查的最终截图。
            root = self.service.settings.agent.workspace.resolve()
            path = (root / event["path"]).resolve()
            data = self.service.data_dir.resolve()
            if root in path.parents and path.is_file() and data not in path.parents:
                notice.image = str(path)
        elif kind == "approval" and event.get("status") == "pending":
            approval_id = event["id"]
            self.approvals[approval_id] = set(notice.targets)
            notice.approvals.add(approval_id)
            for target in notice.targets:
                await self._send(
                    target,
                    f"**需要你的审批**\n\n{event.get('summary') or event.get('tool')}\n\n回复：允许 {approval_id}\n或：拒绝 {approval_id}",
                )
        elif kind == "question" and event.get("status") == "pending":
            for target in notice.targets:
                self.questions[target] = thread_id
                await self._send(
                    target,
                    f"**Agent 需要你的回答**\n\n{event.get('text', '')}\n\n直接回复文字即可继续。",
                )
