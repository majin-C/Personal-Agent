"""电脑后台日程：每分钟查表，到期后复用同一个 Agent 和 Sentinel 执行。"""

from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import datetime
from typing import TYPE_CHECKING, Any

from nanomuse.prompts import ROUTINE_PROMPT, split_quiet
from nanomuse.reminders.context import ScheduledRun
from nanomuse.tools.reminder_tools import Reminders

if TYPE_CHECKING:
    from nanomuse.server.service import MuseService

# 常规检查间隔统一为一分钟；日程变更或任务结束仍可唤醒派发器，及时处理新安排。
SCAN_SECONDS = 60
DELIVERY_RETRY_SECONDS = 30


class Scheduler:
    """日程派发与通知分开循环，企业微信网络等待不会拖住到期检查。"""

    def __init__(self, service: MuseService):
        self.service = service
        self.store = service.app.reminders
        self._wake = asyncio.Event()
        self._delivery_wake = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self.delivery_error = ""
        self.last_scan = ""
        tool = service.app.tools.get("reminders")
        if isinstance(tool, Reminders):
            from nanomuse.server.webui import current_thread

            tool.thread_of = current_thread.get
            tool.on_change = self.changed

    def view(self) -> dict[str, Any]:
        return {
            "items": [
                {**item.to_dict(), "last_run": self.store.last_run(item.id)}
                for item in self.store.list(None)
            ],
            "scan_seconds": SCAN_SECONDS,
            "last_scan": self.last_scan,
            "pending_notifications": len(self.store.pending_notifications()),
            "delivery_error": self.delivery_error,
        }

    def changed(self) -> None:
        self._wake.set()
        self._delivery_wake.set()
        self.service.bus.publish({"kind": "schedules", "schedules": self.view()})

    async def start(self) -> None:
        self.store.recover_runs()
        self._tasks = [asyncio.create_task(self._loop()), asyncio.create_task(self._deliver())]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

    def cancel(self, reminder_id: str) -> bool:
        item = self.store.get(reminder_id)
        if item is None or self.store.cancel(reminder_id) is None:
            return False
        thread = self.service.threads.get(item.thread)
        if thread and thread.background == reminder_id:
            self.service.stop_thread(item.thread)
        self.changed()
        return True

    def cancel_thread(self, thread: str) -> None:
        self.store.cancel_thread(thread)
        self.changed()

    async def _loop(self) -> None:
        while True:
            self._wake.clear()
            self.scan()
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=SCAN_SECONDS)
            except TimeoutError:
                pass

    def scan(self) -> None:
        """先检查电脑是否空闲，再原子领取到期任务；忙碌的日程保持到期状态等待。"""
        self.last_scan = datetime.now().astimezone().isoformat(timespec="seconds")
        for item in self.store.due():
            if item.thread not in self.service.threads:
                self.store.cancel(item.id)
                continue
            if item.kind != "remind" and any(
                thread.busy for thread in self.service.threads.values()
            ):
                continue
            run_id = self.store.begin_run(item)
            if run_id is None:
                continue
            if item.kind == "remind":
                text = f"日程提醒：{item.text}"
                self.service.ui.emit(
                    {"type": "notice", "thread": item.thread, "text": text, "source": "background"}
                )
                self.store.finish_run(run_id, "done", text, True)
                self.changed()
                continue
            execution = ScheduledRun(item.id, run_id, item.kind)
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            if item.kind == "watch":
                state = self.store.checkpoint(item.id)
                prompt = (
                    f"当前本机时间：{now}。这是日程 {item.id} 已安排好的一次条件检查，不要再次创建日程。\n"
                    f"用户的长期指令：\n{item.text}\n\n"
                    f"上次持久状态（null 表示尚无基线）：\n{json.dumps(state, ensure_ascii=False)}\n\n"
                    "使用工具获取真实证据并比较状态，不要猜测。有新增或条件满足才通知；"
                    "对于新增消息类监听，首次成功检查只建立现状基线，除非用户明确要求首次也报告；"
                    "阈值类条件已满足则可立即报告。最后调用 reminders action=finish_check，"
                    "check_status=baseline/unchanged/changed/blocked，state=下次所需的业务快照，summary=通知内容。"
                    "无法读取目标时用 blocked，不要把失败当作没有变化。不要保存密码、密钥或整页内容。"
                    "不要执行其他长期监听循环；本轮结束后后台日程会在下一次到期时再唤醒你。"
                )
            else:
                prompt = ROUTINE_PROMPT.format(now=now, text=item.text, quiet="[quiet]")
            self.service.start_scheduled(item.thread, prompt, execution)
            self.changed()

    def finished(self, execution: ScheduledRun, result: str, state: str, image: str = "") -> None:
        """结果和监听检查点在同一事务落盘，通知由独立投递循环处理。"""
        checkpoint = None
        notify = True
        _, text = split_quiet(result)
        if execution.kind == "watch" and state == "done":
            if not execution.outcome:
                state = "failed"
                text = "条件检查没有提交可核对的状态，未将其视为无变化，请查看执行记录。"
            else:
                state = execution.outcome
                text = execution.summary or "本轮检查完成，没有需要通知的新变化。"
                notify = state in ("changed", "blocked")
                checkpoint = execution.checkpoint
        text = self.service.app.vault.redact(text or "日程任务已完成。")
        self.store.finish_run(execution.run_id, state, text, notify, image, checkpoint)
        self.changed()

    async def _deliver(self) -> None:
        loop = asyncio.get_running_loop()
        # 通知和分段发送进度已持久化；冷却只是当前进程内的调度状态，重启后可立即重试。
        retry_at: dict[int, float] = {}
        while True:
            self._delivery_wake.clear()
            while True:
                # 每次发送都重新读取当前待发项，避免继续发送已随绑定撤销删除的记录。
                pending = self.store.pending_notifications()
                pending_ids = {row["id"] for row in pending}
                retry_at = {key: value for key, value in retry_at.items() if key in pending_ids}
                now = loop.time()
                item = min(
                    (row for row in pending if retry_at.get(row["id"], 0) <= now),
                    key=lambda row: (retry_at.get(row["id"], 0), row["id"]),
                    default=None,
                )
                if item is None:
                    break
                try:
                    ok = True
                    if not item["text_sent"]:
                        ok = await self.service.wecom.notify_thread(
                            item["thread"], item["text"], ""
                        )
                        if ok:
                            self.store.notification_text_sent(item["id"])
                    # 文字发送期间可能撤销绑定；已撤销的记录不能再发送截图。
                    if ok and item["image"] and self.store.notification_pending(item["id"]):
                        ok = await self.service.wecom.notify_thread(
                            item["thread"], "", item["image"]
                        )
                except Exception as exc:  # noqa: BLE001
                    self.delivery_error = self.service.app.vault.redact(str(exc))[:300]
                    ok = False
                if ok:
                    self.store.notification_sent(item["id"])
                else:
                    # 本项等待 30 秒，继续处理其他已就绪的通知。新通知优先于重试项，
                    # 即使单次发送耗尽整个冷却窗口，也不会反复抢占后续投递。
                    retry_at[item["id"]] = loop.time() + DELIVERY_RETRY_SECONDS
                    if not self.delivery_error:
                        self.delivery_error = (
                            "个别日程通知待发送，请检查企业微信连接和通知接收会话；30 秒后重试"
                        )
            if not pending:
                self.delivery_error = ""
            self.service.bus.publish({"kind": "schedules", "schedules": self.view()})
            now = loop.time()
            wait_seconds = max(
                0.0, min(retry_at.values(), default=now + DELIVERY_RETRY_SECONDS) - now
            )
            try:
                await asyncio.wait_for(self._delivery_wake.wait(), timeout=wait_seconds)
            except TimeoutError:
                pass
