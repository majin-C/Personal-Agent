"""Reminders and routines (create / list / cancel)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nanomuse.reminders import ReminderStore
from nanomuse.reminders.context import current_schedule
from nanomuse.schema import RiskLevel, ToolResult
from nanomuse.tools.base import BaseTool, CallAssessment


class Reminders(BaseTool):
    name: str = "reminders"
    description: str = (
        "Schedule work in the PC background timetable. kind=`remind`: at that "
        'time you simply tell the user the text ("call mum", "the parking runs out"); '
        'kind=`task`, at that time you do the work described and report the result ("summarise '
        'a folder", "check the weather for the ride"). kind=`watch`: repeatedly inspect a '
        "condition and notify only on new events or a satisfied condition, using persistent "
        "state from the previous check. Use watch for monitoring ANY website, application, "
        "file or system condition; do not create a special service for a particular website. "
        "Actions: `create` (text, kind, and "
        "either `at` = 'YYYY-MM-DD HH:MM' local time for a one-off, or `repeat` = 'daily 08:00' | "
        "'weekdays 07:30' | 'weekly mon 09:00' | 'monthly 1 09:00' | 'every 5m' "
        "(s/m/h/d, minimum 60 seconds) for a routine), `list`, "
        "`cancel` (reminder_id). Work out the exact time from the current date/time in your "
        "context ('tomorrow morning' → tomorrow 09:00; 'in 20 minutes' → now + 20 min). Use this "
        "whenever the user says remind me / every morning / at 6pm / later today; it fires whether "
        "or not the browser is open, as long as this PC backend is running. Confirm creation "
        "only after this tool succeeds. During a scheduled watch call `finish_check` with "
        "check_status=baseline/unchanged/changed/blocked, state (JSON object for the next "
        "check), and summary. That ends this check. Only changed/blocked results notify. "
        "For a new-events watch, the first successful check establishes a baseline; a "
        "threshold condition may notify immediately if already satisfied."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create", "list", "cancel", "finish_check"]},
            "text": {
                "type": "string",
                "description": "What to remind about, or what to do, in the user's words.",
            },
            "kind": {"type": "string", "enum": ["remind", "task", "watch"]},
            "at": {
                "type": "string",
                "description": "One-off: 'YYYY-MM-DD HH:MM' in the user's local time.",
            },
            "repeat": {
                "type": "string",
                "description": (
                    "Routine: 'daily 08:00', 'weekdays 07:30', 'weekly mon 09:00', "
                    "'monthly 1 09:00' (local time), or 'every 5m' / 'every 1h'."
                ),
            },
            "reminder_id": {"type": "string"},
            "check_status": {
                "type": "string",
                "enum": ["baseline", "unchanged", "changed", "blocked"],
            },
            "state": {
                "type": "object",
                "description": "Only finish_check: small durable snapshot, such as seen IDs or latest timestamp. No secrets.",
            },
            "summary": {
                "type": "string",
                "description": "Only finish_check: result for the user; titles and links when requested.",
            },
        },
        "required": ["action"],
    }
    risk: RiskLevel = RiskLevel.SAFE
    store: ReminderStore
    # which chat a new item belongs to (the server sets this; the CLI has one chat)
    thread_of: Callable[[], str] = lambda: "main"
    # the server hooks this to reschedule its loop when something new is due soon
    on_change: Callable[[], None] | None = None

    def assess(self, args: dict[str, Any]) -> CallAssessment:
        a = super().assess(args)
        action = str(args.get("action") or "?")
        if action == "create":
            # a reminder, a routine above all, is work the model does later on its own:
            # creating one changes state (strict mode asks); listing stays safe
            a.risk = RiskLevel.MODERATE
            when = args.get("repeat") or args.get("at") or "?"
            detail = f"{when}: {str(args.get('text') or '')[:60]}"
        elif action == "cancel":
            # so does taking one away: the person's standing instruction stops happening
            a.risk = RiskLevel.MODERATE
            detail = str(args.get("reminder_id") or "")
        else:
            detail = ""
        a.summary = f"reminders {action}" + (f": {detail}" if detail else "")
        return a

    async def execute(
        self,
        action: str = "",
        text: str | None = None,
        kind: str | None = None,
        at: str | None = None,
        repeat: str | None = None,
        reminder_id: str | None = None,
        check_status: str = "",
        state: dict[str, Any] | None = None,
        summary: str = "",
        **_: Any,
    ) -> ToolResult:
        try:
            execution = current_schedule.get()
            if execution is not None and action in ("create", "cancel"):
                return ToolResult.fail(
                    "当前是已登记日程的一次执行，请完成本轮，不要再次创建或取消日程"
                )
            if action == "finish_check":
                # 只允许后台当前监听任务提交状态，不接受模型指定其他任务编号。
                if execution is None or execution.kind != "watch":
                    return ToolResult.fail("finish_check 仅能在正在执行的条件监听任务中调用")
                if check_status not in ("baseline", "unchanged", "changed", "blocked"):
                    return ToolResult.fail(
                        "check_status 必须是 baseline、unchanged、changed 或 blocked"
                    )
                if check_status != "blocked" and state is None:
                    return ToolResult.fail("成功的检查需要提供 state，供下一轮比较和去重")
                if check_status != "blocked" and not execution.observed:
                    return ToolResult.fail(
                        "请先使用工具读取检查目标的真实证据，不能凭空提交检查结果"
                    )
                if (
                    check_status == "baseline"
                    and self.store.checkpoint(execution.reminder_id) is not None
                ):
                    return ToolResult.fail(
                        "该监听已有基线，请比较后提交 unchanged 或 changed，不要覆盖成首次基线"
                    )
                if check_status in ("changed", "blocked") and not summary.strip():
                    return ToolResult.fail("有变化或受阻时需要提供可发送给用户的 summary")
                if state is not None:
                    self.store.checkpoint_payload(state)
                execution.outcome = check_status
                execution.summary = summary.strip()
                execution.checkpoint = state if check_status != "blocked" else None
                return ToolResult(
                    output=summary.strip() or "本轮检查完成，没有需要通知的新变化。", stop=True
                )
            if action == "create":
                if not text:
                    return ToolResult.fail("`text` is required")
                if not (at or repeat):
                    return ToolResult.fail("give `at` (one-off) or `repeat` (routine)")
                item = self.store.create(
                    text,
                    at=at or "",
                    repeat=repeat or "",
                    kind=kind or "remind",
                    thread=self.thread_of(),
                )
                self._changed()
                verb = "Routine set" if item.repeating else "Reminder set"
                return ToolResult(output=f"{verb}.\n{item.render()}")
            if action == "list":
                items = [
                    item for item in self.store.list("active") if item.thread == self.thread_of()
                ]
                if not items:
                    return ToolResult(output="Nothing scheduled.")
                return ToolResult(output="\n".join(i.render() for i in items))
            if action == "cancel":
                if not reminder_id:
                    return ToolResult.fail("`reminder_id` is required")
                owned = self.store.get(reminder_id)
                if owned is None or owned.thread != self.thread_of():
                    return ToolResult.fail("该日程不属于当前会话，不能取消")
                cancelled = self.store.cancel(reminder_id)
                if cancelled is None:
                    return ToolResult.fail(f"no active reminder {reminder_id}")
                self._changed()
                return ToolResult(output=f"Cancelled.\n{cancelled.render()}")
            return ToolResult.fail(f"unknown action {action!r}")
        except ValueError as exc:
            return ToolResult.fail(str(exc))

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()
