"""Triggers (create / list / cancel): work that starts when something happens."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nanomuse.schema import RiskLevel, ToolResult
from nanomuse.tools.base import BaseTool, CallAssessment
from nanomuse.triggers.store import TriggerStore


class Triggers(BaseTool):
    name: str = "triggers"
    description: str = (
        "Do something whenever an event happens, on the user's behalf, the other half of "
        "`reminders`, which fire at a time. Kinds: kind=`event`, "
        "a calendar event whose title or place contains every word of `match` is `lead_minutes` "
        "(default 30) from starting; kind=`hook`, a program calls the trigger's webhook URL "
        "(`match` is just a name for it; the URL with its key is in the result and in the app); "
        "kind=`device`, a device of the account comes online, its name or kind containing every "
        "word of `match` (empty: any device; this computer does not announce itself). "
        "`text` is the standing instruction: what to do each time, in the user's words; when it "
        "fires you get the event, arrival or request as context and you do that work. "
        "Actions: `create` (kind, text, match, lead_minutes), `list`, `cancel` (trigger_id). "
        "Event triggers need the calendar connector, device "
        "triggers this computer being on the hub. Shows in the app under Upcoming."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create", "list", "cancel"]},
            "kind": {"type": "string", "enum": ["event", "hook", "device"]},
            "match": {
                "type": "string",
                "description": (
                    "Words that must all appear in the title/place (event) or the device's "
                    "name and kind (device); a name for a hook. Empty "
                    "matches everything."
                ),
            },
            "text": {"type": "string", "description": "What to do when it fires."},
            "lead_minutes": {
                "type": "integer",
                "minimum": 0,
                "maximum": 1440,
                "description": "event: how long before the start (default 30).",
            },
            "trigger_id": {"type": "string"},
        },
        "required": ["action"],
    }
    risk: RiskLevel = RiskLevel.SAFE
    store: TriggerStore
    # which chat a new trigger reports to (the server sets this; the CLI has one chat)
    thread_of: Callable[[], str] = lambda: "main"
    # 规则变更后通知上层；局域网服务只保存规则，不启动邮箱等后台监听器。
    on_change: Callable[[], None] | None = None
    # the app's URL, so a new hook can be shown with its address ("" in the CLI)
    base_url: str = ""
    # 仅保留事件、Webhook 和设备规则的可用性描述，不再接受邮件类型。
    available: Callable[[], dict[str, bool]] = lambda: {
        "event": True,
        "hook": True,
        "device": True,
    }

    def assess(self, args: dict[str, Any]) -> CallAssessment:
        a = super().assess(args)
        action = str(args.get("action") or "?")
        if action == "create":
            # a trigger is standing work: the model acts on it later, in a thread nobody
            # may be watching, so creating one changes state (strict mode asks)
            a.risk = RiskLevel.MODERATE
            detail = f"{args.get('kind') or '?'} “{args.get('match') or '*'}”: {str(args.get('text') or '')[:60]}"
        elif action == "cancel":
            # and taking one away is a change too: the standing work stops happening
            a.risk = RiskLevel.MODERATE
            detail = str(args.get("trigger_id") or "")
        else:
            detail = ""
        a.summary = f"triggers {action}" + (f": {detail}" if detail else "")
        return a

    async def execute(
        self,
        action: str = "",
        kind: str | None = None,
        match: str | None = None,
        text: str | None = None,
        lead_minutes: int | None = None,
        trigger_id: str | None = None,
        **_: Any,
    ) -> ToolResult:
        try:
            if action == "create":
                if not text:
                    return ToolResult.fail("`text` is required")
                if not kind:
                    return ToolResult.fail("`kind` is required: event, hook or device")
                have = self.available()
                if kind == "event" and not have.get("event", False):
                    return ToolResult.fail(
                        "the calendar connector is not set up; the user adds a calendar under Connections first"
                    )
                if kind == "device" and not have.get("device", False):
                    return ToolResult.fail(
                        "this computer is not on the hub, so no device can be watched; "
                        "the user joins the hub under Devices first"
                    )
                item = self.store.create(
                    kind,
                    text,
                    match=match or "",
                    lead_minutes=30 if lead_minutes is None else lead_minutes,
                    thread=self.thread_of(),
                )
                self._changed()
                out = f"Trigger set.\n{item.render()}"
                if item.kind == "hook":
                    # the key stays out of the conversation (it would sit in the transcript,
                    # the logs and whatever the model repeats): the person copies the full
                    # address, key included, from the app
                    out += (
                        f"\nWebhook: POST {self.base_url}/api/hooks/{item.id} with any body, "
                        "and the hook's key (as `?key=` or the `X-Hook-Key` header). The key is "
                        "not shown here: the user copies the full address from the app under "
                        "Upcoming."
                    )
                elif item.kind == "event":
                    out += (
                        "\nChecked every half minute; a matching event that is already inside "
                        "the lead window fires on the next check, so do not do that work here."
                    )
                elif item.kind == "device":
                    out += (
                        "\nIt fires when a device of the account comes online: once per "
                        "arrival, with the device's name as context. The devices already online "
                        "when the app started do not fire."
                    )
                return ToolResult(output=out)
            if action == "list":
                items = self.store.list("active")
                if not items:
                    return ToolResult(output="No triggers.")
                return ToolResult(output="\n".join(i.render() for i in items))
            if action == "cancel":
                if not trigger_id:
                    return ToolResult.fail("`trigger_id` is required")
                cancelled = self.store.cancel(trigger_id)
                if cancelled is None:
                    return ToolResult.fail(f"no active trigger {trigger_id}")
                self._changed()
                return ToolResult(output=f"Cancelled.\n{cancelled.render()}")
            return ToolResult.fail(f"unknown action {action!r}")
        except ValueError as exc:
            return ToolResult.fail(str(exc))

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()
