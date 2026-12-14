"""按实际工具参数及结果识别无进展循环，不依赖助手改写的说明文字。"""

from __future__ import annotations

import json

from nanomuse.schema import STEP_KEY, ToolCall, ToolResult


class LoopDetected(RuntimeError):
    """重复达到硬阈值后停止任务，禁止继续付费请求来尝试自我修复。"""


def action_key(call: ToolCall) -> str:
    """step 只是给用户看的说明；参数顺序和 call_id 不改变实际动作。"""
    ignored = {STEP_KEY}
    if call.name in {"computer_act", "phone_act"}:
        # label 参与本次风险评估，但不改变物理动作；改写标签不能重试已被拒绝的动作。
        ignored.add("label")
    args = {key: value for key, value in call.arguments.items() if key not in ignored}
    if call.name == "computer_act" and args.get("action") == "open_app" and args.get("app_id"):
        args.pop("app", None)
    return json.dumps([call.name, args], sort_keys=True, ensure_ascii=False, default=str)


class LoopGuard:
    def __init__(self) -> None:
        # 按动作分别累计，A/B 交替重试不能通过插入另一条调用清空计数。
        self.results: dict[str, tuple[tuple[str, str | None], int]] = {}
        self.denials = 0

    def observe(self, call: ToolCall, result: ToolResult) -> bool:
        """第三次相同结果提醒，第六次熔断；连续两次拒绝更早停止。"""
        if result.stop:
            return False
        self.denials = self.denials + 1 if result.metadata.get("decision") == "deny" else 0
        if self.denials >= 2:
            raise LoopDetected("连续操作被权限策略或用户拒绝，任务已停止。")
        key = action_key(call)
        observed = (result.output, result.error)
        previous, count = self.results.get(key, (observed, 0))
        count = count + 1 if observed == previous else 1
        self.results[key] = (observed, count)
        if count >= 6:
            raise LoopDetected("相同工具操作已重复六次且未获得新结果，任务已停止。")
        return count == 3
