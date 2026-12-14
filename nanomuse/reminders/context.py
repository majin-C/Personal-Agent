"""每次日程执行的局部上下文，防止共享工具把监听状态写入其他任务。"""

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class ScheduledRun:
    reminder_id: str
    run_id: str
    kind: str
    outcome: str = ""
    summary: str = ""
    checkpoint: dict | None = None
    observed: bool = False


current_schedule: ContextVar[ScheduledRun | None] = ContextVar("current_schedule", default=None)
