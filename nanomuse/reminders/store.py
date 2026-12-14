"""Reminders and routines: things the user asked to hear about, or have done, at a time.

"Remind me at six to call mum" is a *reminder*: at 18:00 the agent says so, and does nothing
else. "Every Monday morning, pull my week's calendar into a page" is a *routine*: at that time
the agent does the work and reports the result. Both live here; the service fires them from
its scheduler loop, and each one becomes a normal message from the agent in the chat it was
set from — with the notice that started it, so the Feed can tell what happened while you
were away.

One-off items fire once and are kept as ``done`` for a while so the list shows what
happened; repeating ones use the same cadence grammar as goal check-ins
(``daily 08:00``, ``weekdays 07:30``, ``weekly mon 09:00``, ``monthly 1 09:00``).
"""

from __future__ import annotations

import builtins  # ``list`` is a method name below; the class body needs the type
import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from nanomuse.goals.store import next_check_in

KINDS = ("remind", "task", "watch")
STATUSES = ("active", "done", "cancelled")
# how long finished one-offs stay in the list
_KEEP_DONE = timedelta(days=7)


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec="seconds")


def next_occurrence(repeat: str, after: datetime | None = None) -> datetime | None:
    """日程复用已有日／周／月规则，增加固定间隔；漏过多轮时合并为下一轮。"""
    match = re.fullmatch(r"every ([1-9][0-9]*)(s|m|h|d)", repeat)
    if match:
        seconds = int(match[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        if not 60 <= seconds <= 31 * 86400:
            raise ValueError("重复间隔应在 1 分钟到 31 天之间")
        return (after or _now()) + timedelta(seconds=seconds)
    return next_check_in(repeat, after)


def parse_when(value: str) -> datetime | None:
    """A point in time as the model or the app writes it: ``2026-09-23 18:00``,
    ``2026-09-23T18:00``, with or without seconds or an offset. Naive values are local
    time. ``None`` when it does not parse."""
    text = (value or "").strip().replace("T", " ")
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.astimezone()  # local
        return parsed
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.astimezone()


@dataclass
class Reminder:
    id: str
    text: str
    kind: str  # remind | task
    thread: str
    status: str
    next_at: str  # ISO UTC; "" once a one-off has fired
    repeat: str  # "" or a cadence spec
    created_at: str
    last_fired_at: str
    fired: int

    @property
    def repeating(self) -> bool:
        return bool(self.repeat)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "kind": self.kind,
            "thread": self.thread,
            "status": self.status,
            "next_at": self.next_at or None,
            "repeat": self.repeat,
            "created_at": self.created_at,
            "last_fired_at": self.last_fired_at or None,
            "fired": self.fired,
        }

    def render(self) -> str:
        when = self.repeat or (self.next_at and _local(self.next_at)) or "(no time)"
        what = "remind" if self.kind == "remind" else "do"
        return f"[{self.id}] {when} · {what}: {self.text} ({self.status})"


def _local(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


class ReminderStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'remind',
                thread TEXT NOT NULL DEFAULT 'main',
                status TEXT NOT NULL DEFAULT 'active',
                next_at TEXT NOT NULL DEFAULT '',
                repeat TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_fired_at TEXT NOT NULL DEFAULT '',
                fired INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS watch_state (
                reminder_id TEXT PRIMARY KEY,
                state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS schedule_runs (
                id TEXT PRIMARY KEY,
                reminder_id TEXT NOT NULL,
                thread TEXT NOT NULL,
                state TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS schedule_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL UNIQUE,
                thread TEXT NOT NULL,
                text TEXT NOT NULL,
                image TEXT NOT NULL DEFAULT '',
                text_sent INTEGER NOT NULL DEFAULT 0,
                sent_at TEXT NOT NULL DEFAULT ''
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ write
    def create(
        self,
        text: str,
        at: str = "",
        repeat: str = "",
        kind: str = "remind",
        thread: str = "main",
    ) -> Reminder:
        """``at`` for a one-off (any time in the future), ``repeat`` for a routine (the first
        occurrence is computed; ``at`` is ignored). One of the two is required."""
        text = text.strip()
        if not text:
            raise ValueError("what should the reminder say?")
        if kind not in KINDS:
            raise ValueError("kind must be remind, task or watch")
        repeat = (repeat or "").strip().lower()
        if repeat:
            first = next_occurrence(repeat)
            if first is None:
                raise ValueError(
                    f"unknown cadence {repeat!r}; use 'daily 08:00', 'weekdays 07:30', "
                    "'weekly mon 09:00', 'monthly 1 09:00' or 'every 5m'"
                )
            # 条件监听先立即检查一次建立基线，后续再按用户给出的周期执行。
            if kind == "watch":
                first = _now()
        else:
            parsed = parse_when(at)
            if parsed is None:
                raise ValueError(f"could not read the time {at!r}; use 'YYYY-MM-DD HH:MM'")
            if parsed <= _now() - timedelta(minutes=1):
                # the model often works from a time quoted earlier in the conversation
                now_local = _now().astimezone().strftime("%Y-%m-%d %H:%M")
                raise ValueError(f"{at} is in the past; it is now {now_local}")
            first = parsed
        rid = "r_" + uuid.uuid4().hex[:6]
        self._conn.execute(
            "INSERT INTO reminders (id,text,kind,thread,status,next_at,repeat,created_at,"
            "last_fired_at,fired) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (rid, text, kind, thread or "main", "active", _iso(first), repeat, _iso(_now()), "", 0),
        )
        self._conn.commit()
        return self.get(rid)  # type: ignore[return-value]

    def cancel(self, reminder_id: str) -> Reminder | None:
        cur = self._conn.execute(
            """UPDATE reminders SET status = 'cancelled', next_at = '' WHERE id = ? AND
            (status = 'active' OR id IN (SELECT reminder_id FROM schedule_runs WHERE state='running'))""",
            (reminder_id,),
        )
        self._conn.commit()
        return self.get(reminder_id) if cur.rowcount else None

    def delete(self, reminder_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def mark_fired(self, reminder_id: str, now: datetime | None = None) -> Reminder | None:
        """Called when the item was handed to the agent: a routine moves to its next
        occurrence, a one-off is done."""
        item = self.get(reminder_id)
        if item is None or item.status != "active":
            return None
        now = now or _now()
        self._advance(item, now)
        self._conn.commit()
        return self.get(reminder_id)

    def _advance(self, item: Reminder, now: datetime) -> None:
        """和创建执行记录共用同一事务，避免任务已启动但日程未推进而重复执行。"""
        nxt = next_occurrence(item.repeat, now.astimezone()) if item.repeat else None
        self._conn.execute(
            "UPDATE reminders SET next_at = ?, status = ?, last_fired_at = ?, fired = fired + 1 "
            "WHERE id = ?",
            (_iso(nxt) if nxt else "", "active" if nxt else "done", _iso(now), item.id),
        )

    def begin_run(self, item: Reminder) -> str | None:
        """启动前再次核对状态，原子记录本轮并推进日程；不重放关机期间错过的每一轮。"""
        latest = self.get(item.id)
        if latest is None or latest.status != "active":
            return None
        run_id = "run_" + uuid.uuid4().hex[:12]
        now = _now()
        with self._conn:
            self._advance(latest, now)
            self._conn.execute(
                "INSERT INTO schedule_runs(id,reminder_id,thread,state,started_at) VALUES(?,?,?,?,?)",
                (run_id, item.id, item.thread, "running", _iso(now)),
            )
        return run_id

    def checkpoint(self, reminder_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT state FROM watch_state WHERE reminder_id=?", (reminder_id,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def checkpoint_payload(state: dict) -> str:
        """只保存业务字段，不使用哈希；限制大小，防止把整个网页长期塞进日程表。"""
        payload = json.dumps(state, ensure_ascii=False)
        if len(payload.encode("utf-8")) > 256 * 1024:
            raise ValueError("监听状态过大，请只保存已见编号、时间或必要的对比字段")
        return payload

    def finish_run(
        self,
        run_id: str,
        state: str,
        summary: str,
        notify: bool,
        image: str = "",
        checkpoint: dict | None = None,
    ) -> None:
        row = self._conn.execute(
            "SELECT * FROM schedule_runs WHERE id=? AND state='running'", (run_id,)
        ).fetchone()
        if row is None:
            return
        item = self.get(row["reminder_id"])
        if item is None or item.status == "cancelled":
            notify = False
        # 相同阻塞或故障不在每次轮询时重复打扰用户；变化和正常任务结果仍按要求发送。
        previous = self._conn.execute(
            "SELECT state,summary FROM schedule_runs WHERE reminder_id=? AND id!=? ORDER BY started_at DESC,rowid DESC LIMIT 1",
            (row["reminder_id"], run_id),
        ).fetchone()
        if (
            state in ("blocked", "failed")
            and previous
            and (previous["state"], previous["summary"]) == (state, summary)
        ):
            notify = False
        with self._conn:
            if checkpoint is not None:
                # 检查点和通知入队同时提交，避免状态推进后崩溃而丢掉这次变化的通知。
                self._conn.execute(
                    "INSERT OR REPLACE INTO watch_state(reminder_id,state) VALUES(?,?)",
                    (row["reminder_id"], self.checkpoint_payload(checkpoint)),
                )
            self._conn.execute(
                "UPDATE schedule_runs SET state=?,summary=?,finished_at=? WHERE id=?",
                (state, summary, _iso(_now()), run_id),
            )
            if notify:
                self._conn.execute(
                    "INSERT INTO schedule_outbox(run_id,thread,text,image) VALUES(?,?,?,?)",
                    (run_id, row["thread"], summary, image),
                )

    def recover_runs(self) -> None:
        """异常退出的执行标为中断，不自动重做可能已经产生副作用的操作。"""
        for row in self._conn.execute(
            "SELECT id FROM schedule_runs WHERE state='running'"
        ).fetchall():
            self.finish_run(
                row[0],
                "interrupted",
                "上次日程执行被后台退出中断，请查看记录；本轮不会自动重做。",
                True,
            )

    def last_run(self, reminder_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM schedule_runs WHERE reminder_id=? ORDER BY started_at DESC,rowid DESC LIMIT 1",
            (reminder_id,),
        ).fetchone()
        return dict(row) if row else None

    def pending_notifications(self) -> builtins.list[dict]:
        return [
            dict(row)
            for row in self._conn.execute(
                "SELECT * FROM schedule_outbox WHERE sent_at='' ORDER BY id"
            ).fetchall()
        ]

    def notification_pending(self, notification_id: int) -> bool:
        """在分段发送之间检查通知是否仍可投递，例如绑定是否已被撤销。"""
        row = self._conn.execute(
            "SELECT 1 FROM schedule_outbox WHERE id=? AND sent_at=''", (notification_id,)
        ).fetchone()
        return row is not None

    def notification_sent(self, notification_id: int) -> None:
        self._conn.execute(
            "UPDATE schedule_outbox SET sent_at=? WHERE id=?", (_iso(_now()), notification_id)
        )
        self._conn.commit()

    def notification_text_sent(self, notification_id: int) -> None:
        """文字与截图分别确认，截图上传失败重试时不重复发送已经成功的文字。"""
        self._conn.execute("UPDATE schedule_outbox SET text_sent=1 WHERE id=?", (notification_id,))
        self._conn.commit()

    def cancel_thread(self, thread: str) -> None:
        """撤销企业微信绑定时同时撤销该会话的长期授权，并丢弃其未发通知。"""
        with self._conn:
            self._conn.execute(
                """UPDATE reminders SET status='cancelled',next_at='' WHERE thread=? AND
                (status='active' OR id IN (SELECT reminder_id FROM schedule_runs WHERE thread=? AND state='running'))""",
                (thread, thread),
            )
            self._conn.execute(
                "DELETE FROM schedule_outbox WHERE thread=? AND sent_at=''", (thread,)
            )

    # ------------------------------------------------------------------ read
    def get(self, reminder_id: str) -> Reminder | None:
        row = self._conn.execute("SELECT * FROM reminders WHERE id = ?", (reminder_id,)).fetchone()
        return self._row(row) if row else None

    def list(self, status: str | None = "active") -> builtins.list[Reminder]:
        """Active items soonest first; ``None`` for everything (recent finished ones
        included, older finished ones pruned)."""
        if status is None:
            self._prune()
            rows = self._conn.execute(
                "SELECT * FROM reminders ORDER BY status = 'active' DESC, "
                "CASE WHEN next_at = '' THEN last_fired_at ELSE next_at END"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM reminders WHERE status = ? ORDER BY next_at", (status,)
            ).fetchall()
        return [self._row(r) for r in rows]

    def due(self, now: datetime | None = None) -> builtins.list[Reminder]:
        cutoff = _iso(now or _now())
        rows = self._conn.execute(
            "SELECT * FROM reminders WHERE status = 'active' AND next_at != '' AND next_at <= ? "
            "ORDER BY next_at",
            (cutoff,),
        ).fetchall()
        return [self._row(r) for r in rows]

    def _prune(self) -> None:
        self._conn.execute(
            "DELETE FROM reminders WHERE status != 'active' AND last_fired_at != '' "
            "AND last_fired_at < ?",
            (_iso(_now() - _KEEP_DONE),),
        )
        self._conn.execute(
            "DELETE FROM reminders WHERE status = 'cancelled' AND last_fired_at = '' "
            "AND created_at < ?",
            (_iso(_now() - _KEEP_DONE),),
        )
        self._conn.commit()

    @staticmethod
    def _row(row: sqlite3.Row) -> Reminder:
        return Reminder(
            id=row["id"],
            text=row["text"],
            kind=row["kind"],
            thread=row["thread"],
            status=row["status"],
            next_at=row["next_at"],
            repeat=row["repeat"],
            created_at=row["created_at"],
            last_fired_at=row["last_fired_at"],
            fired=int(row["fired"]),
        )
