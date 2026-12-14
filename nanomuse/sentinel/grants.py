"""Approval grants: capabilities the user handed out, bound to a tool and a target.

Muse treats an approval as a strict capability, not a conversational "yes": it is bound to
the connector or destination it was given for, and it has a lifetime. Same here. A grant
key looks like ``web_fetch:example.com``, ``calendar:work`` or ``shell:git``;
a bare tool name matches only calls without an explicit target; it does not cover other targets.

Scopes:

* ``once``         – this one call; nothing is stored
* ``conversation`` – until that conversation is cleared
* ``session``      – until the process exits
* ``24h``      – for a day (persisted)
* ``always``   – until revoked (persisted)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from nanomuse.logger import logger

GrantScope = Literal["once", "conversation", "session", "24h", "always"]
SCOPES: tuple[str, ...] = ("once", "conversation", "session", "24h", "always")
PERSISTED_SCOPES = ("24h", "always")
DAY = 24 * 3600.0


def normalize_scope(scope: str | None) -> str:
    """The scope under its current name; unknown or missing scopes are ``once``."""
    if not scope:
        return "once"
    return scope if scope in SCOPES else "once"


@dataclass
class Grant:
    key: str
    tool: str
    target: str | None
    scope: str
    granted_at: float
    expires_at: float | None = None
    conversation_id: str | None = None

    def active(self, now: float, conversation_id: str | None) -> bool:
        if self.scope == "conversation":
            return self.conversation_id is not None and self.conversation_id == conversation_id
        if self.expires_at is not None and now >= self.expires_at:
            return False
        return True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["granted_at"] = _iso(self.granted_at)
        d["expires_at"] = _iso(self.expires_at) if self.expires_at else None
        return d


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def grant_key(tool: str, target: str | None) -> str:
    return f"{tool}:{target}" if target else tool


class GrantStore:
    """In-memory grants plus a JSON file for the ones that outlive the process."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._grants: list[Grant] = []
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        now = time.time()
        # 只读取当前结构；旧版工具白名单不能变成无目标的永久授权。
        if not isinstance(data, dict) or data.get("version") != 2:
            return
        for item in data.get("grants", []):
            try:
                g = Grant(
                    key=str(item["key"]),
                    tool=str(item.get("tool") or str(item["key"]).split(":", 1)[0]),
                    target=item.get("target"),
                    scope=str(item.get("scope", "always")),
                    granted_at=float(item.get("granted_at") or now),
                    expires_at=(float(item["expires_at"]) if item.get("expires_at") else None),
                )
            except (KeyError, TypeError, ValueError):
                continue
            if (
                g.scope in PERSISTED_SCOPES
                and g.active(now, None)
                and g.key == grant_key(g.tool, g.target)
            ):
                self._grants.append(g)

    def _save(self) -> None:
        if not self.path:
            return
        keep = [
            {
                "key": g.key,
                "tool": g.tool,
                "target": g.target,
                "scope": g.scope,
                "granted_at": g.granted_at,
                "expires_at": g.expires_at,
            }
            for g in self._grants
            if g.scope in PERSISTED_SCOPES
        ]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"version": 2, "grants": keep}, indent=1), "utf-8")

    # ------------------------------------------------------------------ queries
    def _exact(self, key: str, now: float, conversation_id: str | None) -> Grant | None:
        for g in self._grants:
            if g.key == key and g.active(now, conversation_id):
                return g
        return None

    def match(self, key: str, conversation_id: str | None = None) -> Grant | None:
        """工具、完整目标及会话精确匹配，不隐式扩展工具级或管道部分授权。"""
        return self._exact(key, time.time(), conversation_id)

    def active(self, conversation_id: str | None = None) -> list[Grant]:
        now = time.time()
        return [
            g for g in self._grants if g.active(now, conversation_id) or g.scope == "conversation"
        ]

    # ------------------------------------------------------------------ mutations
    def add(
        self, tool: str, target: str | None, scope: str, conversation_id: str | None = None
    ) -> Grant | None:
        """保存完整目标，同名能力在不同会话中的授权各自独立。"""
        scope = normalize_scope(scope)
        if scope == "once":
            return None
        if scope == "conversation" and not conversation_id:
            logger.debug("conversation-scoped grant requested outside one; treating as once")
            return None
        now = time.time()
        grant = Grant(
            key=grant_key(tool, target),
            tool=tool,
            target=target,
            scope=scope,
            granted_at=now,
            expires_at=now + DAY if scope == "24h" else None,
            conversation_id=conversation_id if scope == "conversation" else None,
        )
        # 只替换同一目标及会话的旧授权，不影响其他会话独立作出的决定。
        self._grants = [
            g
            for g in self._grants
            if not (g.key == grant.key and g.conversation_id == grant.conversation_id)
        ]
        self._grants.append(grant)
        if scope in PERSISTED_SCOPES:
            self._save()
        return grant

    def revoke(self, key: str) -> bool:
        before = len(self._grants)
        self._grants = [g for g in self._grants if g.key != key]
        if len(self._grants) != before:
            self._save()
            return True
        return False

    def end_conversation(self, conversation_id: str) -> None:
        """The conversation is over (deleted, cleared, or the run that stood in for one
        ended): its grants go with it."""
        self._grants = [
            g
            for g in self._grants
            if not (g.scope == "conversation" and g.conversation_id == conversation_id)
        ]

    def clear(self) -> None:
        self._grants.clear()
        self._save()

    def purge_expired(self) -> None:
        now = time.time()
        self._grants = [
            g
            for g in self._grants
            if g.scope == "conversation" or g.expires_at is None or now < g.expires_at
        ]


__all__ = [
    "DAY",
    "PERSISTED_SCOPES",
    "SCOPES",
    "Grant",
    "GrantScope",
    "GrantStore",
    "grant_key",
    "normalize_scope",
]
