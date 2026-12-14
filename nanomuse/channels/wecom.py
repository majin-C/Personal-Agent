"""复用原项目的企业微信长连接 SDK，仅负责平台消息收发和连接状态。"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

WS_HOST = "openws.work.weixin.qq.com"


class SDKLog:
    """接收 SDK 的公开日志接口，把只写日志的认证错误交给上层脱敏展示。"""

    def __init__(self, error: Callable[[str], None]):
        self.report = error

    def debug(self, message: str, *args: Any) -> None:
        # SDK 的调试消息可能包含完整认证帧，不能记录到文件或网页。
        pass

    def info(self, message: str, *args: Any) -> None:
        pass

    def warn(self, message: str, *args: Any) -> None:
        pass

    def error(self, message: str, *args: Any) -> None:
        self.report(message % args if args else message)


@dataclass
class WeComMessage:
    """只传递路由必需的信息；机器人凭据不会进入 Agent 的输入。"""

    chat_id: str
    sender_id: str
    text: str
    frame: Any
    welcome: bool = False


def sdk_client(options: dict[str, Any]) -> Any:
    """按需加载原项目使用的 SDK，未启用企业微信时不要求安装可选依赖。"""
    from wecom_aibot_sdk import WSClient

    return WSClient(options)


class WeComClient:
    """平台适配器；权限、配对、会话和审批统一交给服务层处理。"""

    def __init__(
        self,
        receive: Callable[[WeComMessage], Awaitable[None]],
        status: Callable[[str, str], None],
    ):
        self.receive = receive
        self.status = status
        self.client: Any = None
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._settled = asyncio.Event()
        self._connected = False
        self._error = ""

    async def start(self, bot_id: str, secret: str) -> None:
        """只对企业微信 WebSocket 绕过代理，模型和其他网络请求保持原有代理设置。"""
        for key in ("NO_PROXY", "no_proxy"):
            hosts = [host.strip() for host in os.environ.get(key, "").split(",") if host.strip()]
            if WS_HOST not in hosts:
                os.environ[key] = ",".join([*hosts, WS_HOST])
        self.client = sdk_client(
            {
                "bot_id": bot_id,
                "secret": secret,
                "reconnect_interval": 1000,
                "max_reconnect_attempts": -1,
                "heartbeat_interval": 30000,
                "logger": SDKLog(self._sdk_error),
            }
        )
        self.client.on("authenticated", self._authenticated)
        self.client.on("disconnected", self._disconnected)
        self.client.on("error", self._failed)
        for kind in ("text", "voice", "mixed", "image", "file"):
            self.client.on(f"message.{kind}", self._message)
        self.client.on("event.enter_chat", self._welcome)
        await self.client.connect_async()
        try:
            await asyncio.wait_for(self._settled.wait(), timeout=20)
        except TimeoutError:
            # SDK 对部分认证拒绝只记日志，不触发 error 回调，因此给出可操作的提示。
            raise RuntimeError(
                "企业微信认证超时，请核对 Bot ID 和 Secret，并确认机器人使用长连接模式"
            ) from None
        if not self._connected:
            raise RuntimeError(self._error or "企业微信未通过机器人认证")

    async def stop(self) -> None:
        """关闭 SDK 的心跳、接收和重连任务，避免保存新配置后留下第二条连接。"""
        client, self.client = self.client, None
        self._connected = False
        if client is not None:
            await asyncio.wait_for(client.disconnect(), timeout=10)

    async def _authenticated(self, frame: Any) -> None:
        self._connected = True
        self._error = ""
        self._settled.set()
        self.status("connected", "")

    async def _disconnected(self, frame: Any) -> None:
        self._connected = False
        if getattr(frame, "body", "") != "manual_disconnect":
            self.status("connecting", "企业微信连接中断，SDK 正在重连")

    async def _failed(self, frame: Any) -> None:
        body = getattr(frame, "body", {})
        self._error = (
            str(body.get("errmsg") or body.get("error") or "企业微信连接失败")
            if isinstance(body, dict)
            else str(body)
        )
        self._sdk_error(self._error)

    def _sdk_error(self, detail: str) -> None:
        """SDK 认证拒绝没有 error 事件，仍可立即停止等待并显示平台的具体原因。"""
        self._error = detail
        self._settled.set()
        self.status("error", detail)

    async def _welcome(self, frame: Any) -> None:
        await self._dispatch(frame, welcome=True)

    async def _message(self, frame: Any) -> None:
        await self._dispatch(frame, welcome=False)

    async def _dispatch(self, frame: Any, *, welcome: bool) -> None:
        """忽略平台重投的消息，防止一条任务因网络重试被执行多次。"""
        body = frame.body
        if not isinstance(body, dict):
            return
        sender = str((body.get("from") or {}).get("userid") or "")
        chat = str(body.get("chatid") or sender)
        message_id = str(body.get("msgid") or "")
        if not sender or not chat or (not welcome and not message_id):
            return
        if message_id:
            if message_id in self._seen:
                return
            self._seen[message_id] = None
            while len(self._seen) > 1000:
                self._seen.popitem(last=False)
        kind = str(body.get("msgtype") or "text")
        text = (
            str((body.get(kind) or {}).get("content") or "").strip()
            if kind in ("text", "voice")
            else ""
        )
        if kind == "mixed":
            text = " ".join(
                str((item.get("text") or {}).get("content") or "")
                for item in (body.get("mixed") or {}).get("msg_item", [])
                if isinstance(item, dict) and item.get("msgtype") == "text"
            ).strip()
        await self.receive(WeComMessage(chat, sender, text, frame, welcome))

    @staticmethod
    def _summary(text: str) -> str:
        """通知控制在单条消息长度内，完整模型回复仍保存在网页会话中。"""
        encoded = text.encode("utf-8")
        if len(encoded) <= 3800:
            return text
        return (
            encoded[:3600].decode("utf-8", errors="ignore")
            + "\n\n（内容较长，完整结果请在网页会话查看。）"
        )

    async def reply(self, message: WeComMessage, text: str) -> None:
        """接收确认及时回复原消息；最终结果使用主动消息，不依赖旧回调的有效期。"""
        if self.client is None:
            raise RuntimeError("企业微信未连接")
        if message.welcome:
            await self.client.reply_welcome(
                message.frame, {"msgtype": "text", "text": {"content": self._summary(text)}}
            )
        else:
            await self.client.reply_stream(
                message.frame, f"reply_{uuid4().hex[:12]}", self._summary(text), finish=True
            )

    async def send(self, chat_id: str, text: str, image: str = "") -> None:
        """主动推送摘要及可选最终截图；发送失败直接上报，不切换其他发送协议。"""
        if self.client is None or not self._connected:
            raise RuntimeError("企业微信尚未连接，通知未发送")
        if text:
            await self.client.send_message(
                chat_id, {"msgtype": "markdown", "markdown": {"content": self._summary(text)}}
            )
        if image:
            await self.client.send_media_message(chat_id, image)
