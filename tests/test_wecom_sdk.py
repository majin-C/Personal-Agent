"""真实可选 SDK 与本地 WebSocket 服务互通，验证平台边界而不连接企业微信。"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest
from PIL import Image

from nanomuse.channels import wecom


async def test_sdk_auth_message_reply_proactive_result_and_media_upload(tmp_path, monkeypatch):
    sdk = pytest.importorskip("wecom_aibot_sdk")
    from websockets.asyncio.server import serve

    packets: list[dict[str, Any]] = []
    messages: asyncio.Queue[wecom.WeComMessage] = asyncio.Queue()
    statuses: list[tuple[str, str]] = []
    # 本地服务没有代理，只接受本机连接；测试使用自己的虚构凭据。
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    async def platform(socket):
        async for raw in socket:
            packet = json.loads(raw)
            packets.append(packet)
            command = packet["cmd"]
            body = (
                {"upload_id": "test-upload"}
                if command == "aibot_upload_media_init"
                else {"media_id": "test-media"}
            )
            await socket.send(
                json.dumps({"headers": packet["headers"], "errcode": 0, "body": body})
            )
            if command == "aibot_subscribe":
                await socket.send(
                    json.dumps(
                        {
                            "cmd": "aibot_msg_callback",
                            "headers": {"req_id": "incoming-task"},
                            "body": {
                                "msgid": "incoming-task",
                                "from": {"userid": "alice"},
                                "msgtype": "text",
                                "text": {"content": "真实 SDK 收到的任务"},
                            },
                        }
                    )
                )

    async with serve(platform, "127.0.0.1", 0) as server:
        address = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"

        def factory(options):
            return sdk.WSClient({**options, "ws_url": address})

        monkeypatch.setattr(wecom, "sdk_client", factory)
        adapter = wecom.WeComClient(
            messages.put, lambda state, detail: statuses.append((state, detail))
        )
        try:
            await adapter.start("test-bot", "test-secret")
            incoming = await asyncio.wait_for(messages.get(), 5)
            assert incoming.sender_id == incoming.chat_id == "alice"
            assert incoming.text == "真实 SDK 收到的任务"
            await adapter.reply(incoming, "收到任务")
            picture = tmp_path / "final.png"
            Image.new("RGB", (8, 8), "blue").save(picture)
            await adapter.send("alice", "任务完成", str(picture))
            assert packets[0]["body"] == {"bot_id": "test-bot", "secret": "test-secret"}
            reply = next(packet for packet in packets if packet["cmd"] == "aibot_respond_msg")
            assert reply["headers"]["req_id"] == "incoming-task"
            assert reply["body"]["stream"]["finish"] is True
            assert reply["body"]["stream"]["content"] == "收到任务"
            sent = [packet["body"] for packet in packets if packet["cmd"] == "aibot_send_msg"]
            assert sent == [
                {"chatid": "alice", "msgtype": "markdown", "markdown": {"content": "任务完成"}},
                {"chatid": "alice", "msgtype": "image", "image": {"media_id": "test-media"}},
            ]
            chunks = [packet for packet in packets if packet["cmd"] == "aibot_upload_media_chunk"]
            assert (
                b"".join(base64.b64decode(packet["body"]["base64_data"]) for packet in chunks)
                == picture.read_bytes()
            )
            assert ("connected", "") in statuses
        finally:
            await adapter.stop()


async def test_sdk_auth_rejection_reports_actual_platform_reason(monkeypatch):
    sdk = pytest.importorskip("wecom_aibot_sdk")
    from websockets.asyncio.server import serve

    async def reject(socket):
        async for raw in socket:
            frame = json.loads(raw)
            await socket.send(
                json.dumps(
                    {"headers": frame["headers"], "errcode": 40013, "errmsg": "invalid bot id"}
                )
            )

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    async with serve(reject, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(
            wecom, "sdk_client", lambda options: sdk.WSClient({**options, "ws_url": url})
        )
        statuses = []
        adapter = wecom.WeComClient(
            asyncio.Queue().put, lambda state, detail: statuses.append((state, detail))
        )
        try:
            async with asyncio.timeout(3):
                with pytest.raises(RuntimeError, match="invalid bot id"):
                    await adapter.start("wrong-bot", "wrong-secret")
            assert any(
                state == "error" and "invalid bot id" in detail for state, detail in statuses
            )
        finally:
            await adapter.stop()
