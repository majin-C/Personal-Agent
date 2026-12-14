"""固定 Qwen 的附件检查：图片压缩和原生多模态消息，PDF 仍按文本读取。"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from PIL import Image

from nanomuse.agent import Incoming, MuseAgent
from nanomuse.config import LLMSettings, Settings
from nanomuse.llm import MockLLM
from nanomuse.llm import openai_chat as chat_mod
from nanomuse.llm.openai_chat import OpenAIChatLLM
from nanomuse.llm.vision import (
    REMOVED_NOTE,
    content_parts,
    image_data_url,
    keep_newest_images,
)
from nanomuse.schema import Attachment, LLMResponse, Message
from nanomuse.sentinel import AuditLog, Sentinel
from nanomuse.tools import Files, Terminate, ToolCollection
from nanomuse.ui import HeadlessUI


def make_pdf(text: str) -> bytes:
    """A one-page PDF with a text layer, by hand, with a proper xref."""
    content = f"BT /F1 18 Tf 20 100 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


PDF = make_pdf("Rent due on the 5th, 2400 CNY")


def png_bytes(w: int = 40, h: int = 30, color: str = "red", alpha: bool = False) -> bytes:
    im = Image.new("RGBA" if alpha else "RGB", (w, h), color)
    if alpha:
        im.putpixel((0, 0), (0, 0, 0, 0))
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


def jpeg_bytes(w: int, h: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), "blue").save(out, format="JPEG", quality=90)
    return out.getvalue()


class FakeChat:
    """A Chat Completions endpoint that records requests and can refuse pictures."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.refuse_images = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        pictures = any(
            isinstance(m.get("content"), list)
            and any(p.get("type") == "image_url" for p in m["content"])
            for m in body["messages"]
        )
        if pictures and self.refuse_images:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Invalid content type. image_url is not supported",
                        "type": "invalid_request_error",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "I see a red square" if pictures else "text only",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def make(**kw: Any) -> AsyncOpenAI:
            kw["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
            return AsyncOpenAI(**kw)

        monkeypatch.setattr(chat_mod, "AsyncOpenAI", make)


@pytest.fixture()
def fake_chat(monkeypatch: pytest.MonkeyPatch) -> FakeChat:
    f = FakeChat()
    f.install(monkeypatch)
    return f


# ----------------------------------------------------------------------------- pieces
def test_attachment_kinds_and_description():
    assert Attachment.kind_of("IMG_0042.JPG") == "image"
    assert Attachment.kind_of("lease.pdf") == "pdf"
    assert Attachment.kind_of("costs.csv") == "data"
    assert Attachment.kind_of("notes.md") == "text"
    assert Attachment.kind_of("archive.zip") == "other"
    assert Attachment(path="a/b.pdf", name="b.pdf", size=1536, kind="pdf").describe() == "PDF, 2 KB"
    assert (
        Attachment(path="a/p.jpg", name="p.jpg", size=3 * 1024 * 1024, kind="image").describe()
        == "image, 3.0 MB"
    )
    assert (
        Attachment(
            path="a/x.bin", name="x.bin", size=12, kind="other", mime="application/x-y"
        ).describe()
        == "application/x-y, 12 B"
    )


def test_images_are_scaled_and_encoded(tmp_path: Path):
    small = tmp_path / "small.png"
    small.write_bytes(png_bytes())
    url = image_data_url(str(small))
    assert url and url.startswith("data:image/png;base64,")  # small: as it is
    big = tmp_path / "photo.jpg"
    big.write_bytes(jpeg_bytes(4000, 3000))
    url = image_data_url(str(big))
    assert url and url.startswith("data:image/jpeg;base64,")
    import base64

    scaled = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(scaled.size) == 1568 and scaled.size == (1568, 1176)
    # a big PNG with transparency stays PNG when scaled
    alpha = tmp_path / "shot.png"
    alpha.write_bytes(png_bytes(2000, 1000, alpha=True))
    url = image_data_url(str(alpha))
    assert url and url.startswith("data:image/png;base64,")
    assert image_data_url(str(tmp_path / "gone.png")) is None


def test_screenshots_are_kept_under_two_megapixels(tmp_path: Path):
    """C9: a 4K screenshot (PNG, 8 Mpx) goes to the model at ≤ 2 Mpx as JPEG 85; a square
    one, whose longest side alone would pass, is scaled by its area."""
    import base64

    shot = tmp_path / "screen.png"
    shot.write_bytes(png_bytes(3840, 2160))
    url = image_data_url(str(shot))
    assert url and url.startswith("data:image/jpeg;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    scaled = Image.open(io.BytesIO(raw))
    w, h = scaled.size
    assert w * h <= 2_000_000 and abs(w / h - 16 / 9) < 0.01 and len(raw) < 1024 * 1024
    square = tmp_path / "square.png"
    square.write_bytes(png_bytes(1500, 1500))  # 2.25 Mpx, longest side under 1568
    url = image_data_url(str(square))
    assert url and url.startswith("data:image/jpeg;base64,")
    w, h = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size
    assert w * h <= 2_000_000 and w == h


def test_only_the_newest_images_stay_in_the_request():
    """C9: a hands run adds a screenshot per step; the request keeps the newest four."""
    msgs = [Message.system("s")]
    for i in range(6):
        msgs.append(Message.assistant(tool_calls=None, content=f"step {i}"))
        msgs.append(
            Message.user(
                "[The screenshot that goes with the tool result above.]", images=[f"/shots/{i}.png"]
            )
        )
    msgs.append(Message.user("and now?"))
    out = keep_newest_images(msgs, 4)
    kept = [m.images[0] for m in out if m.images]
    assert kept == ["/shots/2.png", "/shots/3.png", "/shots/4.png", "/shots/5.png"]
    dropped = [
        m
        for m in out
        if m.role.value == "user"
        and m.images is None
        and m.content
        and m.content.endswith(REMOVED_NOTE)
    ]
    assert len(dropped) == 2 and dropped[0].content.startswith("[The screenshot")
    # the originals are untouched, the text-only user message too; 0 keeps everything
    assert all(m.images for m in msgs if "screenshot" in (m.content or ""))
    assert out[-1].content == "and now?" and out[-1].images is None
    assert keep_newest_images(msgs, 0) == msgs and keep_newest_images(msgs, 6) == msgs


def test_content_parts_and_the_note(tmp_path: Path):
    pic = tmp_path / "a.png"
    pic.write_bytes(png_bytes())
    m = Message.user("what is this?", images=[str(pic), str(tmp_path / "missing.png")])
    parts = content_parts(m)
    assert (
        isinstance(parts, list) and parts[0]["type"] == "text" and parts[1]["type"] == "image_url"
    )
    assert "missing.png" in str(parts[0]["text"]) and "could not be included" in str(
        parts[0]["text"]
    )
    assert content_parts(Message.user("plain")) == "plain"


# ----------------------------------------------------------------------------- the provider
async def test_chat_sends_images_when_the_model_takes_them(fake_chat: FakeChat, tmp_path: Path):
    pic = tmp_path / "a.png"
    pic.write_bytes(png_bytes())
    llm = OpenAIChatLLM(
        LLMSettings(
            model="test-model", base_url="https://model.example/v1", api_key="k", stream=False
        )
    )
    resp = await llm.ask([Message.system("s"), Message.user("what is this?", images=[str(pic)])])
    assert resp.content == "I see a red square"
    sent = fake_chat.requests[0]["messages"][1]["content"]
    assert sent[0] == {"type": "text", "text": "what is this?"}
    assert sent[1]["image_url"]["url"].startswith("data:image/png;base64,")
    await llm.close()


# ----------------------------------------------------------------------------- the agent
async def test_agent_message_with_attachments(settings: Settings):
    ws = settings.agent.workspace
    (ws / "attachments" / "2026-09-23").mkdir(parents=True)
    (ws / "attachments" / "2026-09-23" / "receipt.jpg").write_bytes(jpeg_bytes(50, 50))
    (ws / "attachments" / "2026-09-23" / "lease.pdf").write_bytes(PDF)
    files = [
        Attachment(
            path="attachments/2026-09-23/receipt.jpg", name="receipt.jpg", size=1200, kind="image"
        ),
        Attachment(path="attachments/2026-09-23/lease.pdf", name="lease.pdf", size=2, kind="pdf"),
    ]
    ui = HeadlessUI()
    audit = AuditLog(settings.audit_file)
    llm = MockLLM([LLMResponse(content="Got them.")])
    agent = MuseAgent(
        settings,
        llm,
        ToolCollection(Terminate()),
        Sentinel(settings.sentinel, audit, ui),
        ui,
        audit,
    )
    await agent.run("file these", files=files)
    sent = llm.calls[0]["messages"][-1]
    assert sent.content.startswith(
        "file these\n\n[Attached files]\n- attachments/2026-09-23/receipt.jpg (image, 1 KB)"
    )
    assert "lease.pdf (PDF, 2 B)" in sent.content and "`files` action=read" in sent.content
    assert sent.images == [str(ws / "attachments/2026-09-23/receipt.jpg")]
    # attachments alone are a message too
    assert agent.user_message("", files[:1]).content.startswith("[Attached files]")
    assert agent.user_message("hi").images is None
    # the inbox carries them as well
    import asyncio

    agent.inbox = asyncio.Queue()
    agent.inbox.put_nowait(Incoming("and this", files[:1]))
    agent.inbox.put_nowait("plain")
    assert agent._drain_inbox() == 2
    assert agent.messages[-2].images and agent.messages[-1].content == "plain"


def test_pdf_read_as_text(settings: Settings):
    ws = settings.agent.workspace
    (ws / "lease.pdf").write_bytes(PDF)
    tool = Files(workspace=ws)
    import asyncio

    out = asyncio.run(tool.execute(action="read", path="lease.pdf"))
    assert out.ok and "--- page 1 of 1 ---" in out.output and "Rent due on the 5th" in out.output
    # a PDF without a text layer says so
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with (ws / "scan.pdf").open("wb") as fh:
        w.write(fh)
    out = asyncio.run(tool.execute(action="read", path="scan.pdf"))
    assert out.ok and "no text layer" in out.output


# ----------------------------------------------------------------------------- the API
def events_of(
    client: TestClient, thread: str = "main", kind: str | None = None
) -> list[dict[str, Any]]:
    evs = client.get(f"/api/threads/{thread}/events").json()["events"]
    return [e for e in evs if kind is None or e["type"] == kind]


def wait_for(pred, timeout: float = 5.0):  # noqa: ANN001
    deadline = time.time() + timeout
    while time.time() < deadline:
        if value := pred():
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


async def test_image_rejection_is_reported_without_text_retry(fake_chat: FakeChat, tmp_path: Path):
    """请求带图片失败时应明确报错，不能偷偷删图让 Agent 猜测屏幕。"""
    import openai

    fake_chat.refuse_images = True
    pic = tmp_path / "a.png"
    pic.write_bytes(png_bytes())
    llm = OpenAIChatLLM(
        LLMSettings(
            model="test-model", base_url="https://model.example/v1", api_key="k", stream=False
        )
    )
    try:
        with pytest.raises(openai.BadRequestError):
            await llm.ask([Message.user("what is this?", images=[str(pic)])])
        assert len(fake_chat.requests) == 1
    finally:
        await llm.close()
