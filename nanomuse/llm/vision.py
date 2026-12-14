"""为 Qwen 压缩图片、编码 Base64 Data URL，并限制历史截图数量。"""

from __future__ import annotations

import base64
import io
import mimetypes
from functools import lru_cache
from pathlib import Path
from typing import Any

from nanomuse.logger import logger
from nanomuse.schema import Message, Role

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
MAX_SIDE = 1568
# at most this many pixels after scaling (C9): a 4K screenshot is 8 Mpx and 3–8 MB as PNG;
# at 2 Mpx and JPEG 85 it is a few hundred KB and still readable for a hands model
MAX_PIXELS = 2_000_000
MAX_BYTES = 4 * 1024 * 1024  # an image that is still bigger than this after scaling is left out
REMOVED_NOTE = " (screenshot removed to keep the request small)"


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


@lru_cache(maxsize=64)
def _encoded(path: str, mtime_ns: int, size: int) -> tuple[str, str] | None:
    """(media type, base64) for the image at ``path``, scaled down — cached by file state."""
    data = Path(path).read_bytes()
    media = mimetypes.guess_type(path)[0] or "image/jpeg"
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(data)) as opened:
            im: Image.Image = ImageOps.exif_transpose(opened)  # phones store the rotation as a tag
            w, h = im.size
            animated = getattr(opened, "is_animated", False)
            if (
                max(w, h) > MAX_SIDE
                or w * h > MAX_PIXELS
                or len(data) > 1024 * 1024
                or (media == "image/gif" and not animated)
            ):
                scale = min(1.0, MAX_SIDE / max(w, h), (MAX_PIXELS / (w * h)) ** 0.5)
                if scale < 1.0:
                    im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))))
                if media == "image/png" and im.mode in ("RGBA", "LA", "P") and _has_alpha(im):
                    out = io.BytesIO()
                    im.save(out, format="PNG", optimize=True)
                    data, media = out.getvalue(), "image/png"
                else:
                    out = io.BytesIO()
                    im.convert("RGB").save(out, format="JPEG", quality=85, optimize=True)
                    data, media = out.getvalue(), "image/jpeg"
    except Exception as exc:  # noqa: BLE001 — a picture we cannot decode goes as it is
        logger.debug("image {} not scaled ({}); sent as is", path, exc)
    if len(data) > MAX_BYTES:
        return None
    return media, base64.b64encode(data).decode("ascii")


def _has_alpha(im: Any) -> bool:
    try:
        if im.mode == "P":
            return "transparency" in im.info
        low = im.getchannel("A").getextrema()[0]
        return bool(low < 255)
    except Exception:  # noqa: BLE001
        return False


def image_data_url(path: str) -> str | None:
    """A ``data:`` URL for the image, or None when the file is gone or too big."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    encoded = _encoded(path, st.st_mtime_ns, st.st_size)
    if encoded is None:
        return None
    media, b64 = encoded
    return f"data:{media};base64,{b64}"


def content_parts(message: Message) -> str | list[dict[str, object]]:
    """文字和图片组合成 Qwen 接收的原生多模态消息。"""
    if not message.images:
        return message.content or ""
    parts: list[dict[str, object]] = []
    dropped: list[str] = []
    for path in message.images:
        url = image_data_url(path)
        if url is None:
            dropped.append(Path(path).name)
            continue
        parts.append({"type": "image_url", "image_url": {"url": url, "detail": "auto"}})
    text = message.content or ""
    if dropped:
        text += (
            f"\n\n[{len(dropped)} attached image{'s' if len(dropped) != 1 else ''} could not be "
            f"included: {', '.join(dropped)}; missing or too large.]"
        )
    if not parts:
        return text
    return [{"type": "text", "text": text}, *parts]


def keep_newest_images(messages: list[Message], keep: int) -> list[Message]:
    """The same conversation with pictures only on the newest ``keep`` image-bearing
    messages (C9: a hands session adds a screenshot or two per step, and every step sends
    the whole conversation again). Older ones lose their images and say so in a short note,
    so the model still knows a screenshot was there. ``keep <= 0`` keeps everything. Pure:
    copies, never the originals."""
    if keep <= 0:
        return list(messages)
    with_images = [i for i, m in enumerate(messages) if m.role == Role.USER and m.images]
    drop = set(with_images[:-keep]) if len(with_images) > keep else set()
    if not drop:
        return list(messages)
    out: list[Message] = []
    for i, m in enumerate(messages):
        if i in drop:
            out.append(
                m.model_copy(update={"images": None, "content": (m.content or "") + REMOVED_NOTE})
            )
        else:
            out.append(m)
    return out


__all__ = ["IMAGE_SUFFIXES", "content_parts", "image_data_url", "is_image", "keep_newest_images"]
