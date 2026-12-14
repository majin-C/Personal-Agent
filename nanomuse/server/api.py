"""局域网 HTTP/WebSocket 入口：令牌鉴权、任务、审批、停止和工作区文件。"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nanomuse import __version__
from nanomuse.config import Settings
from nanomuse.server.service import MuseService

STATIC_DIR = Path(__file__).parent / "static"


class TaskBody(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    language: str = Field(default="zh", max_length=40)


class ThreadBody(BaseModel):
    title: str = Field(default="", max_length=100)


class ApprovalBody(BaseModel):
    approved: bool
    scope: Literal["once", "task", "always"] = "once"


class ModelBody(BaseModel):
    # 网页明确提交模型和地址；仅保留现有 Chat Completions 协议，不引入服务商分支。
    model_config = {"extra": "forbid"}
    # null 保持当前密钥；空字符串明确清除，之后必须重新填写才能调用模型。
    api_key: str | None = Field(default=None, max_length=4096)
    model: str = Field(min_length=1, max_length=256)
    base_url: str = Field(min_length=1, max_length=2048)


class HandsBody(BaseModel):
    enabled: bool


class WeComBody(BaseModel):
    """只接受当前机器人设置；Secret 留空保留，空字符串明确清除。"""

    model_config = {"extra": "forbid"}
    enabled: bool
    bot_id: str = Field(max_length=500)
    secret: str | None = Field(default=None, max_length=4096)


class PairBody(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$")
    notify: bool = True


def create_app(settings: Settings, service: MuseService | None = None) -> FastAPI:
    svc = service or MuseService(settings)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # 启动与关闭都有明确顺序，测试和真实服务器走完全相同的生命周期。
        try:
            await svc.start()
            yield
        finally:
            await svc.stop()

    app = FastAPI(title="nanoMuse LAN", version=__version__, lifespan=lifespan)
    app.state.service = svc
    if settings.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.server.cors_origins,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    def valid_token(token: str) -> bool:
        return not svc.token or secrets.compare_digest(token.encode(), svc.token.encode())

    def auth(request: Request) -> None:
        # API 只接受 Authorization 头，避免令牌进入 URL、代理日志和浏览器历史。
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header.lower().startswith("bearer ") else ""
        if not valid_token(token):
            raise HTTPException(401, "invalid or missing token")

    protected = [Depends(auth)]

    def require_thread(thread_id: str) -> None:
        if thread_id not in svc.threads:
            raise HTTPException(404, "no such thread")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": svc.started, "version": __version__, "auth": bool(svc.token)}

    @app.get("/api/state", dependencies=protected)
    async def state() -> dict[str, Any]:
        return svc.state()

    @app.post("/api/threads", dependencies=protected)
    async def create_thread(body: ThreadBody) -> dict[str, Any]:
        return svc.create_thread(body.title).meta()

    @app.get("/api/wecom", dependencies=protected)
    async def wecom_state() -> dict[str, Any]:
        return svc.wecom.view()

    @app.get("/api/schedules", dependencies=protected)
    async def schedules() -> dict[str, Any]:
        return svc.scheduler.view()

    @app.post("/api/schedules/{reminder_id}/cancel", dependencies=protected)
    async def cancel_schedule(reminder_id: str) -> dict[str, Any]:
        if not svc.scheduler.cancel(reminder_id):
            raise HTTPException(404, "没有可取消的日程")
        return svc.scheduler.view()

    @app.put("/api/wecom", dependencies=protected)
    async def configure_wecom(body: WeComBody) -> dict[str, Any]:
        try:
            await svc.configure_wecom(body.enabled, body.bot_id, body.secret)
        except ValueError as exc:
            raise HTTPException(
                409 if any(thread.busy for thread in svc.threads.values()) else 400, str(exc)
            ) from exc
        return svc.wecom.view()

    @app.post("/api/wecom/pair", dependencies=protected)
    async def pair_wecom(body: PairBody) -> dict[str, Any]:
        try:
            svc.wecom.pair(body.code, body.notify)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return svc.wecom.view()

    @app.delete("/api/wecom/bindings/{binding_id}", dependencies=protected)
    async def remove_wecom_binding(binding_id: str) -> dict[str, Any]:
        if not svc.wecom.remove(binding_id):
            raise HTTPException(404, "绑定不存在")
        return svc.wecom.view()

    @app.post("/api/threads/{thread_id}/send", dependencies=protected)
    async def send(thread_id: str, body: TaskBody) -> dict[str, Any]:
        require_thread(thread_id)
        try:
            return svc.send(thread_id, body.text, body.language)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/threads/{thread_id}/stop", dependencies=protected)
    async def stop(thread_id: str) -> dict[str, bool]:
        require_thread(thread_id)
        return {"ok": svc.stop_thread(thread_id)}

    @app.get("/api/traces/{trace_id}", dependencies=protected)
    async def evaluation_trace(trace_id: str) -> Any:
        """202 表示仍在采集，200 是已结束的完整记录；不把正在执行误报为成功。"""
        try:
            trace = svc.evaluation_trace(trace_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if trace is not None:
            return trace
        if any(thread.busy and thread.trace_id == trace_id for thread in svc.threads.values()):
            return JSONResponse({"id": trace_id, "status": "running"}, status_code=202)
        raise HTTPException(404, "no such trace")

    @app.post("/api/approvals/{approval_id}", dependencies=protected)
    async def approve(approval_id: str, body: ApprovalBody) -> dict[str, bool]:
        if not svc.decide(approval_id, body.approved, body.scope):
            raise HTTPException(404, "no pending approval with that id")
        return {"ok": True}

    @app.post("/api/holds/{hold_id}/done", dependencies=protected)
    async def resume(hold_id: str) -> dict[str, bool]:
        # 接管浏览器、密码或验证码后，可在原网页恢复等待中的操作。
        hold = svc.app.holds.get(hold_id)
        if hold is None or not hold.open:
            raise HTTPException(404, "no open hold with that id")
        svc.app.holds.done(hold_id)
        return {"ok": True}

    @app.put("/api/model", dependencies=protected)
    async def model(body: ModelBody) -> dict[str, Any]:
        try:
            await svc.configure_model(body.model, body.base_url, body.api_key)
        except ValueError as exc:
            # 和电脑开关、企业微信设置一致：任务占用属于冲突，参数错误才返回 400。
            raise HTTPException(
                409 if any(thread.busy for thread in svc.threads.values()) else 400, str(exc)
            ) from exc
        return svc.settings_view()

    @app.put("/api/hands", dependencies=protected)
    async def hands(body: HandsBody) -> dict[str, Any]:
        if any(t.busy for t in svc.threads.values()):
            raise HTTPException(409, "请先停止正在执行的任务")
        svc.app.set_hands_enabled(body.enabled)
        svc.saved["hands"] = {"enabled": body.enabled}
        from nanomuse.config import save_app_settings

        save_app_settings(svc.data_dir, svc.saved)
        svc.bus.publish({"kind": "settings", "settings": svc.settings_view()})
        return svc.settings_view()

    @app.get("/api/files/{relative:path}", dependencies=protected)
    async def file(relative: str) -> FileResponse:
        # 下载仅限工作区内的普通文件；resolve 同时拦截 ../、绝对路径和越界符号链接。
        root = settings.agent.workspace.resolve()
        target = (root / relative).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(404, "no workspace file")
        if target == svc.data_dir.resolve() or svc.data_dir.resolve() in target.parents:
            raise HTTPException(404, "no workspace file")
        return FileResponse(target, filename=target.name)

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        await ws.accept()
        queue = None
        try:
            # 浏览器 WebSocket 无法设置鉴权头，因此在首帧验证令牌；验证前不发送状态。
            hello = await asyncio.wait_for(ws.receive_json(), timeout=10)
            if (
                not isinstance(hello, dict)
                or hello.get("type") != "auth"
                or not valid_token(str(hello.get("token") or ""))
            ):
                await ws.close(code=4401)
                return
            overflow = asyncio.Event()
            queue = svc.bus.subscribe(overflow=overflow)
            snapshot = {"kind": "hello", **svc.state()}

            async def publish() -> None:
                assert queue is not None
                await ws.send_json(snapshot)
                while not overflow.is_set():
                    await ws.send_json(await queue.get())

            async def receive() -> None:
                # 连接上仅接收存活消息。所有状态变更走有字段校验的 HTTP API。
                async for _ in ws.iter_text():
                    pass

            sender = asyncio.create_task(publish())
            reader = asyncio.create_task(receive())
            lagged = asyncio.create_task(overflow.wait())
            tasks = (sender, reader, lagged)
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                # 独立监听溢出，可以取消卡在网络写入上的发送协程，及时主动关闭连接。
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            if overflow.is_set() and reader not in done:
                await ws.close(code=1013, reason="event backlog; reconnect for a fresh snapshot")
        except (asyncio.CancelledError, WebSocketDisconnect, TimeoutError, ValueError):
            # ASGI 宿主可以在客户端关闭时取消连接任务；子任务已在上方统一清理。
            pass
        finally:
            if queue is not None:
                svc.bus.unsubscribe(queue)

    if STATIC_DIR.is_dir():
        # 已删除的 /api 路径返回 404，不回退到网页，避免隐藏前后端接口错误。
        @app.api_route("/api/{missing:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
        async def missing_api(missing: str) -> None:
            raise HTTPException(404, "unknown API")

        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="web")
    return app
