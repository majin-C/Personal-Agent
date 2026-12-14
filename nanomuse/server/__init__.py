"""局域网服务启动入口：直接运行 Python，不依赖 Electron 或中继服务器。"""

from __future__ import annotations

from nanomuse import loopback
from nanomuse.certs import ensure_ca_bundle
from nanomuse.config import Settings
from nanomuse.server.addresses import access_url, lan_addresses
from nanomuse.server.api import STATIC_DIR, create_app
from nanomuse.server.service import MuseService


def serve(
    settings: Settings, host: str | None = None, port: int | None = None, print_qr: bool = True
) -> None:
    """保留 Windows 回环修复和系统证书初始化，使用 Uvicorn 的标准 asyncio 循环。"""
    import uvicorn

    from nanomuse.stdio import utf8_console

    utf8_console()
    ensure_ca_bundle()
    loopback.install()
    problem = loopback.check()
    if problem:
        raise RuntimeError(problem)
    service = MuseService(settings)
    host = host or settings.server.host
    port = port or settings.server.port
    # 广泛监听时始终单独提供本机入口；本机访问无需依赖 Wi-Fi、VPN 或默认路由选择。
    # 手机链接来自真实网卡，二维码只编码手机能使用的网络入口。
    qr_url: str | None = None
    if host in ("0.0.0.0", "::"):
        version = 4 if host == "0.0.0.0" else 6
        local = "127.0.0.1" if version == 4 else "::1"
        print(f"本机访问链接：{access_url(local, port, service.token)}", flush=True)
        try:
            addresses = lan_addresses(version)
        except RuntimeError:
            print("局域网地址读取失败；本机访问链接仍可使用。", flush=True)
            addresses = []
        for address in addresses:
            url = access_url(address, port, service.token)
            print(f"局域网访问链接：{url}", flush=True)
            if qr_url is None:
                qr_url = url
    else:
        # 指定监听地址时严格使用该地址，避免展示实际上没有监听的回环或其他网卡链接。
        url = access_url(host, port, service.token)
        local_only = host == "localhost" or host == "::1" or host.startswith("127.")
        label = "本机访问链接" if local_only else "访问链接"
        print(f"{label}：{url}", flush=True)
        if not local_only:
            qr_url = url
    if print_qr and qr_url is not None:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(qr_url)
        qr.make(fit=True)
        qr.print_ascii(invert=True)
    uvicorn.run(create_app(settings, service), host=host, port=port, loop="asyncio")


__all__ = ["STATIC_DIR", "MuseService", "create_app", "serve"]
