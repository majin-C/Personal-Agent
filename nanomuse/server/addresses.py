"""控制台访问地址：区分本机入口和实际网卡地址，避免代理路由选中虚拟网卡。"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import subprocess
from urllib.parse import urlencode


def access_url(address: str, port: int, token: str) -> str:
    """统一生成浏览器链接；IPv6 加方括号，访问令牌保持在 URL 片段而非查询参数中。"""
    shown = f"[{address}]" if ":" in address else address
    url = f"http://{shown}:{port}/"
    return url + "#" + urlencode({"token": token}) if token else url


def lan_addresses(version: int) -> list[str]:
    """读取当前已配置的网卡地址，不通过外部目标的路由推断局域网地址。

    Windows 复用系统 NetAdapter/NetTCPIP 命令，仅选择已连接的物理网卡和 Preferred
    地址，因此 Meta/TUN、WSL、Hyper-V、VPN 等虚拟网卡不会成为手机二维码的目标。
    其他系统读取主机名已登记的同族地址；各平台都排除回环、链路本地及无效地址。
    查询失败明确报错，由启动入口提示；不生成一个猜测的局域网地址。
    """
    if version not in (4, 6):
        raise ValueError("IP 版本必须为 4 或 6")
    try:
        if os.name == "nt":
            # 使用 Windows 自带的成熟网络管理组件，不新增 Python 网络依赖或手写网卡 ABI。
            # 固定 JSON 数组输出，UTF-8 编码，隐藏只读查询进程；不读取或修改代理设置。
            command = f"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$physical = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' |
    Select-Object -ExpandProperty ifIndex)
$addresses = @(Get-NetIPAddress -AddressFamily IPv{version} -AddressState Preferred |
    Where-Object {{ $_.InterfaceIndex -in $physical }} |
    Sort-Object InterfaceIndex,IPAddress | Select-Object -ExpandProperty IPAddress)
ConvertTo-Json -InputObject $addresses -Compress
"""
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
                timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            addresses = json.loads(result.stdout)
            if not isinstance(addresses, list) or any(
                not isinstance(address, str) for address in addresses
            ):
                raise ValueError("系统网卡查询未返回地址数组")
        else:
            family = socket.AF_INET if version == 4 else socket.AF_INET6
            addresses = [
                item[4][0]
                for item in socket.getaddrinfo(
                    socket.gethostname(), None, family, socket.SOCK_STREAM
                )
            ]
        # 即使网卡处于 Up，尚未分配正常地址时也可能只有 169.254/fe80 地址，不能供此入口使用。
        usable: set[str] = set()
        for address in addresses:
            value = ipaddress.ip_address(address)
            if value.version == version and not (
                value.is_loopback
                or value.is_link_local
                or value.is_unspecified
                or value.is_multicast
            ):
                usable.add(str(value))
        return sorted(usable)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise RuntimeError("无法读取已连接网卡的地址") from exc
