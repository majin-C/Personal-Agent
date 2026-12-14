"""回归验证虚拟路由不会决定控制台链接，QR 与令牌保留正确的访问语义。"""

from __future__ import annotations

import socket
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from nanomuse import server, stdio
from nanomuse.config import Settings
from nanomuse.server import addresses


def test_ipv6_url_and_token_survive_browser_parsing() -> None:
    """令牌中的保留字符不能被误当作查询参数或分隔符，IPv6 地址必须带方括号。"""
    url = addresses.access_url("::1", 8787, "test+token &value")
    parsed = urlsplit(url)
    assert parsed.netloc == "[::1]:8787"
    assert parsed.query == ""
    assert parse_qs(parsed.fragment)["token"] == ["test+token &value"]


def test_windows_reads_addresses_and_excludes_unusable_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """系统枚举结果里的链路本地、回环等地址不能出现在手机入口中。"""
    monkeypatch.setattr(addresses, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    query = Mock(
        return_value=SimpleNamespace(
            stdout='["172.17.173.127", "169.254.2.3", "127.0.0.1", "0.0.0.0", "224.0.0.1", "172.17.173.127"]'
        )
    )
    monkeypatch.setattr(addresses.subprocess, "run", query)
    assert addresses.lan_addresses(4) == ["172.17.173.127"]


@pytest.mark.parametrize("output", ["invalid-json", '{"address":"172.17.173.127"}'])
def test_discovery_errors_are_not_disguised_as_lan_addresses(
    monkeypatch: pytest.MonkeyPatch, output: str
) -> None:
    """系统查询异常必须显式报告，不能把 127.0.0.1 编造为手机可用地址。"""
    monkeypatch.setattr(addresses, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(
        addresses.subprocess, "run", Mock(return_value=SimpleNamespace(stdout=output))
    )
    with pytest.raises(RuntimeError, match="无法读取"):
        addresses.lan_addresses(4)


def test_non_windows_uses_registered_addresses_without_route_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """其他系统读取同族主机地址，IPv4/IPv6 不混用，也不依赖外部 UDP 路由。"""
    monkeypatch.setattr(addresses, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(addresses.socket, "gethostname", lambda: "fixture-host")
    query = Mock(
        return_value=[
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fd00::20", 0, 0, 0)),
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1", 0, 0, 0)),
        ]
    )
    monkeypatch.setattr(addresses.socket, "getaddrinfo", query)
    assert addresses.lan_addresses(6) == ["fd00::20"]
    assert query.call_args.args[2] == socket.AF_INET6


@pytest.fixture
def startup(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """使用模拟服务和服务器检查启动输出，不打开端口、不读取真实令牌或触发日程。"""
    import qrcode
    import uvicorn

    monkeypatch.setattr(stdio, "utf8_console", lambda: None)
    monkeypatch.setattr(server, "ensure_ca_bundle", lambda: None)
    monkeypatch.setattr(server.loopback, "install", lambda: None)
    monkeypatch.setattr(server.loopback, "check", lambda: None)
    monkeypatch.setattr(server, "MuseService", lambda settings: SimpleNamespace(token="test-token"))
    monkeypatch.setattr(server, "create_app", lambda settings, service: "mock-app")
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    qr = Mock()
    qr_factory = Mock(return_value=qr)
    monkeypatch.setattr(qrcode, "QRCode", qr_factory)
    return SimpleNamespace(run=run, qr=qr, qr_factory=qr_factory)


def test_default_binding_prints_local_url_and_uses_lan_for_qr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], startup: SimpleNamespace
) -> None:
    """即使默认路由被 VPN 接管，本机链接固定为回环，手机 QR 使用物理网卡地址。"""
    monkeypatch.setattr(server, "lan_addresses", lambda version: ["172.17.173.127"])
    server.serve(Settings(), host="0.0.0.0", port=8787)
    output = capsys.readouterr().out
    assert "本机访问链接：http://127.0.0.1:8787/#token=test-token" in output
    assert "局域网访问链接：http://172.17.173.127:8787/#token=test-token" in output
    assert "198.18.0.1" not in output
    startup.qr.add_data.assert_called_once_with("http://172.17.173.127:8787/#token=test-token")
    assert startup.run.call_args.kwargs["host"] == "0.0.0.0"


def test_local_only_binding_does_not_advertise_phone_qr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], startup: SimpleNamespace
) -> None:
    """只监听回环时其他设备无法访问；不再生成会把手机指向它自己的二维码。"""
    discovery = Mock(side_effect=AssertionError("should not enumerate interfaces"))
    monkeypatch.setattr(server, "lan_addresses", discovery)
    server.serve(Settings(), host="127.0.0.1", port=8787)
    assert "本机访问链接：http://127.0.0.1:8787/" in capsys.readouterr().out
    discovery.assert_not_called()
    startup.qr_factory.assert_not_called()


def test_explicit_network_binding_never_advertises_unbound_localhost(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], startup: SimpleNamespace
) -> None:
    """用户指定单个网卡监听时，不能展示服务器实际上未监听的回环链接。"""
    discovery = Mock(side_effect=AssertionError("should not enumerate interfaces"))
    monkeypatch.setattr(server, "lan_addresses", discovery)
    server.serve(Settings(), host="172.17.173.127", port=8787)
    output = capsys.readouterr().out
    assert "访问链接：http://172.17.173.127:8787/" in output
    assert "127.0.0.1" not in output
    discovery.assert_not_called()


def test_ipv6_wildcard_never_advertises_ipv4_link(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], startup: SimpleNamespace
) -> None:
    """IPv6 监听使用 IPv6 链接，不能依赖操作系统是否允许双栈来猜测 IPv4 可达性。"""
    discovery = Mock(return_value=["fd00::20"])
    monkeypatch.setattr(server, "lan_addresses", discovery)
    server.serve(Settings(), host="::", port=8787)
    output = capsys.readouterr().out
    assert "本机访问链接：http://[::1]:8787/" in output
    assert "局域网访问链接：http://[fd00::20]:8787/" in output
    assert "127.0.0.1" not in output
    discovery.assert_called_once_with(6)


def test_failed_discovery_keeps_explicit_local_entry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], startup: SimpleNamespace
) -> None:
    """枚举失败仍提供正确本机入口并报告原因，不输出猜测的局域网链接和二维码。"""
    monkeypatch.setattr(server, "lan_addresses", Mock(side_effect=RuntimeError("unavailable")))
    server.serve(Settings(), host="0.0.0.0", port=8787)
    output = capsys.readouterr().out
    assert "本机访问链接：http://127.0.0.1:8787/" in output
    assert "局域网地址读取失败" in output
    assert "局域网访问链接：" not in output
    startup.qr_factory.assert_not_called()
    startup.run.assert_called_once()
