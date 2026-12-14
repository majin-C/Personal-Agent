"""只验证当前支持的配置初始化与局域网启动命令，不保留已移除的产品子命令。"""

from pathlib import Path

from typer.testing import CliRunner

from nanomuse.cli import app


def test_config_init_does_not_overwrite_existing_file(tmp_path: Path) -> None:
    runner = CliRunner()
    target = tmp_path / "config.toml"
    result = runner.invoke(app, ["config", "init", "--path", str(target)])
    assert result.exit_code == 0, result.output
    original = target.read_text("utf-8")
    assert 'host = "0.0.0.0"' in original
    result = runner.invoke(app, ["config", "init", "--path", str(target)])
    assert result.exit_code != 0
    assert target.read_text("utf-8") == original


def test_serve_help_exposes_lan_options() -> None:
    result = CliRunner().invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    for option in ("--host", "--port", "--config", "--no-qr"):
        assert option in result.output
