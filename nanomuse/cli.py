"""最小命令行入口：初始化配置并启动局域网 Agent 后台。"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nanomuse.config import load_settings

app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(help="配置文件管理")
app.add_typer(config_app, name="config")


@config_app.command("init")
def init_config(path: Annotated[Path, typer.Option("--path")] = Path("config/config.toml")) -> None:
    """从随包示例创建配置；已有配置直接拒绝覆盖。"""
    if path.exists():
        raise typer.BadParameter(f"配置已存在：{path}")
    template = Path(__file__).parent / "config.example.toml"
    if not template.exists():
        template = Path(__file__).parent.parent / "config/config.example.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.read_text("utf-8"), encoding="utf-8")
    typer.echo(f"已创建配置：{path}")


@app.command()
def serve(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", min=1, max=65535)] = None,
    no_qr: Annotated[bool, typer.Option("--no-qr")] = False,
) -> None:
    """启动后台；默认监听局域网并保留令牌鉴权，模型密钥可在网页中配置。"""
    from nanomuse.server import serve as run_server

    run_server(load_settings(config), host=host, port=port, print_qr=not no_qr)
