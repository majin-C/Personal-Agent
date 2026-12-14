from __future__ import annotations

from pathlib import Path

import pytest

from nanomuse.config import Settings, load_settings


def test_missing_explicit_config_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.toml")


def test_bad_server_port_in_the_environment_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("NANOMUSE_SERVER_PORT", "eight")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'data_dir = "{(tmp_path / "data").as_posix()}"\n')
    assert load_settings(cfg).server.port == Settings().server.port
    monkeypatch.setenv("NANOMUSE_SERVER_PORT", "8123")
    assert load_settings(cfg).server.port == 8123


def test_workspace_defaults_under_the_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """No ``agent.workspace``: ``./workspace`` only when the current directory has one (the
    terminal user's convention); otherwise inside the data directory, wherever the process was
    started — a launcher's cwd may be Program Files or System32 (the 0.1.21 Windows failure)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("NANOMUSE_WORKSPACE", raising=False)
    monkeypatch.setenv("NANOMUSE_DATA_DIR", str(tmp_path / "data"))
    assert load_settings().agent.workspace == tmp_path / "data" / "workspace"

    (tmp_path / "workspace").mkdir()
    assert load_settings().agent.workspace == Path("./workspace")

    monkeypatch.setenv("NANOMUSE_WORKSPACE", str(tmp_path / "elsewhere"))
    assert load_settings().agent.workspace == tmp_path / "elsewhere"
    monkeypatch.delenv("NANOMUSE_WORKSPACE")
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f'data_dir = "{(tmp_path / "data").as_posix()}"\n[agent]\nworkspace = "./mine"\n'
    )
    assert load_settings(cfg).agent.workspace == Path("./mine")


def test_unknown_keys_are_named_and_the_rest_still_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pydantic drops a key it has no field for without a word; a misspelt key would read as
    "not set". The loader names each one, with its path, and the free-form tables and the
    已删除的渠道配置必须被标记为未知键，不能悄悄接受旧接口。"""
    from nanomuse.config import unknown_keys

    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f'''
data_dir = "{(tmp_path / "data").as_posix()}"
dat_dir = "typo"
[llm]
modle = "x"
max_tokens = 8192
[[sentinel.rules]]
tool = "shell"
matc = {{}}
[[mcp.servers]]
name = "s"
urll = "http://localhost:1"
[mcp.servers.env]
ANY = "1"
[mcp.servers.tools.read]
risk = "safe"
rsk = "x"
[channels.telegram]
enabled = true
anything = 1
'''
    )
    with cfg.open("rb") as fh:
        import tomllib

        assert unknown_keys(tomllib.load(fh)) == [
            "dat_dir",
            "llm.modle",
            "sentinel.rules[0].matc",
            "mcp.servers[0].urll",
            "mcp.servers[0].tools.read.rsk",
            "channels",
        ]

    warnings: list[str] = []
    from nanomuse.logger import logger

    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        with pytest.raises(ValueError, match="modle"):
            load_settings(cfg)
    finally:
        logger.remove(sink)
    assert [w for w in warnings if "llm.modle" in w and "ignored" in w]
    assert [w for w in warnings if "channels" in w]


def test_custom_model_settings_and_dedicated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """文件、项目专用变量和已保存参数按优先级生效，不读取其他程序的通用密钥。"""
    from nanomuse.config import apply_app_settings

    cfg = tmp_path / "config.toml"
    # 配置文件也指向临时数据目录，避免读取用户实际保存的模型设置。
    cfg.write_text(
        f'data_dir = "{(tmp_path / "data").as_posix()}"\n[llm]\napi_key = "${{TEST_KEY:-}}"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_KEY", "file-key")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "wrong-key")
    monkeypatch.setenv("NANOMUSE_LLM_MODEL", "other")
    monkeypatch.setenv("NANOMUSE_LLM_BASE_URL", "https://other.example/v1")
    settings = load_settings(cfg)
    assert settings.llm.api_key == "file-key"
    assert (settings.llm.model, settings.llm.base_url) == ("other", "https://other.example/v1")
    monkeypatch.setenv("NANOMUSE_LLM_API_KEY", "dedicated-key")
    assert load_settings(cfg).llm.api_key == "dedicated-key"
    apply_app_settings(
        settings,
        {
            "llm": {
                "model": "saved-model",
                "base_url": "http://localhost:8000/v1/",
                "api_key": "saved-key",
            }
        },
    )
    assert (
        settings.llm.model == "saved-model" and settings.llm.base_url == "http://localhost:8000/v1"
    )
    assert settings.llm.api_key == "saved-key"
    monkeypatch.setenv("NANOMUSE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("NANOMUSE_WORKSPACE", str(tmp_path / "ws"))
    assert load_settings(cfg).agent.workspace == tmp_path / "ws"
    assert load_settings(cfg).data_dir == tmp_path / "data"


@pytest.mark.parametrize("field", ["provider", "tool_mode", "vision", "proxy", "extra_body"])
def test_removed_model_options_are_rejected(field: str):
    """不接受旧配置，不构造兼容层。"""
    from nanomuse.config import LLMSettings

    with pytest.raises(ValueError, match="Extra inputs"):
        LLMSettings.model_validate({field: "unused"})


@pytest.mark.parametrize(
    "address",
    ["file:///tmp/model", "not-a-url", "https://user:pass@host/v1", "https://host/v1?key=secret"],
)
def test_invalid_model_endpoint_is_rejected(address: str):
    """接入地址只接受无内嵌凭据的 HTTP(S) URL，凭据必须使用独立密钥字段。"""
    from nanomuse.config import LLMSettings

    with pytest.raises(ValueError):
        LLMSettings(base_url=address)
