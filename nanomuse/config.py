"""Configuration loading.

Search order for the TOML config file:

1. explicit path (``--config`` / :func:`load_settings(path)`)
2. ``$NANOMUSE_CONFIG``
3. ``./config/config.toml``
4. ``~/.nanomuse/config.toml``

String values may reference environment variables with ``${VAR}`` or
``${VAR:-default}`` so that secrets never have to live in the file itself.
A handful of ``NANOMUSE_*`` environment variables override the most common
settings (see :func:`_apply_env_overrides`). Whatever was changed from the app
(``<data_dir>/app-settings.json``: model, connectors, MCP servers) is layered on
top; secrets it refers to live in the vault as ``{{vault:NAME}}``.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import AnyHttpUrl, BaseModel, Field, field_validator, model_validator

from nanomuse.logger import logger
from nanomuse.schema import RiskLevel

DEFAULT_DATA_DIR = Path.home() / ".nanomuse"
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class LLMSettings(BaseModel):
    """用户填写的 OpenAI 兼容模型；聊天和电脑操作共用同一份接入配置。"""

    model_config = {"extra": "forbid"}
    # 初次启动允许未配置，以便打开设置页；实际请求前必须补齐三项，不能默认连其他服务。
    model: str = Field(default="", max_length=256)
    base_url: str = Field(default="", max_length=2048)
    api_key: str = ""
    max_tokens: int = Field(default=4096, ge=1)
    temperature: float = Field(default=0.6, ge=0, le=2)
    timeout: float = Field(default=180.0, gt=0)
    max_retries: int = Field(default=5, ge=0)
    stream: bool = True

    @field_validator("model", "api_key")
    @classmethod
    def strip_model_fields(cls, value: str) -> str:
        """表单、文件与环境变量统一去掉首尾空白，密钥内容不写入提示或日志。"""
        return value.strip()

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """复用 Pydantic 校验 HTTP 地址；本地服务可用 HTTP，不在 URL 中携带凭据。"""
        value = value.strip().rstrip("/")
        if not value:
            return ""
        url = AnyHttpUrl(value)
        if url.username is not None or url.password is not None or url.query or url.fragment:
            raise ValueError("API 地址不能包含账号、密码、查询参数或片段，请单独填写 API Key")
        return str(url).rstrip("/")


class TaskBudgetSettings(BaseModel):
    """整项任务共用的额度；价格由使用者提供，不推测模型费率。"""

    # 每项任务默认一千万 token，输入、输出和重试累计；0 仅用于显式关闭该额度。
    max_total_tokens: int = Field(default=10_000_000, ge=0)
    # 整项任务默认三十分钟，包含工具、模型重试和等待审批，嵌套操作共用时限。
    max_seconds: float = Field(default=1800.0, ge=0, allow_inf_nan=False)
    max_cost_usd: float = Field(default=0, ge=0, allow_inf_nan=False)
    input_usd_per_million: float = Field(default=0, ge=0, allow_inf_nan=False)
    output_usd_per_million: float = Field(default=0, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def require_prices(self) -> TaskBudgetSettings:
        """费用限制必须同时覆盖输入、输出，避免遗漏一侧计费而错误放行。"""
        if self.max_cost_usd and (
            not self.input_usd_per_million or not self.output_usd_per_million
        ):
            raise ValueError("启用费用上限时必须填写正数的输入和输出单价（美元/百万token）")
        return self


class AgentSettings(BaseModel):
    name: str = "nanoMuse"
    max_steps: int = Field(default=30, ge=1)
    # 模型重试、工具执行和嵌套屏幕操作均使用本轮同一份预算。
    budget: TaskBudgetSettings = Field(default_factory=TaskBudgetSettings)
    # Where the agent's files live. A relative path is relative to the current directory, which is
    # what a terminal user expects. When nothing is configured, Settings resolves it: a `workspace/`
    # in the current directory when there is one, otherwise `<data_dir>/workspace` — so a runtime
    # started from a read-only place (the desktop shell from /Applications or Program Files, whose
    # working directory may even be /) never tries to create a folder where it cannot.
    workspace: Path = Path("./workspace")
    # Directories outside the workspace the files tool may read and write (e.g. "~/Documents").
    extra_roots: list[Path] = Field(default_factory=list)
    # "auto" → answer in the user's language; or force e.g. "zh" / "en".
    language: str = "auto"
    max_context_messages: int = 80
    # How many of the newest image-bearing messages keep their pictures in a model request.
    # A computer- or phone-hands session adds a screenshot or two per step, and the whole
    # conversation goes up again on every step: a dozen 4K screenshots passed the relay's
    # body limit (0.1.37, 413 too_large). Older ones are replaced by a short note so the
    # model still knows a screenshot was there. 0 = keep every picture.
    max_context_images: int = 4
    show_thinking: bool = False
    # Optional free-text profile injected into the system prompt.
    user_profile: str = ""
    # Extra instructions appended to the system prompt.
    instructions: str = ""


class SentinelRule(BaseModel):
    tool: str = "*"
    # argument name -> glob pattern matched against str(value)
    match: dict[str, str] = Field(default_factory=dict)
    action: Literal["allow", "ask", "deny"] = "ask"
    reason: str = ""


class SentinelSettings(BaseModel):
    # ask    : safe/moderate run freely, sensitive actions need approval (default)
    # strict : moderate *and* sensitive actions need approval
    # auto   : approve everything except explicit deny rules (unattended runs / CI)
    mode: Literal["ask", "strict", "auto"] = "ask"
    always_ask_tools: list[str] = Field(default_factory=lambda: ["shell"])
    always_allow_tools: list[str] = Field(default_factory=list)
    deny_tools: list[str] = Field(default_factory=list)
    # Domains the agent may reach *without* approval even after it has read private
    # data (mirrors Muse's "short list of pre-approved destinations").
    egress_allowlist: list[str] = Field(
        default_factory=lambda: [
            "duckduckgo.com",
            "*.duckduckgo.com",
            "wikipedia.org",
            "*.wikipedia.org",
            "github.com",
            "*.github.com",
            "*.githubusercontent.com",
            "pypi.org",
            "*.pypi.org",
        ]
    )
    rules: list[SentinelRule] = Field(default_factory=list)
    audit_file: Path | None = None
    # Enable taint tracking: once the agent has read private data, network egress to
    # non-allowlisted destinations requires approval.
    taint_tracking: bool = True


class MemorySettings(BaseModel):
    """只使用本地关键词检索，不创建或调用第二个嵌入模型。"""

    enabled: bool = True
    max_inject: int = 20


class CalendarFeedSettings(BaseModel):
    name: str
    # A private .ics link (Google, Outlook, iCloud, Fastmail, Nextcloud all have one) or a
    # local file. The link is usually the secret, so "{{vault:CALENDAR_WORK}}" works here.
    url: str


class CalendarSettings(BaseModel):
    enabled: bool = False
    feeds: list[CalendarFeedSettings] = Field(default_factory=list)
    refresh_minutes: int = 30
    # Working hours, for "when am I free" — local time.
    day_start: str = "09:00"
    day_end: str = "18:00"


class SearchSettings(BaseModel):
    """Who answers ``web_search``. DuckDuckGo needs nothing and is the default; Brave,
    Tavily and Serply want a key, You.com and Parallel take one or go without, SearXNG
    wants the URL of an instance. A failed search falls back to DuckDuckGo once,
    with a note, so a lapsed key does not stop a task."""

    provider: Literal["duckduckgo", "brave", "tavily", "serply", "you", "parallel", "searxng"] = (
        "duckduckgo"
    )
    # Brave / Tavily / Serply, You.com and Parallel optionally. May be a vault placeholder — the app
    # stores it as {{vault:SEARCH_API_KEY}}.
    api_key: str = ""
    # SearXNG: your instance, e.g. "http://127.0.0.1:8080".
    base_url: str = ""
    # False: a failed search fails, instead of going to DuckDuckGo's host as well.
    fallback: bool = True


class ConnectorSettings(BaseModel):
    """当前保留的日历订阅与网页搜索配置。"""

    calendar: CalendarSettings = Field(default_factory=CalendarSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)


class SkillsSettings(BaseModel):
    """Skills: recipes for jobs, as ``SKILL.md`` folders (the Agent Skills format)."""

    enabled: bool = True
    # Where your own skills live; one folder per skill with a SKILL.md inside. Empty →
    # <data_dir>/skills. A skill here with the same name as a built-in one replaces it.
    dir: Path | None = None
    # Built-in skills to leave out (by name).
    disabled: list[str] = Field(default_factory=list)

    @field_validator("dir", mode="before")
    @classmethod
    def _empty_is_unset(cls, v: Any) -> Any:
        return None if isinstance(v, str) and not v.strip() else v


class SandboxSettings(BaseModel):
    """Each ``shell`` / ``python_execute`` call in its own bubblewrap namespace (Linux)."""

    # "auto": bubblewrap when it is installed and works here; "bwrap": insist (a startup
    # error otherwise); "off": commands run unboxed, with the scrubbed environment only.
    mode: Literal["auto", "bwrap", "off"] = "auto"
    # Directories from outside the box that commands may use — the home directory as a
    # whole stays out. `share_read_only` for the programs (a CLI under ~/.nvm), `share`
    # for state a tool must also write (its login, a token it refreshes). Both are bound
    # where they are and, when under the home directory, at the same place under the
    # box's own home, so a tool that looks in $HOME finds them.
    share: list[Path] = Field(default_factory=list)
    share_read_only: list[Path] = Field(default_factory=list)


class TriggerSettings(BaseModel):
    """Triggers start work from the world: new mail, an event about to start, a webhook."""

    # How often the inbox is looked at while a mail trigger is active.
    mail_poll_minutes: int = 5
    # Deliveries to one webhook closer together than this are refused (HTTP 429).
    hook_min_seconds: int = 10


class BrowserSettings(BaseModel):
    """The browser tool. On the phone (the app's local runtime) it is on by default and uses
    the app's own WebView; elsewhere it needs Playwright and is off until turned on."""

    enabled: bool = False
    headless: bool = True
    timeout_ms: int = 30_000
    # "auto": Playwright when installed, else the phone's WebView; or "playwright" / "device"
    backend: Literal["auto", "playwright", "device"] = "auto"
    # the starting user agent + viewport: "desktop", "mobile", or "" for the backend's own
    profile: Literal["", "desktop", "mobile"] = ""


class GUISettings(BaseModel):
    """屏幕操作参数；模型与密钥统一使用主聊天设置。"""

    enabled: bool = False
    # Steps one ``phone_task`` may take on the screen before it has to report back;
    # 0 (the default) is no cap — the task ends when it is done, asks, or is stopped.
    max_steps: int = Field(default=0, ge=0)
    # 独立运行操作器时使用；在 Agent 内调用时继承父任务预算，不重置额度。
    budget: TaskBudgetSettings = Field(default_factory=TaskBudgetSettings)
    # How long to wait for the phone to answer one request (screen or action).
    device_timeout_s: float = 20.0
    # How long a running task waits for a phone whose connection dropped to come back
    # (the Android app and the phone module reconnect within seconds; a page in a browser
    # that was switched away may take longer) before the task is given up. 0 = not at all.
    reconnect_grace_s: float = 30.0
    # Words on a screen (or a target element) that make an action *sensitive*: paying,
    # transferring money, sending, deleting, placing an order. Approval is asked every
    # time; no standing grant covers them. Kept specific on purpose — "支付" alone would
    # match the app name 支付宝 — and an element that is an app's name never counts.
    sensitive_words: list[str] = Field(
        default_factory=lambda: [
            "确认支付",
            "立即支付",
            "确认付款",
            "立即付款",
            "付款",
            "转账",
            "确认订单",
            "提交订单",
            "立即购买",
            "确认下单",
            "发送",
            "删除",
            "注销",
            "解绑",
            "pay now",
            "confirm payment",
            "purchase",
            "transfer",
            "send",
            "delete",
            "confirm order",
            "place order",
        ]
    )


class MCPToolPolicy(BaseModel):
    """What the Sentinel assumes about one tool of an MCP server, when the server's own
    defaults are too coarse::

        [mcp.servers.tools.delete_file]
        risk = "sensitive"

    A field left out keeps the server's value.
    """

    risk: RiskLevel | None = None
    egress: bool | None = None
    reads_private_data: bool | None = None


class MCPServerSettings(BaseModel):
    name: str
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None  # Streamable-HTTP / SSE endpoint
    risk: RiskLevel = RiskLevel.MODERATE
    # Whether a call sends data off this machine. Unset, it is read from the address: a
    # `url` on another host does (every argument travels there), a command or a loopback
    # address does not. Set it to say otherwise.
    egress: bool | None = None
    reads_private_data: bool = False
    # per-tool overrides, by the tool's own name on the server
    tools: dict[str, MCPToolPolicy] = Field(default_factory=dict)
    # seconds the handshake (connect, initialize, the tool list) and one call may take; a
    # server that stops answering is skipped at start, or its call fails, instead of
    # holding the runtime
    connect_timeout_s: float = 30.0
    call_timeout_s: float = 120.0

    @property
    def remote_host(self) -> str | None:
        """The host a `url` points at when it is not this machine, else None."""
        if not self.url:
            return None
        from urllib.parse import urlsplit

        host = (urlsplit(self.url).hostname or "").lower()
        if (
            not host
            or host in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
            or host.startswith("127.")
        ):
            return None
        return host

    @property
    def sends_out(self) -> bool:
        """`egress` as set, else whether the address is on another host."""
        return self.egress if self.egress is not None else self.remote_host is not None


class MCPSettings(BaseModel):
    servers: list[MCPServerSettings] = Field(default_factory=list)


class HandsSettings(BaseModel):
    """Hands on *this* computer's screen — the GUI operator with the machine it runs on
    under it (``computer_screen``, ``computer_act``, ``computer_task``). Off by default;
    the switch is Settings → Hands in the app. The model, the step cap and the sensitive
    words are shared with ``[gui]`` — one vision model serves the phone and the computer.
    """

    enabled: bool = False
    # Windows 自定义别名只指向目录中的真实标识；不接受任意命令或自动学习写入。
    app_aliases: dict[str, str] = Field(default_factory=dict)
    # "auto": the desktop app's operator when it started this runtime, else pyautogui when
    # installed, else xdotool on X11; or "desktop" / "pyautogui" / "xdotool"
    backend: Literal["auto", "desktop", "pyautogui", "xdotool"] = "auto"
    # How the model gives points: "pixels" of the picture it was shown (Qwen2.5-VL and the
    # computer_use dialect), or "norm1000" — a 0–1000 grid over the picture (Qwen3-VL's
    # default, UI-TARS). Boxes ([x1, y1, x2, y2]) are taken either way; their centre counts.
    coords: Literal["pixels", "norm1000"] = "pixels"
    # Where the hands work: "screen" — the whole screen and the system mouse; "window" —
    # one application's window on macOS, events delivered to that process, the person's
    # cursor untouched (nanomuse.computer.mac_window); "auto" — window on macOS as soon as
    # a target application is known, screen everywhere else.
    mode: Literal["auto", "screen", "window"] = "auto"
    # Widest picture handed to the model (the screen itself is operated at full size).
    max_image_width: int = 1600
    # A pause after each action before the next screenshot, so the screen has settled.
    settle_s: float = 0.6


class WeComSettings(BaseModel):
    """企业微信智能机器人长连接；Secret 使用 Vault 引用，不向网页返回。"""

    model_config = {"extra": "forbid"}
    enabled: bool = False
    bot_id: str = ""
    secret: str = ""


class ServerSettings(BaseModel):
    """``nanomuse serve`` — the always-on agent behind the mobile-first web app."""

    # 默认直接向局域网提供访问；认证仍由持久化的访问令牌负责。
    host: str = "0.0.0.0"
    port: int = 8787
    # Require an access token (printed with a QR code on start). Never disable on a shared network.
    auth: bool = True
    token: str = ""  # empty → generated once and stored in <data_dir>/server_token
    # How long an approval card / question may wait for you before it is treated as "deny".
    approval_timeout: float = 3600.0
    # Extra origins allowed to call the API (only needed for the Vite dev server).
    cors_origins: list[str] = Field(default_factory=list)
    # Largest file the app may attach to a message (photos from a phone run 3–12 MB).
    max_upload_mb: int = 25
    # Ask the download mirror's index, then GitHub Releases (once a day, or on "Check now")
    # whether a newer nanoMuse is out, and say so under Settings → About. Nothing is downloaded
    # or reported. NANOMUSE_NO_UPDATE_CHECK=1 also turns it off.
    update_check: bool = False
    # How long the services (tools, MCP servers, the cloud account) may take before the
    # socket opens anyway; past it the app answers and /api/health names the step still running.
    start_grace: float = 4.0


class Settings(BaseModel):
    data_dir: Path = DEFAULT_DATA_DIR
    log_level: str = "INFO"
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    sentinel: SentinelSettings = Field(default_factory=SentinelSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    connectors: ConnectorSettings = Field(default_factory=ConnectorSettings)
    triggers: TriggerSettings = Field(default_factory=TriggerSettings)
    skills: SkillsSettings = Field(default_factory=SkillsSettings)
    sandbox: SandboxSettings = Field(default_factory=SandboxSettings)
    browser: BrowserSettings = Field(default_factory=BrowserSettings)
    gui: GUISettings = Field(default_factory=GUISettings)
    hands: HandsSettings = Field(default_factory=HandsSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    wecom: WeComSettings = Field(default_factory=WeComSettings)
    # Where the settings came from (informational).
    source: str | None = None

    @model_validator(mode="after")
    def _default_workspace(self) -> Settings:
        """No ``agent.workspace`` configured: ``./workspace`` when the current directory has one
        (the terminal user's convention), otherwise ``<data_dir>/workspace``."""
        if "workspace" not in self.agent.model_fields_set and not Path("./workspace").is_dir():
            self.agent.workspace = self.data_dir.expanduser() / "workspace"
        return self

    @property
    def audit_file(self) -> Path:
        return self.sentinel.audit_file or (self.data_dir / "audit.jsonl")

    @property
    def memory_db(self) -> Path:
        return self.data_dir / "memory.db"

    @property
    def goals_db(self) -> Path:
        return self.data_dir / "goals.db"

    @property
    def reminders_db(self) -> Path:
        return self.data_dir / "reminders.db"

    @property
    def triggers_db(self) -> Path:
        return self.data_dir / "triggers.db"

    @property
    def calendar_cache(self) -> Path:
        return self.data_dir / "calendar-cache.json"

    @property
    def skills_dir(self) -> Path:
        """Your own skills, one folder each."""
        return (self.skills.dir or (self.data_dir / "skills")).expanduser()

    @property
    def vault_file(self) -> Path:
        return self.data_dir / "vault.enc"

    @property
    def vault_key_file(self) -> Path:
        return self.data_dir / "vault.key"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.agent.workspace.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- loading
def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            var, default = m.group(1), m.group(2)
            return os.environ.get(var, default if default is not None else "")

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def find_config_file(explicit: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"config file not found: {explicit}")
        return path
    if env_path := os.environ.get("NANOMUSE_CONFIG"):
        candidates.append(Path(env_path).expanduser())
    candidates.append(Path("config/config.toml"))
    candidates.append(DEFAULT_DATA_DIR / "config.toml")
    for path in candidates:
        if path.is_file():
            return path
    return None


def _apply_env_overrides(raw: dict[str, Any]) -> None:
    # 三项接入参数均支持项目专用环境变量，不读取其他应用的通用模型变量。
    for env, key in (
        ("NANOMUSE_LLM_MODEL", "model"),
        ("NANOMUSE_LLM_BASE_URL", "base_url"),
        ("NANOMUSE_LLM_API_KEY", "api_key"),
    ):
        if val := os.environ.get(env):
            raw.setdefault("llm", {})[key] = val
    # 只读取项目专用的企业微信变量；缺省关闭，不自动连接任何机器人。
    for env, key in (("NANOMUSE_WECOM_BOT_ID", "bot_id"), ("NANOMUSE_WECOM_SECRET", "secret")):
        if val := os.environ.get(env):
            raw.setdefault("wecom", {})[key] = val
    if val := os.environ.get("NANOMUSE_WECOM_ENABLED"):
        raw.setdefault("wecom", {})["enabled"] = val.strip().lower() in ("1", "true", "yes", "on")
    if val := os.environ.get("NANOMUSE_DATA_DIR"):
        raw["data_dir"] = val
    if val := os.environ.get("NANOMUSE_WORKSPACE"):
        raw.setdefault("agent", {})["workspace"] = val
    if val := os.environ.get("NANOMUSE_SENTINEL_MODE"):
        raw.setdefault("sentinel", {})["mode"] = val
    if val := os.environ.get("NANOMUSE_LOG_LEVEL"):
        raw["log_level"] = val
    for env, key in (
        ("NANOMUSE_SEARCH_PROVIDER", "provider"),
        ("NANOMUSE_SEARCH_API_KEY", "api_key"),
        ("NANOMUSE_SEARCH_BASE_URL", "base_url"),
    ):
        if val := os.environ.get(env):
            raw.setdefault("connectors", {}).setdefault("search", {})[key] = val
    server = raw.setdefault("server", {})
    if val := os.environ.get("NANOMUSE_SERVER_HOST"):
        server["host"] = val
    if val := os.environ.get("NANOMUSE_SERVER_PORT"):
        if val.strip().isdigit():
            server["port"] = int(val)
        else:
            logger.warning("NANOMUSE_SERVER_PORT={!r} is not a port number; ignored", val)
    if val := os.environ.get("NANOMUSE_SERVER_TOKEN"):
        server["token"] = val
    # turns the browser tool on (the browser Docker image sets it); it never turns it off, so a
    # mounted config.toml keeps the last word otherwise
    if os.environ.get("NANOMUSE_BROWSER_ENABLED", "").strip().lower() in ("1", "true", "yes", "on"):
        raw.setdefault("browser", {})["enabled"] = True
    # on the phone the app's WebView is always there: the browser is on unless turned off
    if os.environ.get("NANOMUSE_DEVICE", "").strip().lower() == "android":
        raw.setdefault("browser", {}).setdefault("enabled", True)
    if val := os.environ.get("NANOMUSE_BROWSER_BACKEND"):
        raw.setdefault("browser", {})["backend"] = val
    gui = raw.setdefault("gui", {})
    if os.environ.get("NANOMUSE_GUI_ENABLED", "").strip().lower() in ("1", "true", "yes", "on"):
        gui["enabled"] = True


APP_SETTINGS_FILE = "app-settings.json"


def load_app_settings(data_dir: Path) -> dict[str, Any]:
    """Settings changed from the app (model, connectors, MCP servers, onboarding state).

    They live in ``<data_dir>/app-settings.json`` and are layered over ``config.toml`` so a
    phone-only setup works without ever editing a file. Secrets are not in here: the app
    stores them in the vault and this file only holds ``{{vault:NAME}}`` references.
    """
    path = data_dir / APP_SETTINGS_FILE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        # a file that cannot be read is not silently a first start: say so in the log, the
        # defaults apply until the next save rewrites it
        logger.warning("{} could not be read ({}); the app's settings are ignored", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_app_settings(data_dir: Path, data: dict[str, Any]) -> None:
    """Write the file whole or not at all: a temporary file next to it, mode 0600 before any
    content is in it, then renamed over the old one, so a crash mid-write cannot leave a
    truncated file that the next start reads as a first start."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / APP_SETTINGS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.touch(mode=0o600, exist_ok=True)
    tmp.write_text(json.dumps({"version": 1, **data}, ensure_ascii=False, indent=1), "utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:  # pragma: no cover
        pass
    tmp.replace(path)


def apply_app_settings(settings: Settings, data: dict[str, Any]) -> None:
    """Layer app-managed settings over ``settings`` in place."""
    if wecom := data.get("wecom"):
        settings.wecom = WeComSettings.model_validate(wecom)
    # 已保存的模型、地址与密钥引用一起覆盖文件配置，重启后继续使用用户选定的接入点。
    if llm := data.get("llm"):
        settings.llm = LLMSettings.model_validate({**settings.llm.model_dump(), **llm})
    if search := data.get("search"):
        web = settings.connectors.search
        if search.get("provider") in (
            "duckduckgo",
            "brave",
            "tavily",
            "serply",
            "you",
            "parallel",
            "searxng",
        ):
            web.provider = search["provider"]
        for key in ("api_key", "base_url"):
            if key in search and search[key] is not None:
                setattr(web, key, str(search[key]).strip().rstrip("/"))
    if calendar := data.get("calendar"):
        cal = settings.connectors.calendar
        if "enabled" in calendar and calendar["enabled"] is not None:
            cal.enabled = bool(calendar["enabled"])
        for key in ("refresh_minutes", "day_start", "day_end"):
            if calendar.get(key) not in (None, ""):
                setattr(cal, key, calendar[key])
        if isinstance(calendar.get("feeds"), list):
            feeds = []
            for raw_feed in calendar["feeds"]:
                try:
                    feeds.append(CalendarFeedSettings.model_validate(raw_feed))
                except ValueError:
                    continue
            # feeds added in the app come after the ones in config.toml; same name → app wins
            names = {f.name for f in feeds}
            cal.feeds = [f for f in cal.feeds if f.name not in names] + feeds
    if skills := data.get("skills"):
        if isinstance(skills.get("disabled"), list):
            off = {str(n) for n in skills["disabled"]}
            settings.skills.disabled = sorted(set(settings.skills.disabled) | off)
    if browser := data.get("browser"):
        if "enabled" in browser:
            settings.browser.enabled = bool(browser["enabled"])
    if gui := data.get("gui"):
        if "enabled" in gui:
            settings.gui.enabled = bool(gui["enabled"])
    if hands := data.get("hands"):
        if "enabled" in hands:
            settings.hands.enabled = bool(hands["enabled"])
        if hands.get("backend") in ("auto", "desktop", "pyautogui", "xdotool"):
            settings.hands.backend = hands["backend"]
        if hands.get("coords") in ("pixels", "norm1000"):
            settings.hands.coords = hands["coords"]
        if hands.get("mode") in ("auto", "screen", "window"):
            settings.hands.mode = hands["mode"]
    for raw_server in (data.get("mcp") or {}).get("servers") or []:
        try:
            server = MCPServerSettings.model_validate(raw_server)
        except ValueError:
            continue
        settings.mcp.servers = [s for s in settings.mcp.servers if s.name != server.name]
        settings.mcp.servers.append(server)


def _field_models(annotation: Any) -> tuple[type[BaseModel] | None, str]:
    """The settings model a field's values are validated as, and how it holds them: ``"one"``,
    ``"list"`` (``list[Model]``) or ``"dict"`` (``dict[str, Model]``). ``None`` for a scalar, a
    free-form ``dict`` or a list of scalars."""
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        for arg in get_args(annotation):
            if arg is not type(None):
                found = _field_models(arg)
                if found[0] is not None:
                    return found
        return None, "one"
    if origin is list:
        (item,) = get_args(annotation) or (Any,)
        return _field_models(item)[0], "list"
    if origin is dict:
        args = get_args(annotation)
        return (_field_models(args[1])[0] if len(args) == 2 else None), "dict"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation, "one"
    return None, "one"


def unknown_keys(
    raw: Mapping[str, Any], model: type[BaseModel] = Settings, prefix: str = ""
) -> list[str]:
    """Dotted paths of the keys in ``raw`` that no settings model has a field for.

    Pydantic drops unknown keys without a word, so a misspelt ``[llm] modle`` or a key from
    another version is read as "not set" and the default applies. Free-form tables
    （例如模型 extra_headers 和 MCP env）仍允许自由键名；已移除的产品配置表会报告未知键。
    """
    fields = model.model_fields
    by_alias = {f.alias: name for name, f in fields.items() if isinstance(f.alias, str)}
    out: list[str] = []
    for key, value in raw.items():
        path = f"{prefix}{key}"
        name = key if key in fields else by_alias.get(key)
        if name is None:
            out.append(path)
            continue
        sub_model, shape = _field_models(fields[name].annotation)
        if sub_model is None:
            continue
        if shape == "list" and isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, Mapping):
                    out.extend(unknown_keys(item, sub_model, f"{path}[{i}]."))
        elif shape == "dict" and isinstance(value, Mapping):
            for sub_key, item in value.items():
                if isinstance(item, Mapping):
                    out.extend(unknown_keys(item, sub_model, f"{path}.{sub_key}."))
        elif shape == "one" and isinstance(value, Mapping):
            out.extend(unknown_keys(value, sub_model, f"{path}."))
    return out


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from TOML (if found) + environment + what was changed in the app."""
    config_file = find_config_file(path)
    raw: dict[str, Any] = {}
    if config_file is not None:
        with config_file.open("rb") as fh:
            raw = tomllib.load(fh)
        for key in unknown_keys(raw):
            logger.warning("{}: unknown key {} is ignored (a typo?)", config_file, key)
    raw = _expand_env(raw)
    _apply_env_overrides(raw)
    settings = Settings.model_validate(raw)
    settings.source = str(config_file) if config_file else "defaults+env"
    settings.data_dir = settings.data_dir.expanduser()
    settings.agent.workspace = settings.agent.workspace.expanduser()
    settings.agent.extra_roots = [p.expanduser() for p in settings.agent.extra_roots]
    settings.sandbox.share = [p.expanduser() for p in settings.sandbox.share]
    settings.sandbox.share_read_only = [p.expanduser() for p in settings.sandbox.share_read_only]
    apply_app_settings(settings, load_app_settings(settings.data_dir))
    return settings


__all__ = [
    "APP_SETTINGS_FILE",
    "AgentSettings",
    "BrowserSettings",
    "CalendarFeedSettings",
    "CalendarSettings",
    "ConnectorSettings",
    "DEFAULT_DATA_DIR",
    "HandsSettings",
    "LLMSettings",
    "MCPServerSettings",
    "MCPSettings",
    "MemorySettings",
    "SandboxSettings",
    "SentinelRule",
    "SentinelSettings",
    "ServerSettings",
    "Settings",
    "SkillsSettings",
    "TriggerSettings",
    "WeComSettings",
    "apply_app_settings",
    "find_config_file",
    "load_app_settings",
    "load_settings",
    "save_app_settings",
    "unknown_keys",
]
