"""Windows 本地应用目录、名称解析和受约束的原生启动；不执行模型提供的命令。"""

from __future__ import annotations

import asyncio
import ntpath
import os
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from nanomuse.llm.budget import check_budget

CACHE_SECONDS = 300
_BLOCKED = re.compile(
    r"卸载|uninstall|remove\s+program|command\s+prompt|powershell|终端|命令提示符|windows\s+terminal|\b(?:python|cmd|pwsh|wscript|cscript|mshta|bash)(?:\s|\d|$)",
    re.I,
)
_COMMANDS = {
    "cmd",
    "powershell",
    "pwsh",
    "wscript",
    "cscript",
    "mshta",
    "rundll32",
    "regsvr32",
    "shutdown",
    "taskkill",
    "bash",
    "sh",
    "python",
    "pythonw",
    "conhost",
    "wt",
}
_FAMILIES = (
    ("微信", "wechat", "weixin"),
    ("腾讯会议", "wemeet", "tencent meeting", "voov meeting"),
    ("google chrome", "chrome", "谷歌浏览器"),
    ("microsoft edge", "edge", "微软浏览器"),
    ("visual studio code", "vscode", "vs code"),
    ("microsoft excel", "excel"),
    ("microsoft word", "word"),
    ("microsoft powerpoint", "powerpoint", "ppt"),
)


def normalize(text: str) -> str:
    """只统一书写差异；保留版本、渠道和括号中的区分信息。"""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def executable_key(path: str) -> str:
    return ntpath.normcase(ntpath.normpath(path))


@dataclass(frozen=True)
class AppEntry:
    """目录冻结快照；启动参数只来自本机元数据，不来自模型。"""

    app_id: str
    name: str
    executable: str = ""
    aumid: str = ""
    shortcut: str = ""
    arguments: str = ""
    working_dir: str = ""
    sources: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    file_stamp: tuple[int, int, int] | None = None

    @property
    def signature(self) -> tuple[Any, ...]:
        # 普通字段比较即可判断审批期间入口是否改变，不计算文件哈希。
        return (
            executable_key(self.executable) if self.executable else "",
            self.aumid,
            self.arguments,
            self.working_dir,
            self.file_stamp,
        )


def make_entry(
    name: str,
    *,
    executable: str = "",
    aumid: str = "",
    shortcut: str = "",
    arguments: str = "",
    working_dir: str = "",
    source: str = "",
) -> AppEntry | None:
    """统一过滤非应用入口；相同程序的不同固定启动参数保持为不同候选。"""
    if not name.strip() or _BLOCKED.search(name):
        return None
    if executable:
        if executable.startswith("\\\\"):
            return None
        stem = ntpath.splitext(ntpath.basename(executable))[0].casefold()
        if not executable.lower().endswith(".exe") or stem in _COMMANDS or _BLOCKED.search(stem):
            return None
        # Chrome 的快捷方式来源标记不改变所打开的应用；保留原始参数供启动和变更校验。
        identity_arguments = (
            re.sub(r"(?:^|\s)--source-shortcut-location=[^\s]+", "", arguments).strip()
            if stem in {"chrome", "msedge"}
            else arguments.strip()
        )
        app_id = (
            "exe:"
            + executable_key(executable)
            + ("|" + identity_arguments if identity_arguments else "")
        )
    elif aumid and re.fullmatch(r"[\w.{}!\-]+", aumid):
        app_id = "aumid:" + aumid
    else:
        return None
    stamp = None
    if executable and Path(executable).is_file():
        stat = Path(executable).stat()
        stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return AppEntry(
        app_id,
        name.strip(),
        executable,
        aumid,
        shortcut,
        arguments,
        working_dir,
        (source,),
        (name.strip(),),
        stamp,
    )


def merge_entries(entries: list[AppEntry]) -> list[AppEntry]:
    """按真实身份去重，同时保留不同入口上的名称供精确匹配。"""
    merged: dict[str, AppEntry] = {}
    for entry in entries:
        old = merged.get(entry.app_id)
        if old is None:
            merged[entry.app_id] = entry
        else:
            # 有快捷方式的记录可在启动前重读参数，优先保留完整启动元数据。
            preferred = entry if entry.shortcut and not old.shortcut else old
            merged[entry.app_id] = replace(
                preferred,
                sources=tuple(sorted(set(old.sources + entry.sources))),
                names=tuple(sorted(set(old.names + entry.names))),
            )
    return sorted(merged.values(), key=lambda entry: (normalize(entry.name), entry.app_id))


@dataclass(frozen=True)
class Match:
    entry: AppEntry
    score: float
    method: str


@dataclass(frozen=True)
class Resolution:
    status: str
    query: str
    matches: tuple[Match, ...] = ()
    message: str = ""

    @property
    def selected(self) -> AppEntry | None:
        return self.matches[0].entry if self.status == "resolved" else None

    def payload(self) -> dict[str, Any]:
        """正文和 metadata 使用相同候选，模型不依赖只给 UI 的隐藏字段。"""
        return {
            "status": self.status,
            "query": self.query,
            "message": self.message,
            "total_candidates": len(self.matches),
            "candidates": [
                {
                    "app_id": match.entry.app_id,
                    "name": match.entry.name,
                    "sources": list(match.entry.sources),
                    "detail": match.entry.executable or match.entry.aumid,
                    "score": round(match.score, 2),
                    "method": match.method,
                }
                for match in self.matches[:5]
            ],
        }


class AppCatalog:
    def __init__(
        self,
        aliases: dict[str, str] | None = None,
        *,
        scanner: Callable[[], list[AppEntry]] | None = None,
        launcher: Callable[[AppEntry, threading.Event], None] | None = None,
        foreground: Callable[[], tuple[str, str]] | None = None,
    ) -> None:
        self.aliases: dict[str, str] = {}
        for key, value in (aliases or {}).items():
            normalized = normalize(key)
            if not normalized or not value.strip():
                raise ValueError("应用别名及目标标识不能为空")
            if normalized in self.aliases and self.aliases[normalized] != value.strip():
                raise ValueError(f"规范化后重复的应用别名：{key}")
            self.aliases[normalized] = value.strip()
        self.scanner = scanner or scan_windows_apps
        self.launcher = launcher or launch_windows_app
        self.foreground = foreground or windows_foreground
        self.entries: dict[str, AppEntry] = {}
        self.loaded_at = 0.0
        self.lock = asyncio.Lock()

    async def refresh(self, *, force: bool = False) -> None:
        """扫描在工作线程运行，异步取消不会启动任何应用或后台提交旧扫描结果。"""
        async with self.lock:
            if not force and self.loaded_at and time.monotonic() - self.loaded_at < CACHE_SECONDS:
                return
            entries = await asyncio.wait_for(asyncio.to_thread(self.scanner), 30)
            self.entries = {entry.app_id: entry for entry in merge_entries(entries)}
            self.loaded_at = time.monotonic()

    def _match(self, query: str, app_id: str) -> Resolution:
        def exact(entries: list[AppEntry], method: str) -> Resolution:
            return Resolution(
                "resolved" if len(entries) == 1 else "ambiguous",
                query,
                tuple(Match(entry, 100, method) for entry in entries),
            )

        if app_id:
            return (
                exact([self.entries[app_id]], "app_id")
                if app_id in self.entries
                else Resolution("not_found", app_id, message="指定应用标识已失效或不属于本地目录。")
            )
        key = normalize(query)
        if key in self.aliases:
            target = self.aliases[key]
            return (
                exact([self.entries[target]], "configured_alias")
                if target in self.entries
                else Resolution(
                    "not_found",
                    query,
                    message="配置别名指向失效的应用标识；请修正配置，不会改选其他应用。",
                )
            )
        entries = list(self.entries.values())
        names = [entry for entry in entries if any(normalize(name) == key for name in entry.names)]
        if names:
            return exact(names, "name")
        family = next(
            (group for group in _FAMILIES if key in {normalize(word) for word in group}), ()
        )
        synonyms = {normalize(word) for word in family}
        aliases = (
            [
                entry
                for entry in entries
                if any(
                    any(normalize(name).startswith(word) for word in synonyms)
                    for name in entry.names
                )
            ]
            if family
            else []
        )
        if aliases:
            return exact(aliases, "builtin_alias")
        # WRatio 用于排序；其分值是相似度，不能当作模型置信概率。
        matches = [
            Match(entry, max(fuzz.WRatio(key, normalize(name)) for name in entry.names), "fuzzy")
            for entry in entries
        ]
        matches = sorted(
            (match for match in matches if match.score >= 60),
            key=lambda match: (-match.score, match.entry.app_id),
        )
        if not matches:
            return Resolution(
                "not_found",
                query,
                message="没有找到匹配的本地应用；可补充名称或在开始菜单/桌面建立应用快捷方式。",
            )
        lead = matches[0].score - (matches[1].score if len(matches) > 1 else 0)
        if len(key) >= 3 and matches[0].score >= 95 and lead >= 10:
            return Resolution("resolved", query, (matches[0],))
        return Resolution(
            "ambiguous",
            query,
            tuple(matches),
            "从候选中结合任务选择 app_id；不能确定时调用 ask_user，不要生成路径或命令。",
        )

    async def resolve(self, query: str = "", app_id: str = "") -> Resolution:
        if bool(query.strip()) == bool(app_id.strip()):
            return Resolution("error", query, message="app 与 app_id 必须且只能提供一个。")
        try:
            await self.refresh()
            result = self._match(query.strip(), app_id.strip())
            if result.status == "not_found":
                await self.refresh(force=True)
                result = self._match(query.strip(), app_id.strip())
            return result
        except Exception as exc:  # noqa: BLE001 — 包括 Windows COM 的目录读取故障，不改用自由名称启动。
            return Resolution("error", query, message=f"本地应用目录读取失败：{exc}")

    def identity(self, executable: str, aumid: str = "") -> tuple[str, str]:
        """权限身份只用 OS 真实路径/AUMID 精确关联，绝不模糊匹配窗口标题。"""
        matches = [entry for entry in self.entries.values() if aumid and entry.aumid == aumid]
        if not matches:
            matches = [
                entry
                for entry in self.entries.values()
                if (
                    executable
                    and entry.executable
                    and executable_key(entry.executable) == executable_key(executable)
                )
            ]
        if len(matches) == 1:
            return matches[0].app_id, matches[0].name
        return (
            ("process:" + executable_key(executable), ntpath.basename(executable))
            if executable
            else ("", "")
        )

    def in_front(self) -> tuple[str, str]:
        return self.identity(*self.foreground())

    async def launch(self, entry: AppEntry, stopped: Callable[[], bool]) -> None:
        """取消会设置线程可见的停止信号；实际原生启动前再次检查，不能迟到启动。"""
        cancelled = threading.Event()

        if self.entries.get(entry.app_id) != entry:
            raise ValueError("选中的应用记录已改变，请重新查询目录。")

        def start() -> None:
            if stopped():
                cancelled.set()
            check_budget()
            if not cancelled.is_set():
                self.launcher(entry, cancelled)

        try:
            await asyncio.to_thread(start)
        finally:
            cancelled.set()


def _shortcut_entry(path: Path, shell: Any, scripting: Any, source: str) -> AppEntry | None:
    """只读取现有 .lnk；从不调用 Save，也不处理脚本和网页快捷方式。"""
    if not path.is_file():
        return None
    shortcut = scripting.CreateShortcut(str(path))
    target = os.path.expandvars(str(shortcut.TargetPath or ""))
    if target.startswith("\\\\") or not Path(target).is_file():
        return None
    folder = shell.NameSpace(str(path.parent))
    item = folder.ParseName(path.name) if folder else None
    aumid = str(item.ExtendedProperty("System.AppUserModel.ID") or "") if item else ""
    return make_entry(
        path.stem,
        executable=target,
        aumid=aumid,
        shortcut=str(path),
        arguments=str(shortcut.Arguments or ""),
        working_dir=str(shortcut.WorkingDirectory or ""),
        source=source,
    )


def scan_windows_apps() -> list[AppEntry]:
    """原生 Shell 应用目录与四个已知快捷方式目录；不扫描磁盘或读取用户文档。"""
    import pythoncom
    from win32com.client import Dispatch
    from win32com.shell import shell as native_shell
    from win32com.shell import shellcon

    pythoncom.CoInitialize()
    try:
        shell, scripting = Dispatch("Shell.Application"), Dispatch("WScript.Shell")
        entries: list[AppEntry] = []
        for constant, source in (
            (shellcon.CSIDL_STARTMENU, "user_start_menu"),
            (shellcon.CSIDL_COMMON_STARTMENU, "common_start_menu"),
            (shellcon.CSIDL_DESKTOPDIRECTORY, "user_desktop"),
            (shellcon.CSIDL_COMMON_DESKTOPDIRECTORY, "common_desktop"),
        ):
            root = Path(native_shell.SHGetFolderPath(0, constant, 0, 0))
            for path in root.rglob("*.lnk"):
                try:
                    entry = _shortcut_entry(path, shell, scripting, source)
                    if entry:
                        entries.append(entry)
                except Exception:  # noqa: BLE001 — 单个损坏或不可读的快捷方式不能隐藏其余应用。
                    continue
        by_aumid = {entry.aumid: entry for entry in entries if entry.aumid}
        folder = shell.NameSpace("shell:AppsFolder")
        if folder is None:
            raise RuntimeError("Windows Shell 应用目录不可用")
        for item in folder.Items():
            name, identifier = str(item.Name or ""), str(item.Path or "")
            if identifier in by_aumid:
                entries.append(
                    replace(by_aumid[identifier], name=name, names=(name,), sources=("registered",))
                )
                continue
            target = (
                identifier
                if identifier.lower().endswith(".exe")
                else str(item.ExtendedProperty("System.Link.TargetParsingPath") or "")
            )
            if target.startswith("\\\\"):
                continue
            matching_shortcuts = [
                entry
                for entry in entries
                if entry.shortcut
                and normalize(name) in {normalize(value) for value in entry.names}
                and target
                and executable_key(entry.executable) == executable_key(target)
            ]
            if matching_shortcuts:
                # 注册目录通常不带完整参数；用同名、同路径快捷方式保留 WSL 等应用参数。
                for known in matching_shortcuts:
                    entries.append(replace(known, sources=("registered",)))
                continue
            entry = make_entry(
                name,
                executable=target
                if target.lower().endswith(".exe") and Path(target).is_file()
                else "",
                aumid=identifier,
                source="registered",
            )
            if entry:
                entries.append(entry)
        return merge_entries(entries)
    finally:
        pythoncom.CoUninitialize()


def launch_windows_app(entry: AppEntry, cancelled: threading.Event) -> None:
    """原生启动且重读入口；不经过 cmd/start，不接收模型添加的参数。"""
    import pythoncom
    import win32con
    from win32com.client import Dispatch
    from win32com.shell import shell

    pythoncom.CoInitialize()
    try:
        if entry.shortcut:
            current = _shortcut_entry(
                Path(entry.shortcut),
                Dispatch("Shell.Application"),
                Dispatch("WScript.Shell"),
                "validation",
            )
            if current is None or current.signature != entry.signature:
                raise ValueError("审批期间应用快捷方式已改变或失效，请重新选择。")
        elif entry.executable and not Path(entry.executable).is_file():
            raise ValueError("审批期间应用启动文件已失效。")
        if entry.executable and entry.file_stamp is not None:
            stat = Path(entry.executable).stat()
            if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != entry.file_stamp:
                raise ValueError("审批期间应用启动文件已改变，请重新选择。")
        folder = None
        if not entry.executable:
            folder = Dispatch("Shell.Application").NameSpace("shell:AppsFolder")
            current_item = (
                next(
                    (
                        item
                        for item in folder.Items()
                        if str(item.Path) == entry.aumid and str(item.Name) in entry.names
                    ),
                    None,
                )
                if folder
                else None
            )
            if current_item is None:
                raise ValueError("审批期间注册应用已改变或失效。")
        check_budget()
        if cancelled.is_set():
            return
        if entry.executable:
            shell.ShellExecuteEx(
                lpVerb="open",
                lpFile=entry.executable,
                lpParameters=entry.arguments,
                lpDirectory=entry.working_dir or ntpath.dirname(entry.executable),
                nShow=win32con.SW_SHOWNORMAL,
            )
        else:
            assert current_item is not None
            current_item.InvokeVerb("open")
    finally:
        pythoncom.CoUninitialize()


def windows_foreground() -> tuple[str, str]:
    """读取前台进程的完整路径及 AUMID；失败时返回未知，绝不凭标题猜身份。"""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(user.GetForegroundWindow(), ctypes.byref(pid))
    process = kernel.OpenProcess(0x1000, False, pid.value)
    if not process:
        return "", ""
    try:
        path, size = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
        executable = (
            path.value
            if kernel.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size))
            else ""
        )
        kernel.GetApplicationUserModelId.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.UINT),
            wintypes.LPWSTR,
        ]
        aumid, length = ctypes.create_unicode_buffer(1024), wintypes.UINT(1024)
        identifier = (
            aumid.value
            if kernel.GetApplicationUserModelId(process, ctypes.byref(length), aumid) == 0
            else ""
        )
        return executable, identifier
    finally:
        kernel.CloseHandle(process)
