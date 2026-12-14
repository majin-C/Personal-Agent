"""Skills: SKILL.md parsing, the library (built-in + yours), the tool, the slash
invocation, the API and the CLI."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

from nanomuse.config import SandboxSettings, Settings, SkillsSettings
from nanomuse.sandbox import Sandbox
from nanomuse.schema import Function, RiskLevel, ToolCall
from nanomuse.skills import (
    BUILT_IN,
    BUILTIN_DIR,
    YOURS,
    SkillLibrary,
    load_skill,
    parse_front_matter,
    raw_skill_url,
    render_skill,
)
from nanomuse.skills.library import fetch_skill_text, normalise_channel
from nanomuse.tools.skills_tool import Skills

APPLE_STYLE = """---
name: expense-report
description: "Turn receipts in the workspace into a monthly expense report: a CSV and a page. Use when the user asks for an expense report or to total receipts."
license: MIT
allowed-tools: files python_execute
metadata:
  author: Sam
  version: "2"
---

# Expense report

1. `files` list `receipts/`.
2. Total by category with `python_execute`.
3. Write `expenses/YYYY-MM.csv` and a page.
"""


def lib_for(tmp_path: Path, disabled: list[str] | None = None) -> SkillLibrary:
    own = tmp_path / "skills"
    own.mkdir(parents=True, exist_ok=True)
    return SkillLibrary(SkillsSettings(disabled=disabled or []), own_dir=own)


# ----------------------------------------------------------------------------- SKILL.md
def test_front_matter_variants():
    meta, body = parse_front_matter(APPLE_STYLE)
    assert meta["name"] == "expense-report" and meta["license"] == "MIT"
    assert meta["description"].startswith("Turn receipts") and ":" in meta["description"]
    assert meta["allowed-tools"] == "files python_execute"
    assert meta["metadata"] == {"author": "Sam", "version": "2"}
    assert body.strip().startswith("# Expense report")
    # lists in both spellings, block scalars, comments, CRLF, no front matter at all
    text = (
        "---\r\nname: x\r\n# a comment\r\ndescription: >\r\n  folded\r\n  lines\r\n"
        "allowed-tools: [shell, files]\r\ntags:\r\n  - a\r\n  - b\r\n---\r\nbody\r\n"
    )
    meta, body = parse_front_matter(text)
    assert meta["description"] == "folded lines" and meta["allowed-tools"] == ["shell", "files"]
    assert meta["tags"] == ["a", "b"] and body.strip() == "body"
    assert parse_front_matter("just text") == ({}, "just text")
    assert parse_front_matter("---\nname: open\nno end") == ({}, "---\nname: open\nno end")
    # the renderer quotes what YAML would misread, and reads its own output back
    out = render_skill(
        "n", 'A "quoted": thing #1', "body", metadata={"version": "1", "ok": "yes", "n": "Sam"}
    )
    meta, _ = parse_front_matter(out)
    assert meta["description"] == 'A "quoted": thing #1'
    assert meta["metadata"] == {"version": "1", "ok": "yes", "n": "Sam"}
    assert 'version: "1"' in out and 'ok: "yes"' in out and "n: Sam" in out


def test_load_skill_checks_the_folder(tmp_path: Path):
    folder = tmp_path / "expense-report"
    folder.mkdir()
    (folder / "SKILL.md").write_text(APPLE_STYLE)
    (folder / "scripts").mkdir()
    (folder / "scripts" / "total.py").write_text("print(1)")
    (folder / "scripts" / ".hidden").write_text("")
    s = load_skill(folder)
    assert s.name == "expense-report" and s.allowed_tools == ["files", "python_execute"]
    assert s.files == [Path("scripts/total.py")] and s.metadata["author"] == "Sam"
    assert str(folder / "scripts" / "total.py") in s.instructions()
    assert s.instructions().startswith("# Skill: expense-report\nTurn receipts")
    # name must match the folder; a description and a body are required
    bad = tmp_path / "other-name"
    bad.mkdir()
    (bad / "SKILL.md").write_text(APPLE_STYLE)
    with pytest.raises(ValueError, match="must match the folder"):
        load_skill(bad)
    (bad / "SKILL.md").write_text("---\nname: other-name\n---\n\nsteps\n")
    with pytest.raises(ValueError, match="needs a `description`"):
        load_skill(bad)
    (bad / "SKILL.md").write_text("---\nname: other-name\ndescription: d\n---\n\n")
    with pytest.raises(ValueError, match="no instructions"):
        load_skill(bad)
    upper = tmp_path / "Bad_Name"
    upper.mkdir()
    (upper / "SKILL.md").write_text("---\ndescription: d\n---\nsteps\n")
    with pytest.raises(ValueError, match="lowercase"):
        load_skill(upper)
    with pytest.raises(ValueError, match="no SKILL.md"):
        load_skill(tmp_path / "missing")


def test_files_survive_a_folder_under_a_dotted_path(tmp_path: Path):
    """A skill folder whose own path carries a dot segment (a home under `~/.local`,
    a checkout under `~/.config`, a pytest tmp dir) must still list its files: only the
    name relative to the skill folder decides what is hidden."""
    folder = tmp_path / ".cache" / "expense-report"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(APPLE_STYLE)
    (folder / "scripts").mkdir()
    (folder / "scripts" / "total.py").write_text("print(1)")
    (folder / "scripts" / ".hidden").write_text("")
    (folder / "references").mkdir()
    (folder / "references" / "rates.md").write_text("# rates\n")
    (folder / "assets").mkdir()
    (folder / "assets" / "logo.txt").write_text("logo\n")
    s = load_skill(folder)
    assert s.files == [
        Path("scripts/total.py"),
        Path("references/rates.md"),
        Path("assets/logo.txt"),
    ]


def test_files_skip_a_dot_segment_inside_the_folder(tmp_path: Path):
    """A dot segment below the skill folder still hides what is under it, so the fix
    above does not turn the filter off: the name relative to the skill folder is the
    only thing that decides, wherever the dot sits."""
    folder = tmp_path / "expense-report"
    folder.mkdir()
    (folder / "SKILL.md").write_text(APPLE_STYLE)
    (folder / "scripts" / ".draft").mkdir(parents=True)
    (folder / "scripts" / ".draft" / "gen.py").write_text("print(2)")
    (folder / "scripts" / "sub").mkdir()
    (folder / "scripts" / "sub" / "ok.py").write_text("print(3)")
    s = load_skill(folder)
    assert s.files == [Path("scripts/sub/ok.py")]


def test_builtin_skills_are_well_formed():
    lib = SkillLibrary(SkillsSettings(), own_dir=Path("/nonexistent/skills"))
    names = [s.name for s in lib.all()]
    assert names == sorted(names) and len(names) >= 5
    # 删除邮件技能后，目录发现与模型技能索引都不再暴露收件箱整理入口。
    assert "inbox-triage" not in names
    assert {
        "weekly-review",
        "trip-plan",
        "compare-options",
        "meeting-prep",
        "train-tickets",
        "phone-messages",
        "feishu",
        "amap",
        "tencent-meeting",
        "kuaidi100",
    } <= set(names)
    assert lib.errors == {} and all(s.source == BUILT_IN for s in lib.all())
    for s in lib.all():
        assert len(s.description) <= 300, f"{s.name}: the index line would be cut"
        assert "Use when" in s.description, f"{s.name}: says when to use it"
        assert (BUILTIN_DIR / s.name / "SKILL.md").exists()
    index = lib.index()
    assert index.count("\n") == len(names) - 1 and "…" not in index
    # every built-in skill says which rung it works on; the screen ones are marked in the index
    by_name = {s.name: s for s in lib.all()}
    assert all(s.channel for s in lib.all()), [s.name for s in lib.all() if not s.channel]
    assert by_name["phone-messages"].needs_phone and not by_name["train-tickets"].needs_phone
    assert by_name["train-tickets"].channel == "mixed"  # the 12306 server first, the screen to book
    assert by_name["feishu"].channel == "cli" and by_name["amap"].channel == "api"
    assert by_name["tencent-meeting"].channel == "cli" and by_name["kuaidi100"].channel == "api"
    assert "- phone-messages [on the phone's screen]: " in index
    assert "- feishu: " in index


def test_skill_channel_is_read_normalised_and_written_back(tmp_path: Path):
    folder = tmp_path / "app-only-thing"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: app-only-thing\ndescription: Something in an app. Use when asked.\n"
        "metadata:\n  channel: App-Only\n---\n\nDo it.\n",
        encoding="utf-8",
    )
    skill = load_skill(folder)
    assert skill.channel == "gui" and skill.needs_phone and skill.to_dict()["channel"] == "gui"
    assert "\nchannel: gui\n" in skill.render()
    for raw, want in [
        ("gui", "gui"),
        ("MCP", "api"),
        ("fetch", "web"),
        ("nonsense", ""),
        (None, ""),
    ]:
        assert normalise_channel(raw) == want
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "SKILL.md").write_text(
        "---\nname: plain\ndescription: Plain. Use when asked.\n---\n\nDo it.\n", encoding="utf-8"
    )
    assert load_skill(plain).channel == "" and "channel:" not in load_skill(plain).render()


def test_skills_dir_setting(tmp_path: Path):
    # an empty string (the documented "unset") must not become the current directory
    s = Settings.model_validate({"data_dir": str(tmp_path), "skills": {"dir": ""}})
    assert s.skills.dir is None and s.skills_dir == tmp_path / "skills"
    s = Settings.model_validate({"data_dir": str(tmp_path), "skills": {"dir": "~/my-skills"}})
    assert s.skills_dir == Path.home() / "my-skills"


# ----------------------------------------------------------------------------- library
def test_library_yours_override_disable_and_expand(tmp_path: Path):
    lib = lib_for(tmp_path)
    n_builtin = len(lib.all())
    # save one of yours
    s = lib.save(
        "Expense-Report", "Total receipts. Use when asked for an expense report.", "1. do it"
    )
    assert s.name == "expense-report" and s.source == YOURS and s.enabled
    assert (
        (tmp_path / "skills" / "expense-report" / "SKILL.md")
        .read_text()
        .startswith("---\nname: expense-report\n")
    )
    assert len(lib.all()) == n_builtin + 1 and "- expense-report: Total receipts" in lib.index()
    # yours with a built-in's name replaces it
    mine = lib.save("weekly-review", "My own review. Use when I say review.", "# Mine\nsteps")
    assert mine.source == YOURS and lib.get("weekly-review").body == "# Mine\nsteps"
    assert len(lib.all()) == n_builtin + 1
    assert (BUILTIN_DIR / "weekly-review" / "SKILL.md").exists(), "the built-in folder is untouched"
    # remove yours: the built-in is back
    assert lib.remove("weekly-review") and lib.get("weekly-review").source == BUILT_IN
    assert not lib.remove("trip-plan"), "built-ins are not removable"
    # disabled: out of the index and of expand, still listed
    assert lib.set_enabled("trip-plan", False).enabled is False
    assert lib.settings.disabled == ["trip-plan"] and "trip-plan" not in lib.index()
    assert len(lib) == n_builtin and lib.get("trip-plan") is not None
    assert lib.expand("/trip-plan Kyoto") == "/trip-plan Kyoto"
    lib.set_enabled("trip-plan", True)
    # /name rest → the message plus the instructions
    out = lib.expand("/trip-plan Kyoto, 4 days")
    assert out.startswith("Kyoto, 4 days\n\n[The user invoked the skill `trip-plan`. Follow it.]\n")
    assert "# Skill: trip-plan" in out and "## Itinerary" in out
    assert lib.expand("/expense-report").startswith("Do the `expense-report` job now.\n")
    assert lib.expand("/nope hi") == "/nope hi" and lib.expand("hello") == "hello"
    assert lib.expand("/trip-planner x") == "/trip-planner x", "a prefix is not the skill"
    # validation
    with pytest.raises(ValueError, match="lowercase"):
        lib.save("Bad Name!", "d", "b")
    with pytest.raises(ValueError, match="description"):
        lib.save("ok-name", "", "b")
    with pytest.raises(ValueError, match="instructions"):
        lib.save("ok-name", "d", "  ")
    # a folder edited by hand is picked up
    folder = tmp_path / "skills" / "handmade"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: handmade\ndescription: By hand. Use when.\n---\nsteps\n"
    )
    lib._loaded = 0  # the freshness check is rate-limited; pretend time passed
    assert lib.get("handmade") is not None and lib.get("handmade").source == YOURS
    # a broken folder is reported, not fatal
    broken = tmp_path / "skills" / "broken"
    broken.mkdir()
    (broken / "SKILL.md").write_text("no front matter")
    lib.reload()
    assert "broken" in lib.errors and lib.get("handmade") is not None
    assert lib.status()["yours"] == 2 and lib.status()["errors"]["broken"]


def test_save_text_and_raw_urls(tmp_path: Path):
    lib = lib_for(tmp_path)
    s = lib.save_text(APPLE_STYLE)
    assert s.name == "expense-report" and s.license == "MIT" and s.metadata["version"] == "2"
    assert s.allowed_tools == ["files", "python_execute"]
    with pytest.raises(ValueError, match="no `name`"):
        lib.save_text("---\ndescription: d\n---\nbody")
    assert lib.save_text("---\ndescription: d\n---\nbody", name="from-folder").name == "from-folder"
    assert (
        raw_skill_url("https://github.com/o/r/tree/main/skills/pdf")
        == "https://raw.githubusercontent.com/o/r/main/skills/pdf/SKILL.md"
    )
    assert (
        raw_skill_url("https://github.com/o/r/blob/v1/skills/pdf/SKILL.md")
        == "https://raw.githubusercontent.com/o/r/v1/skills/pdf/SKILL.md"
    )
    assert raw_skill_url("https://example.com/x/SKILL.md ") == "https://example.com/x/SKILL.md"


async def test_fetch_skill_text(monkeypatch: pytest.MonkeyPatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("good/SKILL.md"):
            return httpx.Response(200, text=APPLE_STYLE)
        if request.url.path.endswith("page/SKILL.md"):
            return httpx.Response(200, text="<html>not a skill</html>")
        if request.url.path.endswith("huge/SKILL.md"):
            return httpx.Response(200, content=b"---\n" + b"x" * (70 * 1024))
        if request.url.host == "down.example":
            raise httpx.ConnectError("no route to host")
        return httpx.Response(404)

    real = httpx.AsyncClient

    def client(**kw):  # noqa: ANN003
        kw["transport"] = httpx.MockTransport(handler)
        return real(**kw)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    text = await fetch_skill_text("https://github.com/o/r/tree/main/good")
    assert text == APPLE_STYLE
    with pytest.raises(ValueError, match="not a SKILL.md"):
        await fetch_skill_text("https://x.example/page/SKILL.md")
    with pytest.raises(ValueError, match="HTTP 404"):
        await fetch_skill_text("https://x.example/missing/SKILL.md")
    with pytest.raises(ValueError, match="https://"):
        await fetch_skill_text("http://x.example/good/SKILL.md")
    with pytest.raises(ValueError, match="larger than a SKILL.md"):
        await fetch_skill_text("https://x.example/huge/SKILL.md")
    # a host that does not answer is a message for the CLI and a 400 for the app, not a traceback
    with pytest.raises(ValueError, match="could not fetch .*ConnectError"):
        await fetch_skill_text("https://down.example/SKILL.md")


# ----------------------------------------------------------------------------- the tool
async def test_skills_tool(tmp_path: Path):
    lib = lib_for(tmp_path)
    tool = Skills(library=lib)
    assert tool.risk == RiskLevel.SAFE
    # reading is safe; writing a standing instruction is sensitive and names the skill
    assert tool.assess({"action": "use", "name": "trip-plan"}).risk == RiskLevel.SAFE
    a = tool.assess({"action": "save", "name": "Expense-Report", "description": "Totals.\nMore"})
    assert a.risk == RiskLevel.SENSITIVE and a.target == "expense-report"
    assert a.summary == "skills save 'expense-report': Totals. More" and not a.warnings
    b = tool.assess({"action": "save", "name": "trip-plan", "description": "x"})
    assert b.warnings == ["this replaces one of the built-in skills"]
    assert tool.assess({"action": "remove", "name": "x"}).risk == RiskLevel.SENSITIVE
    r = await tool.execute(action="list")
    assert r.ok and r.output.startswith("10 skills:\n- amap (built-in)")
    r = await tool.execute(action="use", name="trip-plan")
    assert r.ok and r.output.startswith("# Skill: trip-plan\n") and "## Research" in r.output
    r = await tool.execute(action="use", name="nope")
    assert not r.ok and "available: amap, compare-options" in r.error
    assert not (await tool.execute(action="use")).ok
    r = await tool.execute(
        action="save",
        name="expense-report",
        description="Total receipts. Use when asked for an expense report.",
        instructions="1. list receipts\n2. total them",
    )
    assert (
        r.ok
        and r.output.startswith("Saved skill `expense-report` to")
        and "/expense-report" in r.output
    )
    assert lib.get("expense-report").body == "1. list receipts\n2. total them"
    r = await tool.execute(action="save", name="bad name", description="d", instructions="i")
    assert not r.ok and "lowercase" in r.error
    r = await tool.execute(action="remove", name="trip-plan")
    assert not r.ok and "built-in" in r.error
    r = await tool.execute(action="remove", name="expense-report")
    assert r.ok and lib.get("expense-report") is None
    assert not (await tool.execute(action="remove", name="expense-report")).ok
    assert not (await tool.execute(action="dance")).ok


# ----------------------------------------------------------------------------- sandbox
def test_skill_folders_are_readable_in_the_box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("nanomuse.sandbox.shutil.which", lambda _name: "/usr/bin/bwrap")
    monkeypatch.setattr("nanomuse.sandbox.platform.system", lambda: "Linux")
    ws = tmp_path / "ws"
    data = ws / ".nanomuse"  # a data dir inside the workspace: masked …
    skills = data / "skills"  # … but the skills under it are bound back, read-only
    skills.mkdir(parents=True)
    box = Sandbox(
        SandboxSettings(),
        workspace=ws,
        data_dir=data,
        ro_roots=[skills, BUILTIN_DIR, tmp_path / "missing"],
        probe=False,
    )
    joined = " ".join(box.wrap(["/bin/true"], network=False, cwd=ws))
    assert f"--tmpfs {data}" in joined
    assert joined.index(f"--tmpfs {data}") < joined.index(f"--ro-bind-try {skills} {skills}")
    assert f"--ro-bind-try {BUILTIN_DIR.resolve()} {BUILTIN_DIR.resolve()}" in joined
    assert "missing" not in joined
    # a skills dir inside a writable root and not under the mask needs no binding of its own
    inside = ws / "skills"
    inside.mkdir()
    box2 = Sandbox(SandboxSettings(), workspace=ws, ro_roots=[inside], probe=False)
    assert f"--ro-bind-try {inside}" not in " ".join(
        box2.wrap(["/bin/true"], network=False, cwd=ws)
    )


# ----------------------------------------------------------------------------- the app
def tc(tool: str, **args: object) -> ToolCall:
    return ToolCall(function=Function(name=tool, arguments=json.dumps(args)))


def wait_for(pred, timeout: float = 5.0):  # noqa: ANN001
    deadline = time.time() + timeout
    while time.time() < deadline:
        if value := pred():
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


# ----------------------------------------------------------------------------- CLI
