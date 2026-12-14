from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from nanomuse.schema import RiskLevel
from nanomuse.tools import Triggers
from nanomuse.triggers import TriggerStore, matches


def test_matches_needs_every_word_anywhere():
    assert matches("", "anything")
    assert matches("landlord", "From: The Landlord <l@landlord.example>", "Subject: rent")
    assert matches("landlord rent", "The Landlord", "about the RENT")
    assert not matches("landlord rent", "The Landlord", "about the flat")
    assert matches("房东", "房东 <fd@example.cn>", "本月房租")
    assert matches("  Review   ", "Design review")


def test_store_creates_fires_once_per_key_and_cancels(tmp_path: Path):
    store = TriggerStore(tmp_path / "t.db")
    with pytest.raises(ValueError):
        store.create("sms", "x")
    # 邮件类型从存储层一并删除，直接调用也不能创建不可执行的邮件规则。
    with pytest.raises(ValueError, match="kind must be one of"):
        store.create("mail", "removed feature")
    with pytest.raises(ValueError):
        store.create("hook", "   ")
    with pytest.raises(ValueError):
        store.create("event", "brief me", lead_minutes=99999)

    deployment = store.create(
        "hook", "check the deployment", match=" landlord  rent ", thread="t_1"
    )
    assert (
        deployment.kind == "hook"
        and deployment.match == "landlord rent"
        and deployment.thread == "t_1"
    )
    assert (
        deployment.status == "active"
        and deployment.fired == 0
        and len(deployment.secret) >= 20
        and deployment.lead_minutes == 0
    )
    assert deployment.describe() == "webhook “landlord rent”"

    event = store.create("event", "put together a one-page brief", match="review", lead_minutes=45)
    assert event.lead_minutes == 45 and event.describe() == "45 min before events matching “review”"
    assert store.create("event", "x").describe() == "30 min before any event"

    hook = store.create("hook", "check the site is up", match="deploy")
    assert len(hook.secret) >= 20 and hook.to_dict()["secret"] == hook.secret
    assert event.to_dict()["secret"] == ""  # 只有 Webhook 规则持有调用密钥。
    assert hook.describe() == "webhook “deploy”"

    # a key fires once
    assert store.mark_fired(deployment.id, "delivery:41")
    assert not store.mark_fired(deployment.id, "delivery:41")
    assert store.mark_fired(deployment.id, "delivery:42")
    assert store.has_fired(deployment.id, "delivery:41") and not store.has_fired(
        deployment.id, "delivery:43"
    )
    got = store.get(deployment.id)
    assert got is not None and got.fired == 2 and got.last_fired_at
    assert store.forget_fired_before("2999-01-01T00:00:00+00:00") == 2
    assert not store.has_fired(deployment.id, "delivery:41")

    assert {t.id for t in store.active("hook")} == {deployment.id, hook.id}
    assert len(store.list("active")) == 4
    cancelled = store.cancel(event.id)
    assert cancelled is not None and cancelled.status == "cancelled"
    assert store.cancel(event.id) is None and store.cancel("t_nope") is None
    assert [t.id for t in store.active("event")] != [event.id]
    assert store.delete(hook.id) and store.get(hook.id) is None
    assert store.get_meta("delivery_id", "0") == "0"
    store.set_meta("delivery_id", "77")
    store.set_meta("delivery_id", "78")
    assert store.get_meta("delivery_id") == "78"
    assert deployment.render().startswith(f"[{deployment.id}] when webhook")
    store.close()


def test_triggers_tool(tmp_path: Path):
    store = TriggerStore(tmp_path / "t.db")
    changes: list[int] = []
    tool = Triggers(store=store)
    tool.thread_of = lambda: "t_9"
    tool.on_change = lambda: changes.append(1)
    tool.base_url = "http://phone.local:8787"
    tool.available = lambda: {"event": True, "hook": True}
    run = asyncio.run

    assert run(tool.execute(action="create", kind="event", text="")).error
    assert run(tool.execute(action="create", text="x")).error  # no kind
    assert "kind must be one of" in (
        run(tool.execute(action="create", kind="mail", text="removed feature")).error or ""
    )
    assert run(tool.execute(action="list")).output == "No triggers."

    r = run(
        tool.execute(
            action="create", kind="event", match="review", text="brief me", lead_minutes=20
        )
    )
    assert not r.error and r.output.startswith("Trigger set.")
    items = store.list("active")
    assert len(items) == 1 and items[0].thread == "t_9" and items[0].lead_minutes == 20
    assert changes == [1]

    r = run(tool.execute(action="create", kind="hook", match="deploy", text="check the site"))
    hook = store.active("hook")[0]
    # the address, never the key: the person copies the full URL from the app
    assert f"POST http://phone.local:8787/api/hooks/{hook.id} " in r.output
    assert hook.secret not in r.output and "X-Hook-Key" in r.output

    listed = run(tool.execute(action="list")).output
    assert items[0].id in listed and hook.id in listed
    assert run(tool.execute(action="cancel")).error
    assert run(tool.execute(action="cancel", trigger_id="t_nope")).error
    assert run(tool.execute(action="cancel", trigger_id=hook.id)).output.startswith("Cancelled.")
    assert store.active("hook") == [] and changes == [1, 1, 1]
    assert run(tool.execute(action="rename")).error

    create = tool.assess(
        {"action": "create", "kind": "hook", "match": "landlord", "text": "draft a reply"}
    )
    assert create.summary == "triggers create: hook “landlord”: draft a reply"
    # creating standing work is a change of state; listing and cancelling are not
    assert create.risk == RiskLevel.MODERATE
    assert tool.assess({"action": "list"}).risk == RiskLevel.SAFE
    assert tool.assess({"action": "cancel", "trigger_id": "t_x"}).risk == RiskLevel.MODERATE
    store.close()


# ------------------------------------------------------------------ the fourth kind (#486)
def test_device_trigger_describes_and_fires_once_per_arrival(tmp_path: Path):
    store = TriggerStore(tmp_path / "t.db")
    with pytest.raises(ValueError):
        store.create("device", "   ")

    device = store.create(
        "device", "tell me when the phone is back", match=" pixel  phone ", thread="t_1"
    )
    assert device.kind == "device" and device.match == "pixel phone"
    assert device.lead_minutes == 0 and device.secret == ""  # like deployment: no lead, no key
    assert device.describe() == "device “pixel phone” coming online"
    assert device.to_dict()["kind"] == "device"

    # one arrival is one key: the same arrival never fires twice
    assert store.mark_fired(device.id, "device:phone-1:a1")
    assert not store.mark_fired(device.id, "device:phone-1:a1")
    assert store.mark_fired(device.id, "device:phone-1:a2")
    assert store.get(device.id).fired == 2  # type: ignore[union-attr]
    assert [t.id for t in store.active("device")] == [device.id]
    assert (
        store.list("active", "device")[0]
        .render()
        .startswith(f"[{device.id}] when device “pixel phone” coming online")
    )
    assert store.create("device", "say hello").describe() == "any device coming online"
    store.close()


def test_device_trigger_needs_the_hub_and_says_so(tmp_path: Path):
    store = TriggerStore(tmp_path / "t.db")
    tool = Triggers(store=store)
    tool.thread_of = lambda: "main"
    run = asyncio.run

    tool.available = lambda: {"event": True, "hook": True, "device": False}
    refused = run(tool.execute(action="create", kind="device", text="tell me", match="pixel"))
    assert refused.error and "hub" in (refused.error or "")
    assert store.list(None) == []

    tool.available = lambda: {"event": True, "hook": True, "device": True}
    made = run(tool.execute(action="create", kind="device", text="tell me", match="pixel"))
    assert not made.error and made.output.startswith("Trigger set.")
    assert "device “pixel” coming online" in made.output
    assert "arrival" in made.output  # the model is told how often it can fire
    # it is standing work, so creating it is a change of state
    assert (
        tool.assess(
            {"action": "create", "kind": "device", "match": "pixel", "text": "tell me"}
        ).risk
        == RiskLevel.MODERATE
    )
    store.close()


def test_arrivals_seeds_the_first_frame_then_fires_on_the_transition():
    """The hub's `devices` frame: what was already online when the app started is not an
    arrival; a device that drops and comes back, or joins the account later, is."""
    from nanomuse.triggers import arrivals

    me = {"id": "desk-1", "name": "Desk", "kind": "computer", "online": True}
    phone = {"id": "phone-1", "name": "Pixel", "kind": "phone", "online": True}

    state, came = None, None  # type: ignore[assignment]
    state, came = arrivals(state, [me, phone], "desk-1")  # the welcome frame: seeds only
    assert came == []

    state, came = arrivals(state, [me, {**phone, "online": False}], "desk-1")  # away
    assert came == []
    state, came = arrivals(state, [me, phone], "desk-1")  # back
    assert [d["id"] for d in came] == ["phone-1"]

    # this computer never announces itself
    state, came = arrivals(state, [{**me, "online": False}, phone], "desk-1")
    assert came == []
    state, came = arrivals(state, [me, phone], "desk-1")
    assert came == []

    # a device that joins the account after the first frame counts as an arrival
    tablet = {"id": "tab-1", "name": "Tab", "kind": "tablet", "online": True}
    state, came = arrivals(state, [me, phone, tablet], "desk-1")
    assert [d["id"] for d in came] == ["tab-1"]
    # and an unchanged list brings nothing
    state, came = arrivals(state, [me, phone, tablet], "desk-1")
    assert came == []
