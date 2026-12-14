"""手机自然语言到工具建日程、后台派发、真实工具检查和企业微信投递的端到端检查。"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from unittest.mock import call as mock_call

import pytest
from fastapi.testclient import TestClient

from nanomuse.channels import wecom
from nanomuse.config import Settings
from nanomuse.llm import MockLLM
from nanomuse.reminders import ReminderStore
from nanomuse.schema import LLMResponse
from nanomuse.server import MuseService, create_app
from tests.test_lan import authenticate, call, connect, headers, until
from tests.test_wecom import Platform, message, pair, wait


@pytest.fixture
def scheduled_settings(tmp_path):
    return Settings(
        data_dir=tmp_path / "data",
        agent={"workspace": tmp_path / "workspace"},
        memory={"enabled": False},
        server={"token": "lan-test-token", "approval_timeout": 10},
    )


@pytest.fixture
def platform_factory(monkeypatch):
    platforms = []

    def factory(options):
        platform = Platform(options)
        platforms.append(platform)
        return platform

    monkeypatch.setattr(wecom, "sdk_client", factory)
    return platforms


def enable_wecom(settings):
    settings.wecom.enabled = True
    settings.wecom.bot_id = "test-bot"
    settings.wecom.secret = "test-secret"


def due(client, service, reminder_id):
    # 只在测试中推进到期时刻，生产没有绕过时间检查的调试接口。
    def change():
        service.app.reminders._conn.execute(
            "UPDATE reminders SET next_at=? WHERE id=?",
            ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(), reminder_id),
        )
        service.app.reminders._conn.commit()
        service.scheduler.changed()

    client.portal.call(change)


def finished(ws, reminder_id, state):
    return until(
        ws,
        lambda packet: (
            packet.get("kind") == "schedules"
            and any(
                row["id"] == reminder_id
                and row.get("last_run")
                and row["last_run"]["state"] == state
                for row in packet["schedules"]["items"]
            )
        ),
    )


async def wait_for(predicate):
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


def test_phone_creates_generic_watch_baseline_is_quiet_change_notifies_and_restart_keeps_state(
    scheduled_settings, platform_factory
):
    enable_wecom(scheduled_settings)
    model = MockLLM(
        [
            LLMResponse(
                tool_calls=[
                    call(
                        "reminders",
                        action="create",
                        kind="watch",
                        text="每五分钟读取 watched.txt，有新内容时只通知标题和内容",
                        repeat="every 5m",
                    )
                ]
            ),
            LLMResponse(content="已加入日程，每五分钟检查一次。"),
            LLMResponse(tool_calls=[call("files", action="read", path="watched.txt")]),
            LLMResponse(
                tool_calls=[
                    call(
                        "reminders",
                        action="finish_check",
                        check_status="baseline",
                        state={"last": "原内容"},
                        summary="已建立基线",
                    )
                ]
            ),
            LLMResponse(tool_calls=[call("files", action="read", path="watched.txt")]),
            LLMResponse(
                tool_calls=[
                    call(
                        "reminders",
                        action="finish_check",
                        check_status="changed",
                        state={"last": "新内容"},
                        summary="发现新消息：新内容",
                    )
                ]
            ),
            LLMResponse(tool_calls=[call("files", action="read", path="watched.txt")]),
            LLMResponse(
                tool_calls=[
                    call(
                        "reminders",
                        action="finish_check",
                        check_status="unchanged",
                        state={"last": "新内容"},
                        summary="没有新消息",
                    )
                ]
            ),
        ]
    )
    service = MuseService(scheduled_settings, model)
    file = scheduled_settings.agent.workspace / "watched.txt"
    file.write_text("原内容", "utf-8")
    with TestClient(create_app(scheduled_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        platform = platform_factory[-1]
        binding = pair(client, platform)
        message(client, platform, "每5分钟检查 watched.txt，有新内容就发企业微信给我")
        client.portal.call(wait_for, lambda: bool(service.app.reminders.list()))
        item = service.app.reminders.list()[0]
        assert item.kind == "watch" and item.thread == binding["thread_id"]
        finished(ws, item.id, "baseline")
        until(
            ws,
            lambda packet: (
                packet.get("kind") == "thread"
                and packet["thread"]["id"] == item.thread
                and not packet["thread"]["busy"]
            ),
        )
        assert not service.app.reminders.pending_notifications()
        assert not any(
            "已建立基线" in row.get("text", "") for row in platform.calls if row["kind"] == "send"
        )
        file.write_text("新内容", "utf-8")
        due(client, service, item.id)
        finished(ws, item.id, "changed")
        wait(client, platform, "发现新消息：新内容")
        until(
            ws,
            lambda packet: (
                packet.get("kind") == "thread"
                and packet["thread"]["id"] == item.thread
                and not packet["thread"]["busy"]
            ),
        )
        due(client, service, item.id)
        finished(ws, item.id, "unchanged")
        assert not any(
            "没有新消息" in row.get("text", "") for row in platform.calls if row["kind"] == "send"
        )
        assert service.app.reminders.checkpoint(item.id) == {"last": "新内容"}
        assert any(
            "原内容" in (message.content or "")
            for message in model.calls[5]["messages"]
            if message.role.value == "tool"
        )
        assert any(
            "上次持久状态" in (message.content or "") and "原内容" in message.content
            for message in model.calls[4]["messages"]
        )
    restored = MuseService(scheduled_settings, MockLLM())
    with TestClient(create_app(scheduled_settings, restored)) as client:
        snapshot = client.get("/api/schedules", headers=headers()).json()
        assert snapshot["items"][0]["repeat"] == "every 5m"
        assert restored.app.reminders.checkpoint(item.id) == {"last": "新内容"}
        assert not restored.app.llm.calls


def test_due_work_waits_for_foreground_and_uses_sentinel_approval(
    scheduled_settings, platform_factory
):
    enable_wecom(scheduled_settings)
    scheduled_settings.sentinel.always_ask_tools = ["files"]
    model = MockLLM(
        [
            LLMResponse(tool_calls=[call("ask_user", question="先回答这个问题")]),
            LLMResponse(content="前台任务完成"),
            LLMResponse(
                tool_calls=[
                    call("files", action="write", path="scheduled.txt", content="定时执行结果")
                ]
            ),
            LLMResponse(content="日程任务完成"),
        ]
    )
    service = MuseService(scheduled_settings, model)
    with TestClient(create_app(scheduled_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        platform = platform_factory[-1]
        pair(client, platform)
        task = service.app.reminders.create(
            "稍后写文件", kind="task", at="2999-01-01 10:00", thread="main"
        )
        client.post("/api/threads/main/send", headers=headers(), json={"text": "前台任务"})
        until(ws, lambda packet: packet.get("event", {}).get("type") == "question")
        due(client, service, task.id)
        assert service.app.reminders.get(task.id).fired == 0
        client.post("/api/threads/main/send", headers=headers(), json={"text": "回答了"})
        approval = until(ws, lambda packet: packet.get("event", {}).get("type") == "approval")[
            "event"
        ]
        wait(client, platform, "允许 " + approval["id"])
        assert not (scheduled_settings.agent.workspace / "scheduled.txt").exists()
        message(client, platform, "允许 " + approval["id"])
        finished(ws, task.id, "done")
        wait(client, platform, "日程任务完成")
        assert (scheduled_settings.agent.workspace / "scheduled.txt").read_text(
            "utf-8"
        ) == "定时执行结果"
        assert service.app.reminders.get(task.id).status == "done"
        assert service.app.reminders.get(task.id).fired == 1


def test_reminder_outbox_survives_failed_delivery_and_retry_after_restart(scheduled_settings):
    service = MuseService(scheduled_settings, MockLLM())
    with TestClient(create_app(scheduled_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        reminder = service.app.reminders.create("喝水", at="2999-01-01 10:00")
        due(client, service, reminder.id)
        finished(ws, reminder.id, "done")
        client.portal.call(wait_for, lambda: bool(service.scheduler.delivery_error))
        assert len(service.app.reminders.pending_notifications()) == 1
        assert not service.app.llm.calls
    restored = MuseService(scheduled_settings, MockLLM())
    sender = AsyncMock(return_value=True)
    restored.wecom.notify_thread = sender
    with TestClient(create_app(scheduled_settings, restored)) as client:
        client.portal.call(wait_for, lambda: not restored.app.reminders.pending_notifications())
        sender.assert_awaited_once_with("main", "日程提醒：喝水", "")
        assert restored.app.reminders.get(reminder.id).fired == 1


def test_failed_notification_does_not_block_a_later_recipient(
    scheduled_settings: Settings,
) -> None:
    service = MuseService(scheduled_settings, MockLLM())
    recipient = service.create_thread("有通知目标").id
    sender = AsyncMock(side_effect=[False, True])
    service.wecom.notify_thread = sender
    store = service.app.reminders
    for thread, text in (("main", "缺少通知目标"), (recipient, "可投递")):
        reminder = store.create(text, at="2999-01-01 10:00", thread=thread)
        run_id = store.begin_run(reminder)
        assert run_id is not None
        store.finish_run(run_id, "done", text, True)

    with TestClient(create_app(scheduled_settings, service)) as client:
        client.portal.call(wait_for, lambda: sender.await_count >= 2)
        assert [row["thread"] for row in store.pending_notifications()] == ["main"]
        assert sender.await_args_list == [
            mock_call("main", "缺少通知目标", ""),
            mock_call(recipient, "可投递", ""),
        ]


def test_cancel_and_unbind_revoke_future_work(scheduled_settings, platform_factory):
    enable_wecom(scheduled_settings)
    service = MuseService(scheduled_settings, MockLLM())
    with TestClient(create_app(scheduled_settings, service)) as client:
        platform = platform_factory[-1]
        binding = pair(client, platform)
        task = service.app.reminders.create(
            "定时检查网站", repeat="every 5m", kind="task", thread=binding["thread_id"]
        )
        assert client.get("/api/schedules").status_code == 401
        assert client.post(f"/api/schedules/{task.id}/cancel").status_code == 401
        assert client.post(f"/api/schedules/{task.id}/cancel", headers=headers()).status_code == 200
        second = service.app.reminders.create(
            "另一个检查", repeat="every 5m", kind="task", thread=binding["thread_id"]
        )
        client.delete(f"/api/wecom/bindings/{binding['id']}", headers=headers())
        assert service.app.reminders.get(second.id).status == "cancelled"
        assert not service.app.llm.calls


def test_invalid_watch_completion_reports_failure_instead_of_claiming_no_changes(
    scheduled_settings,
):
    service = MuseService(scheduled_settings, MockLLM([LLMResponse(content="我会继续监控")]))
    sender = AsyncMock(return_value=True)
    service.wecom.notify_thread = sender
    with TestClient(create_app(scheduled_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        task = service.app.reminders.create("监听某个条件", repeat="every 5m", kind="watch")
        client.portal.call(service.scheduler.changed)
        finished(ws, task.id, "failed")
        assert service.app.reminders.checkpoint(task.id) is None
        assert "没有提交" in service.app.reminders.last_run(task.id)["summary"]


def test_interrupted_run_is_not_automatically_replayed(scheduled_settings):
    first = MuseService(scheduled_settings, MockLLM())
    task = first.app.reminders.create("可能有副作用的操作", at="2999-01-01 10:00", kind="task")
    run_id = first.app.reminders.begin_run(task)
    asyncio.run(first.app.close())
    restored = MuseService(scheduled_settings, MockLLM())
    with TestClient(create_app(scheduled_settings, restored)):
        assert restored.app.reminders.last_run(task.id)["id"] == run_id
        assert restored.app.reminders.last_run(task.id)["state"] == "interrupted"
        assert not restored.app.llm.calls
        assert len(restored.app.reminders.pending_notifications()) == 1


def test_interval_validation_and_no_catchup_storm(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    for repeat in ["every 0m", "every 5s", "every 32d"]:
        with pytest.raises(ValueError):
            store.create("检查", repeat=repeat, kind="watch")
    task = store.create("检查", repeat="every 5m", kind="watch")
    assert store.due()[0].id == task.id
    later = datetime.now(UTC) + timedelta(days=7)
    store.mark_fired(task.id, later)
    assert datetime.fromisoformat(store.get(task.id).next_at) > later
    assert not store.due(later)
    with pytest.raises(ValueError):
        store.create("检查", repeat="every 5m", kind="unknown")
    store.close()


def test_revoking_running_once_task_does_not_send_its_result_to_another_bound_user(
    scheduled_settings, platform_factory
):
    enable_wecom(scheduled_settings)
    service = MuseService(
        scheduled_settings,
        MockLLM([LLMResponse(tool_calls=[call("ask_user", question="需要继续吗？")])]),
    )
    with TestClient(create_app(scheduled_settings, service)) as client, connect(client) as ws:
        authenticate(ws)
        platform = platform_factory[-1]
        alice = pair(client, platform)
        # Bob 是网页任务通知接收处，但不是 Alice 日程的接收者。
        pair(client, platform, sender="bob", chat="private-bob")
        task = service.app.reminders.create(
            "稍后执行一次", kind="task", at="2999-01-01 10:00", thread=alice["thread_id"]
        )
        due(client, service, task.id)
        until(ws, lambda frame: frame.get("event", {}).get("type") == "question")
        client.delete(f"/api/wecom/bindings/{alice['id']}", headers=headers())
        finished(ws, task.id, "stopped")
        client.portal.call(wait_for, lambda: not service.threads[alice["thread_id"]].busy)
        assert service.app.reminders.get(task.id).status == "cancelled"
        assert not service.app.reminders.pending_notifications()
        assert not any(
            item["kind"] == "send" and item["chat"] == "private-bob" for item in platform.calls
        )


def test_image_retry_does_not_repeat_already_acknowledged_text(
    scheduled_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("nanomuse.server.scheduler.DELIVERY_RETRY_SECONDS", 0.2)
    service = MuseService(scheduled_settings, MockLLM())
    sender = AsyncMock(side_effect=[True, False, True])
    service.wecom.notify_thread = sender
    task = service.app.reminders.create("带截图的日程结果", at="2999-01-01 10:00", kind="task")
    run_id = service.app.reminders.begin_run(task)
    service.app.reminders.finish_run(run_id, "done", "任务完成", True, "test-image.png")
    with TestClient(create_app(scheduled_settings, service)) as client:
        client.portal.call(wait_for, lambda: sender.await_count >= 2)
        assert service.app.reminders.pending_notifications()[0]["text_sent"] == 1
        client.portal.call(wait_for, lambda: not service.app.reminders.pending_notifications())
        assert [call.args for call in sender.call_args_list] == [
            ("main", "任务完成", ""),
            ("main", "", "test-image.png"),
            ("main", "", "test-image.png"),
        ]
