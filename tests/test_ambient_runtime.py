import asyncio
import time

from ambient.commands import parse
from ambient.ipc import Server, call, directory
from ambient.notices import Notices
from ambient.runtime import Runtime
from ambient.store import Event, Store
from ambient.telegram import deliver, urgent_stop
from telegram_agata.entry import create_handler


class Camera:
    def __init__(self, config, emit, on_local_stop=None):
        self.active = False
        self.emit = emit

    async def start(self):
        self.active = True
        await self.emit("camera.connected", "fixture", 1, "Камера доступна.", {})

    async def stop(self):
        self.active = False

    def photo(self, source):
        return None


class Actions:
    def __init__(self, **kwargs):
        self.seen = []

    def execute(self, action):
        self.seen.append(action)
        return {"ok": True, "detail": "fixture"}


def test_telegram_restart_return_privacy(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "vision.windows_desktop.interactive_desktop_available", lambda: True
    )
    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_OWNER_USER_ID", "101")
    monkeypatch.setenv("TELEGRAM_ASSISTANT_ACCOUNT_ID", "202")
    monkeypatch.setattr(
        "telegram_agata.entry.App.converse",
        lambda *_: (_ for _ in ()).throw(AssertionError("cloud")),
    )
    clock = [int(time.time()) - 5 + 0.25]
    store = Store(directory(tmp_path, "101"), clock=lambda: clock[0])
    store.set("profile", {"cameras": [{"id": "fixture"}], "memory_enabled": True})

    async def scenario():
        handler = create_handler()

        def event(text, **fields):
            return {
                "chat_id": 101,
                "messages": [
                    {
                        "id": 12,
                        "text": text,
                        "owner_typed": True,
                        "sent_at": int(clock[0]),
                        **fields,
                    }
                ],
            }

        def runtime():
            return Runtime(
                tmp_path, store, "101", camera_factory=Camera, actions_factory=Actions
            )

        app = runtime()
        async with Server(store, app.handle):
            request = event(
                "Агата, когда я приду домой и зайду в комнату, поставь Монеточка — Монополия на YouTube"
            )
            assert await handler({**request, "chat_id": 202}) == {}
            assert (
                "Нужна прямая"
                in (await handler(event("я ухожу", indirect=True)))["text"]
            )
            assert (
                "устарела"
                in (await handler(event("/ambient watch", sent_at=1)))["text"]
            )
            response = await handler(request)
            assert "Создала" in response["text"]
            await handler(event("Агата, я ухожу"))
            assert app.camera.active and app.engine.presence.state == "AWAY"
        await app.close()
        app = runtime()
        async with Server(store, app.handle):
            assert app.camera is None and len(app.engine.rules()) == 1
            await handler(event("Присматривай за комнатой"))
            await app.camera_event(
                "presence.person_detected",
                "fixture",
                0.91,
                "Появился человек.",
                {"in_entry_zone": True},
            )
            await app.core(lambda: None)
            assert not app.actions.seen
            for kind in ("camera.disconnected", "camera.connected"):
                await app.camera_event(kind, "fixture", 1, kind, {})
            await app.core(lambda: None)
            await app.camera_event(
                "presence.entry_crossed",
                "fixture",
                0.93,
                "Пересечение внутрь.",
                {
                    "direction": "in",
                    "person_detected": True,
                    "confident_single_person": True,
                },
            )
            await app.core(lambda: None)
            # The owner's Telegram reply is timestamped in seconds, after the crossing.
            clock[0] += 2
            await handler(event("Агата, я дома"))
            assert app.actions.seen == [
                {"type": "greet"},
                {"type": "play_youtube", "query": "Монеточка — Монополия"},
            ]
            await handler(event("Агата, я дома"))
            assert len(app.actions.seen) == 2
            assert app.engine.rules()[0]["status"] == "completed"
            assert (
                "camera.disconnected"
                in (await handler(event("Что происходило, пока меня не было?")))["text"]
            )
            cam = app.camera
            await handler(event("/ambient privacy"))
            assert not cam.active and app.camera is None
            assert not await call(tmp_path, "101", "notice")
            assert "приватность" in (await handler(event("/ambient watch")))["text"]
            assert "ROUTINE" in (await handler(event("/ambient memory")))["text"]
        await app.close()

    asyncio.run(scenario())


def test_sensor_only_actions_recheck_session_and_can_stop_while_locked(
    tmp_path, monkeypatch
):
    async def run():
        store = Store(directory(tmp_path, "101"))
        store.set("profile", {"sensors": {"door": True}})
        app = Runtime(tmp_path, store, "101", actions_factory=Actions)
        try:
            await app.handle("sensors", {})
            assert app.armed and app.camera is None
            app.desktop_state = (
                True  # Last poll happened before the workstation locked.
            )
            locked = {"value": True}
            monkeypatch.setattr(
                "vision.windows_desktop.interactive_desktop_available",
                lambda: not locked["value"],
            )
            for action in [
                {"type": "play_youtube", "query": "fixture"},
                {"type": "greet"},
                {"type": "speak_reminders"},
                {"type": "open_app", "app": "notepad"},
            ]:
                result = await app.core(app.execute, action)
                assert result == {"ok": False, "detail": "desktop_unavailable"}
            assert not app.actions.seen
            assert (await app.core(app.execute, {"type": "stop_observation"}))["ok"]
            locked["value"] = False
            assert (await app.core(app.execute, {"type": "greet"}))["ok"]

            def unavailable():
                raise OSError("session service unavailable")

            monkeypatch.setattr(
                "vision.windows_desktop.interactive_desktop_available", unavailable
            )
            assert (await app.core(app.execute, {"type": "lifeos_brief"}))[
                "detail"
            ] == "desktop_unavailable"
            assert app.actions.seen == [{"type": "stop_observation"}, {"type": "greet"}]
        finally:
            await app.close()

    asyncio.run(run())


def test_notifications_lighting_and_connection():
    now = [100.0]
    notices = Notices(lambda: now[0])
    for kind in ("camera.disconnected", "camera.connected"):
        notices.add(Event(kind, kind, "fixture", 100.0, 1, kind, {}))
    assert notices.take() is None
    now[0] += 3
    text, _ = notices.take()
    assert "camera.connected" in text and "camera.disconnected" in text
    assert notices.take() is None
    assert parse("каждый раз, когда откроется дверь, озвучь напоминания")[1]["repeat"]
    assert parse("Когда я приду домой, выполни powershell")[0] == "help"


def test_privacy_stops_legacy_photo_and_urgent_stop(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    import pytest

    from vision.camera import CameraCaptureError, capture_camera_photo

    monkeypatch.setenv("AGATA_HOME", str(tmp_path))
    capture = AsyncMock()
    monkeypatch.setattr("vision.camera._capture_camera_photo", capture)
    urgent_stop(tmp_path, "Агата, включи режим приватности")
    with pytest.raises(CameraCaptureError):
        asyncio.run(capture_camera_photo())
    capture.assert_not_called()


def test_notification_delivery_revocation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    bridge = SimpleNamespace(
        owner=101,
        root=tmp_path,
        check=lambda: None,
        client=SimpleNamespace(request=AsyncMock(), connection_ready=True),
    )

    async def run():
        for allowed in (False, True):
            monkeypatch.setattr(
                "ambient.telegram.call", AsyncMock(return_value={"valid": allowed})
            )
            await deliver(
                bridge,
                {
                    "text": "Камера отключилась.",
                    "epoch": 3,
                    "expires_at": time.time() + 25,
                },
                tmp_path,
            )
            assert bridge.client.request.await_count == int(allowed)

    asyncio.run(run())


def test_sensor_only_return_and_newer_revocation(tmp_path):
    from ambient.switches import mark_stop

    async def run():
        store = Store(directory(tmp_path, "101"))
        store.set("profile", {"sensors": {"door": True}})
        app = Runtime(
            tmp_path, store, "101", camera_factory=Camera, actions_factory=Actions
        )
        try:
            await app.handle("away", {})
            assert app.armed and app.camera is None
            assert parse("/ambient active 2") == ("active", {"page": 2})
            assert "пока нет" in (await app.handle("active", {}))["text"]
            await app.handle("door", {"open": True})
            await app.handle("home", {})
            assert app.engine.presence.state == "HOME"
            await app.handle("off", {})
            marker = app.privacy_file.with_name("observation.stop")
            mark_stop(marker)
            await app.handle("watch", {"_sent_at": int(marker.stat().st_mtime) - 1})
            assert not app.armed and marker.exists()
            mark_stop(store.root / "photos.stop")
            await app.handle("photos on", {"_sent_at": 1})
            assert not app.photos_enabled
        finally:
            await app.close()

    asyncio.run(run())
